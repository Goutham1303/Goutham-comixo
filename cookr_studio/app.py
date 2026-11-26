"""Loopback-only document chat powered by the Cookr LangGraph service."""

import asyncio
import hashlib
from collections import OrderedDict
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from types import SimpleNamespace
from uuid import UUID, uuid4

import pymupdf
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from starlette.middleware.trustedhost import TrustedHostMiddleware

from cookr_studio.search import DocumentSearch

STATIC = Path(__file__).with_name("static")
MAX_BYTES = 12 * 1024 * 1024
MAX_PAGES = 100
MAX_TEXT = 350_000
MAX_DOCUMENTS = 4


def extract(data, filename, document_id):
    from rag.ingestion.chunk import build_chunks, fingerprint
    from rag.ingestion.parse import Block, Page

    digest = hashlib.sha256(data).hexdigest()
    pages = []
    physical_pages = []
    size = 0
    with pymupdf.open(stream=data, filetype="pdf") as pdf:
        if pdf.needs_pass or not 1 <= len(pdf) <= MAX_PAGES:
            raise ValueError("Use an unlocked PDF with 1–100 pages.")
        page_count = len(pdf)
        for page in pdf:
            text = page.get_text(sort=True).strip()
            size += len(text)
            if size > MAX_TEXT:
                raise ValueError("This PDF has too much text for this workspace. Upload a shorter section.")
            blocks = tuple(Block(block.strip()) for block in text.split("\n\n") if block.strip())
            if blocks:
                # Chunker validates sequential input pages; restore the physical page below.
                pages.append(Page(len(pages) + 1, text, blocks))
                physical_pages.append(page.number + 1)
    if not pages:
        raise ValueError("No selectable text found. Upload a text PDF or run OCR first.")
    manifest = {"doc_id": str(document_id), "filename": filename, "sha256": digest, "page_count": len(pages)}
    rows = build_chunks(pages, manifest, fingerprint({"studio": 1}))
    for row in rows:
        row["page"] = physical_pages[row["page"] - 1]
    return DocumentSearch(rows), page_count, page_count - len(pages)


@asynccontextmanager
async def default_model():
    from rag.agent.gemini import Gemini
    from rag.agent.settings import chat_settings, settings_values
    from rag.indexing.providers import gemini_client

    values = settings_values()
    config = chat_settings(values, persistent=False)
    key = values.get("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("Set GEMINI_API_KEY in the Cookr .env file.")
    client = gemini_client(SimpleNamespace(gemini_key=key, timeout=config.provider_timeout))
    try:
        yield Gemini(client, config.generate, config.grade, config.provider_timeout, config.retries), config
    finally:
        client.close()


@dataclass
class Document:
    search: DocumentSearch

    service: object = None


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    thread_id: UUID | None = None


def create_app(model_context=default_model, extractor=extract):
    @asynccontextmanager
    async def lifespan(app):
        app.state.documents = OrderedDict()
        app.state.lock = Lock()
        app.state.init_lock = asyncio.Lock()
        app.state.model = None
        # Initialize Gemini only on the first question, so uploads are offline.
        try:
            yield
        finally:
            if app.state.model is not None:
                await app.state.model_context.__aexit__(None, None, None)

    app = FastAPI(title="Cookr Document Studio", lifespan=lifespan, docs_url=None, redoc_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
    app.mount("/assets", StaticFiles(directory=STATIC), name="assets")

    @app.middleware("http")
    async def local_browser(request, call_next):
        if request.method == "POST":
            origin = request.headers.get("origin")
            expected = f"{request.url.scheme}://{request.headers.get('host')}"
            if origin != expected or request.headers.get("x-cookr-studio") != "1":
                return JSONResponse({"detail": "Open the local Cookr Studio page to use this API."}, status_code=403)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    @app.post("/api/documents", status_code=201)
    async def upload(request: Request, name: str):
        filename = name.replace("\\", "/").rsplit("/", 1)[-1][:180]
        if not filename.lower().endswith(".pdf"):
            raise HTTPException(415, "Choose a PDF file.")
        body = bytearray()
        async for block in request.stream():
            if len(body) + len(block) > MAX_BYTES:
                raise HTTPException(413, "Choose a PDF up to 12 MiB.")
            body.extend(block)
        if not body.startswith(b"%PDF-"):
            raise HTTPException(415, "This file is not a valid PDF.")
        document_id = uuid4()
        try:
            search, pages, skipped = await run_in_threadpool(extractor, bytes(body), filename, document_id)
        except ValueError as error:
            raise HTTPException(422, str(error)) from None
        except (RuntimeError, pymupdf.FileDataError):
            raise HTTPException(422, "Could not extract text from this PDF.") from None
        with app.state.lock:
            app.state.documents[document_id] = Document(search)
            if len(app.state.documents) > MAX_DOCUMENTS:
                app.state.documents.popitem(last=False)
        return {"id": str(document_id), "filename": filename, "pages": pages, "skipped": skipped}

    @app.post("/api/documents/{document_id}/chat")
    async def chat(document_id: UUID, body: Question, idempotency_key: UUID | None = Header(None)):
        from rag.agent.contracts import ChatRequest
        from rag.agent.errors import ChatError
        from rag.agent.service import ChatService, suppress_provider_logs
        from rag.storage.chat import MemoryThreads

        if not body.question.strip():
            raise HTTPException(422, "Enter a question.")
        with app.state.lock:
            document = app.state.documents.get(document_id)
            if document is None:
                raise HTTPException(404, "Upload the PDF again to start a new chat.")
            app.state.documents.move_to_end(document_id)
        async with app.state.init_lock:
            if app.state.model is None:
                try:
                    suppress_provider_logs()
                    context = model_context()
                    app.state.model = await context.__aenter__()
                    app.state.model_context = context
                except Exception:
                    raise HTTPException(503, "Gemini setup failed. Check your Cookr .env and active models.") from None
            if document.service is None:
                model, config = app.state.model
                document.service = ChatService(
                    MemoryThreads(), model, lambda: document.search,
                    deadline=config.deadline, recursion_limit=config.recursion_limit,
                )
        try:
            result = await run_in_threadpool(
                document.service.run, str(document_id),
                ChatRequest(question=body.question.strip(), thread_id=body.thread_id),
                idempotency_key or uuid4(),
            )
        except ChatError as error:
            status = error.status
            message = {
                409: "A request is still in progress. Try again shortly.",
                502: "The model could not complete this request. Try a shorter question.",
                503: "Gemini is unavailable or rate-limited. Try again later.",
                504: "The request timed out. Try again shortly.",
            }.get(status, "Cookr could not answer this request.")
            return JSONResponse({"detail": message, "code": error.code}, status_code=status)
        return result.model_dump(mode="json")

    return app


app = create_app()
