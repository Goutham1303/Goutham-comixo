"""Local Studio entry point for the cloud-backed Cookr meeting demo."""

import asyncio
import hashlib
import json
import logging
import re
from contextlib import ExitStack, asynccontextmanager
from dataclasses import dataclass
from functools import cache
from itertools import zip_longest
from pathlib import Path
from threading import Lock
from time import perf_counter
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

from fastapi import BackgroundTasks, FastAPI, Header, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from psycopg import Error as PostgresError
from psycopg.conninfo import conninfo_to_dict
from starlette.concurrency import run_in_threadpool
from starlette.middleware.trustedhost import TrustedHostMiddleware

from cookr_studio.documents import (
    MAX_BYTES,
    ExtractedDocument,
    extract_markdown,
    extract_pdf,
    pipeline_fingerprint,
)
from cookr_studio.search import DocumentSearch, tokens
from evals.validate import MANIFEST_PATH
from rag.agent.anthropic_chat import AnthropicChat
from rag.agent.openrouter_chat import OpenRouterChat
from rag.agent.contracts import ChatRequest
from rag.agent.errors import ChatError
from rag.agent.gemini import Gemini
from rag.agent.graph import corporate_financials
from rag.agent.service import live_service, trace_id_for
from rag.agent.settings import GEMINI_MODEL_ID
from rag.indexing.inputs import (
    ENV_PATH,
    INPUT_ROOT,
    IndexContract,
    IndexingError,
    load_index_input,
    read_environment,
)
from rag.indexing.uploads import UPLOADS_COLLECTION
from rag.storage.chat import PostgresThreads
from rag.storage.uploads import PostgresUploadRegistry, ReadyUpload

STATIC = Path(__file__).resolve().with_name("static")
PDF_NAME = "Cookr_Detailed_Website_Knowledge_Base.pdf"
PDF_SHA256 = "36c2ca8a233403724b43a98395a144f417e32c98b8e60ec6dd975845390cf64b"
PDF_PAGES = 27
DEV_COLLECTION = (
    "dev_docs_v_6854073d83d875f82346606d2a4566b20ec4702ad84ac3c019b0982723869995"
)
LOG = logging.getLogger(__name__)
MODEL_STAGES = {"resolve", "assess", "rewrite", "generate", "assess_generate", "validate", "verify"}
CHAT_PROGRESS = {
    "resolve": "Checking your request…",
    "scope": "Checking your request…",
    "retrieve": "Searching the document…",
    "assess": "Reviewing the evidence…",
    "rewrite": "Refining the search…",
    "generate": "Drafting the answer…",
    "assess_generate": "Drafting from the evidence…",
    "validate": "Checking the answer against the sources…",
}
DELIVERY_ROLE = "delivery-role"
DELIVERY_ALIASES = re.compile(r"\b(?:drivers?|riders?|delivery[\s-]+partners?)(?:['’]s)?\b", re.IGNORECASE)
COVERAGE_ALIASES = re.compile(r"\bcovers?\b", re.IGNORECASE)
COFOUNDER_ALIASES = re.compile(r"\bco[\s-]?founders?\b", re.IGNORECASE)
QUESTION_CONJUNCTION = re.compile(
    r"\band\s+(?=(?:who|what|when|where|why|how|which|can|could|does|do|did|is|are|will|would|should)\b)",
    re.IGNORECASE,
)
EXCERPT_STOP_WORDS = frozenset({
    "a", "about", "all", "an", "and", "are", "as", "at", "be", "by", "can", "could",
    "cookr", "cite", "did", "do", "document", "does", "for", "from", "get", "had", "has", "have",
    "how", "i", "if", "in", "is", "it", "its", "me", "my", "of", "on", "or", "page", "pdf",
    "please", "provide", "provides", "say", "section", "should", "tell", "that", "the", "this", "to", "use", "was",
    "were", "what", "when", "where", "which", "who", "will", "with", "would", "you", "your",
})


def excerpt_tokens(text):
    text = COVERAGE_ALIASES.sub("coverage", DELIVERY_ALIASES.sub(DELIVERY_ROLE, text))
    text = COFOUNDER_ALIASES.sub("cofounder", text)
    return [
        word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")) else word
        for word in tokens(text) if word not in EXCERPT_STOP_WORDS
    ]


@cache
def pinned_excerpt_search():
    plan = load_index_input(INPUT_ROOT, MANIFEST_PATH, IndexContract())
    corpus = plan.corpus
    if (plan.collection, corpus["filename"], corpus["sha256"], corpus["page_count"]) != (
        DEV_COLLECTION, PDF_NAME, PDF_SHA256, PDF_PAGES
    ):
        raise IndexingError("Local chunks do not match the pinned Studio PDF and collection.")
    return DocumentSearch(plan.chunks, tokenize=excerpt_tokens)


def search_excerpts(question, search=None):
    rankings = []
    prior_topics = set()
    for clause in QUESTION_CONJUNCTION.split(question):
        words = set(excerpt_tokens(clause))
        if not words:
            continue
        topics = words - {DELIVERY_ROLE}
        # A repeated subject supplies context when a new clause adds its own topic.
        qualifying = (topics - prior_topics) or topics or words
        prior_topics.update(topics)
        if search is None:
            search = pinned_excerpt_search()
        rankings.append(search.hybrid(
            clause, minimum_matches=min(2, len(qualifying)), qualifying_terms=qualifying,
            term_weights={DELIVERY_ROLE: 0.25},
        ))
    unique = {}
    for group in zip_longest(*rankings):
        for hit in group:
            if hit is not None:
                unique.setdefault(hit.chunk_id, hit)
    return list(unique.values())[:3]


def require_studio(request: Request) -> None:
    origin = request.headers.get("origin")
    expected = f"http://{request.headers.get('host', '')}"
    same_origin = origin == expected or (origin is None and request.method == "GET")
    if request.headers.get("x-cookr-studio") != "1" or not same_origin:
        raise HTTPException(403, "Open the Studio directly from its local address.")


@dataclass
class StudioDocument:
    id: UUID
    filename: str
    status: str
    extracted: ExtractedDocument | None = None
    company_name: str | None = None
    content_sha256: str | None = None

    def describe(self):
        return {
            "id": str(self.id), "filename": self.filename, "status": self.status,
            "assistant_label": self.company_name or "Assistant",
            "pages": self.extracted.pages if self.extracted else PDF_PAGES,
            "skipped": self.extracted.skipped if self.extracted else 0,
        }

    @property
    def collection(self):
        return UPLOADS_COLLECTION if self.extracted else DEV_COLLECTION


def company_names_by_digest(settings):
    key = "COOKR_STUDIO_COMPANIES"
    raw = settings.get(key)
    if not raw:
        return {}
    try:
        companies = json.loads(raw)
        if not isinstance(companies, dict) or any(
            not re.fullmatch(r"[0-9a-f]{64}", digest)
            or not isinstance(name, str) or not name.strip() or len(name) > 120
            or not name.isprintable()
            for digest, name in companies.items()
        ):
            raise ValueError
    except ValueError:
        raise ValueError(f"{key} must map lowercase SHA-256 hashes to company names.") from None
    return {digest: name.strip() for digest, name in companies.items()}


def create_app(service_factory=live_service, *, upload_registry=None) -> FastAPI:
    settings = read_environment(ENV_PATH)
    registry = PostgresUploadRegistry(settings) if upload_registry is None else upload_registry
    companies = company_names_by_digest(settings)
    combined_answer = settings.get("COOKR_STUDIO_COMBINED_ANSWER") == "1"
    skip_partial_rewrite = settings.get("COOKR_STUDIO_SKIP_PARTIAL_REWRITE") == "1"
    warm_neon = settings.get("COOKR_STUDIO_WARM_NEON") == "1"
    secondary_model = (settings.get("COOKR_STUDIO_SECONDARY_MODEL") or "").strip()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        with ExitStack() as stack:
            app.state.resources = stack
            app.state.service = None
            app.state.setup_lock = Lock()
            app.state.documents = {}
            app.state.documents_lock = Lock()
            app.state.chat_tasks = set()
            if warm_neon:
                started = perf_counter()
                try:
                    await run_in_threadpool(cloud_service, warm=True)
                except Exception:  # noqa: BLE001 - startup exceptions can contain connection details
                    raise RuntimeError("Cookr Studio warm startup failed. Check the development service settings.") from None
                finally:
                    print(f"[Cookr timing] studio_startup={(perf_counter() - started) * 1000:.0f}ms", flush=True)
            try:
                yield
            finally:
                if app.state.chat_tasks:
                    await asyncio.gather(*app.state.chat_tasks, return_exceptions=True)

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
    app.mount("/assets", StaticFiles(directory=STATIC), name="assets")

    def cloud_service(*, warm=False):
        with app.state.setup_lock:
            if app.state.service is None:
                with ExitStack() as setup:
                    if secondary_model and not GEMINI_MODEL_ID.fullmatch(secondary_model):
                        raise HTTPException(503, "Set COOKR_STUDIO_SECONDARY_MODEL to a Gemini model ID.")
                    options = {"secondary_model": secondary_model} if secondary_model else {}
                    service = setup.enter_context(service_factory(persistent=True, **options))
                    if not isinstance(service.model, (Gemini, AnthropicChat, OpenRouterChat)):
                        raise HTTPException(
                            503,
                            "Set CHAT_PROVIDER to gemini, anthropic or openrouter and restart Studio.",
                        )
                    if not isinstance(service.threads, PostgresThreads):
                        raise HTTPException(503, "The demo requires the persistent Postgres chat store.")
                    hosts = conninfo_to_dict(service.threads.pool.conninfo).get("host", "").split(",")
                    if not all(host.lower().rstrip(".").endswith(".neon.tech") for host in hosts):
                        raise HTTPException(503, "Configure the development Neon database in the repository .env.")
                    if service.collection != DEV_COLLECTION:
                        raise HTTPException(503, "The active Qdrant index differs from the meeting demo index.")
                    if service.tracer is None:
                        raise HTTPException(503, "Enable the development Langfuse configuration before the demo.")
                    if warm:
                        service.threads.warm_connection()
                    app.state.resources.enter_context(setup.pop_all())
                    app.state.service = service
            return app.state.service

    def get_document(document_id, *, require_ready=False):
        with app.state.documents_lock:
            document = app.state.documents.get(document_id)
            if document is None:
                raise HTTPException(404, "Upload the document to start a session.")
            if require_ready and document.status != "Ready":
                raise HTTPException(409, "Wait for the selected document to finish indexing.")
            return document

    def restore_upload(document_id, digest, filename, pipeline):
        try:
            cached = registry.get(document_id)
            if (
                cached is None or cached.content_sha256 != digest or cached.filename != filename
                or cached.pipeline_fingerprint != pipeline or cached.collection != UPLOADS_COLLECTION
            ):
                return None
            rows = cloud_service().uploads.restore(str(document_id), cached.chunk_ids, cached.index_fingerprint)
        except (ChatError, HTTPException, IndexingError, PostgresError) as exc:
            LOG.warning("Studio upload registry lookup unavailable (%s)", type(exc).__name__)
            return None
        if rows is None or any(row["source_filename"] != filename or row["pipeline_fingerprint"] != pipeline
                               for row in rows):
            return None
        return ExtractedDocument(rows, cached.pages, cached.skipped)

    def index_document(document):
        extracted = document.extracted
        try:
            plan = cloud_service().uploads.index(str(document.id), extracted.rows)
            status = "Ready"
        except Exception as exc:
            LOG.warning("Studio upload indexing failed (%s)", type(exc).__name__)
            status = "Failed"
        else:
            record = ReadyUpload(
                document.id, document.content_sha256, document.filename, extracted.rows[0]["pipeline_fingerprint"],
                plan.collection, plan.index_fingerprint, [row["chunk_id"] for row in extracted.rows],
                extracted.pages, extracted.skipped,
            )
            try:
                registry.save(record)
            except (ChatError, PostgresError) as exc:
                LOG.warning("Studio upload registry write unavailable (%s)", type(exc).__name__)
        with app.state.documents_lock:
            document.status = status

    @app.get("/", response_class=HTMLResponse)
    def home():
        html = (STATIC / "index.html").read_text(encoding="utf-8")
        return (
            html.replace("/assets/studio.js", "/cloud-studio.js")
            .replace("</head>", '<link rel="stylesheet" href="/cloud-studio.css">\n</head>')
            .replace("<body>", '<body data-cloud-studio="true">')
            .replace("Local workspace", "Cloud-backed demo")
            .replace("<title>Cookr · Document Studio</title>", "<title>Document Studio</title>")
            .replace("<span>Cookr<small>DOCUMENT STUDIO</small></span>", "<span>Document Studio</span>")
            .replace("Upload PDF", "Upload document")
            .replace("PDF · Up to 12 MB", "PDF or Markdown · Up to 12 MB")
            .replace('accept="application/pdf,.pdf"', 'accept="application/pdf,.pdf,text/markdown,.md"')
            .replace(
                "Upload a PDF and ask a question. Cookr searches the document and cites the pages it uses.",
                "Upload a PDF or Markdown document. Ask a question and check the cited source.",
            )
            .replace("Drop a PDF here", "Drop a PDF or Markdown file here")
            .replace("Upload a PDF to start", "Upload a document to start")
            .replace(
                "Relevant excerpts are sent to Gemini",
                "Qdrant retrieval · Neon history · Langfuse tracing",
            )
        )

    @app.get("/cloud-studio.js")
    def cloud_script():
        source = (STATIC / "studio.js").read_text(encoding="utf-8")
        hook = '    addMessage("assistant", answer.text, answer.citations);'
        if source.count(hook) != 1:
            raise HTTPException(500, "Use the original Cookr Studio static assets with this demo.")
        source = source.replace(hook, """
    const message = addMessage("assistant", answer.text, answer.citations);
    if (answer.cloud) renderCloudActivity(message, answer.cloud);
    transcript.scrollTop = transcript.scrollHeight;
""")
        return Response(source + ANALYTICS_JS, media_type="text/javascript",
                        headers={"Cache-Control": "no-cache"})

    @app.get("/cloud-studio.css")
    def cloud_styles():
        return Response(ANALYTICS_CSS, media_type="text/css", headers={"Cache-Control": "no-cache"})

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon():
        return Response(status_code=204)

    @app.post("/api/documents", status_code=201)
    async def select_document(request: Request, background: BackgroundTasks, name: str = ""):
        require_studio(request)
        body = bytearray()
        async for chunk in request.stream():
            if len(body) + len(chunk) > MAX_BYTES:
                raise HTTPException(413, "Choose a PDF or Markdown file up to 12 MB.")
            body.extend(chunk)
        digest = hashlib.sha256(body).hexdigest()
        if digest == PDF_SHA256:
            document = StudioDocument(uuid4(), PDF_NAME, "Ready", company_name="Cookr")
        else:
            filename = name.replace("\\", "/").rsplit("/", 1)[-1].strip()
            suffix = Path(filename).suffix.lower()
            if suffix not in {".pdf", ".md"} or any(ord(char) < 32 for char in filename) or len(filename) > 255:
                raise HTTPException(422, "Choose a named PDF or Markdown (.md) file.")
            document_id = uuid5(NAMESPACE_URL, f"urn:cookr:studio-uploads:v1:{digest}:{filename}")
            with app.state.documents_lock:
                existing = app.state.documents.get(document_id)
                if existing is not None:
                    return existing.describe()
            kind = "pdf" if suffix == ".pdf" else "markdown"
            extracted = await run_in_threadpool(restore_upload, document_id, digest, filename, pipeline_fingerprint(kind))
            status = "Ready"
            if extracted is None:
                extract = extract_pdf if kind == "pdf" else extract_markdown
                try:
                    extracted = await run_in_threadpool(extract, bytes(body), filename, document_id)
                except ValueError as exc:
                    raise HTTPException(422, str(exc)) from None
                status = "Indexing"
            document = StudioDocument(document_id, filename, status, extracted, companies.get(digest), digest)
        with app.state.documents_lock:
            existing = app.state.documents.setdefault(document.id, document)
            if existing is document and document.status == "Indexing":
                background.add_task(index_document, document)
            return existing.describe()

    @app.get("/api/documents/{document_id}")
    def document_status(document_id: UUID, request: Request):
        require_studio(request)
        document = get_document(document_id)
        with app.state.documents_lock:
            return JSONResponse(document.describe(), headers={"Cache-Control": "no-store"})

    @app.post("/api/documents/{document_id}/retry", status_code=202)
    def retry_index(document_id: UUID, request: Request, background: BackgroundTasks):
        require_studio(request)
        document = get_document(document_id)
        with app.state.documents_lock:
            if document.status != "Failed":
                raise HTTPException(409, "Only failed indexing can be retried.")
            document.status = "Indexing"
        background.add_task(index_document, document)
        return document.describe()

    def run_chat(document, payload, idempotency_key, *, on_stage=None):
        document_id = document.id
        telemetry = {}
        started = perf_counter()
        try:
            service = cloud_service()
            started = perf_counter()
            options = {}
            if on_stage is not None:
                options["on_stage"] = on_stage
            if document.extracted:
                options["company_name"] = document.company_name
                options["retriever_factory"] = lambda: service.uploads.retriever(str(document_id), document.extracted.rows)
            result = service.run(
                f"cookr-studio:{document_id}", payload, idempotency_key, telemetry=telemetry,
                combined_answer=combined_answer, skip_partial_rewrite=skip_partial_rewrite, **options,
            )
        except ChatError as exc:
            return JSONResponse(
                cloud_error(exc, idempotency_key, telemetry, perf_counter() - started),
                status_code=exc.status,
                headers={"Cache-Control": "no-store"},
            )
        except IndexingError:
            raise HTTPException(503, "Check the development settings and the local index artifacts.") from None
        except HTTPException:
            raise
        except Exception as exc:
            LOG.error("Cloud demo request failed (%s)", type(exc).__name__)
            raise HTTPException(503, "Document chat is unavailable.") from None
        body = result.model_dump(mode="json")
        body["cloud"] = cloud_activity(service, result, telemetry, perf_counter() - started, document.collection)
        return body

    @app.post("/api/documents/{document_id}/chat")
    def chat(
        document_id: UUID,
        payload: ChatRequest,
        request: Request,
        idempotency_key: UUID = Header(alias="Idempotency-Key"),
    ):
        require_studio(request)
        document = get_document(document_id, require_ready=True)
        return run_chat(document, payload, idempotency_key)

    @app.post("/api/documents/{document_id}/chat/stream")
    async def stream_chat(
        document_id: UUID,
        payload: ChatRequest,
        request: Request,
        idempotency_key: UUID = Header(alias="Idempotency-Key"),
    ):
        require_studio(request)
        document = get_document(document_id, require_ready=True)

        async def events():
            loop = asyncio.get_running_loop()
            queue = asyncio.Queue()

            def emit_stage(stage):
                message = CHAT_PROGRESS.get(stage)
                if message:
                    loop.call_soon_threadsafe(queue.put_nowait, {"type": "progress", "message": message})

            async def run_turn():
                try:
                    result = await run_in_threadpool(run_chat, document, payload, idempotency_key, on_stage=emit_stage)
                    if isinstance(result, JSONResponse):
                        event = {"type": "error", "data": json.loads(result.body)}
                    else:
                        event = {"type": "answer", "data": result}
                except HTTPException as exc:
                    event = {"type": "error", "data": {"detail": exc.detail}}
                except Exception as exc:
                    LOG.error("Studio stream failed (%s)", type(exc).__name__)
                    event = {"type": "error", "data": {"detail": "Document chat is unavailable."}}
                queue.put_nowait(event)

            # Let a bounded turn finish and save its replay receipt even if the browser disconnects.
            task = asyncio.create_task(run_turn())
            app.state.chat_tasks.add(task)
            task.add_done_callback(app.state.chat_tasks.discard)
            yield json.dumps({"type": "progress", "message": "Starting chat…"}) + "\n"
            last_message = None
            while True:
                event = await queue.get()
                if event["type"] == "progress":
                    if event["message"] == last_message:
                        continue
                    last_message = event["message"]
                    yield json.dumps(event) + "\n"
                else:
                    yield json.dumps(event) + "\n"
                    return

        return StreamingResponse(
            events(), media_type="application/x-ndjson",
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )

    @app.post("/api/documents/{document_id}/excerpts")
    def excerpts(document_id: UUID, payload: ChatRequest, request: Request):
        require_studio(request)
        document = get_document(document_id, require_ready=True)
        try:
            search = DocumentSearch(document.extracted.rows, tokenize=excerpt_tokens) if document.extracted else None
            hits = search_excerpts(payload.question, search)
        except IndexingError:
            raise HTTPException(503, "The pinned PDF excerpts are unavailable locally.") from None
        if document.company_name:
            restricted = corporate_financials(document.company_name)
            hits = [hit for hit in hits if not restricted.search(hit.source_text)]
        return JSONResponse({"excerpts": [
            {"text": hit.source_text, "page": hit.page, "heading_path": hit.heading_path,
             "source_filename": hit.source_filename}
            for hit in hits
        ]}, headers={"Cache-Control": "no-store"})

    return app


def cloud_error(exc, request_id, telemetry, seconds):
    provider = getattr(exc, "provider_diagnostic", None) or {}
    stage = telemetry.get("failed_stage") or provider.get("stage")
    trace_id = getattr(exc, "trace_id", None)
    detail = f"Document chat failed ({exc.code})."
    if stage:
        detail += f" Stage: {stage}."
    if trace_id:
        detail += f" Trace ID: {trace_id}."

    body = {
        "detail": detail,
        "code": exc.code,
        "request_id": str(request_id),
        "trace_id": trace_id,
        "failed_stage": stage,
        "elapsed_seconds": round(seconds, 2),
    }
    for key in ("node_ms", "transport_retries", "embedding_attempts", "qdrant_search_attempts"):
        if key in telemetry:
            body[key] = telemetry[key]

    model_stage = provider.get("stage") or ("verify" if stage == "validate" else stage)
    failed_call = next(
        (call for call in reversed(telemetry.get("model_calls", [])) if call.get("stage") == model_stage),
        {},
    )
    call_fields = (
        "model", "attempts", "validation_error_types", "validation_field_paths",
        "verification_length_field", "verification_expected_length",
        "verification_actual_length", "verification_shape_retry",
        "failover_primary_http_status", "failover_secondary_http_status", "failover_model", "failover_outcome",
    )
    if failed_call:
        body["model_call"] = {key: failed_call[key] for key in call_fields if key in failed_call}
    if (
        exc.code.startswith(("provider_", "invalid_model_response")) and (provider or stage in MODEL_STAGES)
        or exc.code == "deadline_exceeded" and any(
            call.get("stage") == ("verify" if stage == "validate" else stage) and call.get("attempts", 0) > 0
            for call in telemetry.get("model_calls", [])
        )
    ):
        body["can_show_excerpts"] = True

    if provider:
        attempt_fields = (
            "attempt", "model", "http_status", "timeout_ms", "provider_code", "provider_reason", "field_violations",
        )
        body["provider"] = {
            key: provider[key] for key in ("schema_name", "schema_sha256") if key in provider
        }
        body["provider"]["attempts"] = [
            {key: attempt[key] for key in attempt_fields if key in attempt}
            for attempt in provider.get("attempts", [])
        ]
    return body


def cloud_activity(service, result, telemetry, seconds, collection):
    text_provider = "Gemini"
    if isinstance(service.model, AnthropicChat):
        text_provider = "Claude"
    elif isinstance(service.model, OpenRouterChat):
        text_provider = "OpenRouter"
    return {
        "seconds": round(seconds, 2),
        "text_provider": text_provider,
        "replayed": not telemetry,
        "model_calls": [
            {key: call[key] for key in ("stage", "model", "attempts")}
            for call in telemetry.get("model_calls", [])
            if call["attempts"] > 0
        ],
        "embedding_model": telemetry.get("embedding_model"),
        "embedding_attempts": telemetry.get("embedding_attempts"),
        "qdrant_search_attempts": telemetry.get("qdrant_search_attempts"),
        "collection": collection,
        "thread_id": str(result.thread_id),
        "trace_id": trace_id_for(result.request_id, result.thread_id),
    }


ANALYTICS_JS = """
function renderCloudActivity(message, activity) {
  const panel = document.createElement("details");
  panel.className = "cloud-activity";
  panel.open = true;

  const title = document.createElement("summary");
  title.textContent = activity.replayed
    ? "Cloud activity · Saved response"
    : "Cloud activity · " + activity.seconds.toFixed(2) + " s";
  panel.append(title);

  const grid = document.createElement("dl");
  grid.className = "cloud-grid";

  function card(label, lines, idLabel, id) {
    const item = document.createElement("div");
    const heading = document.createElement("dt");
    heading.textContent = label;
    const body = document.createElement("dd");
    for (const line of lines) {
      const row = document.createElement("div");
      row.textContent = line;
      body.append(row);
    }
    if (id) {
      const copy = document.createElement("button");
      copy.type = "button";
      copy.textContent = "Copy " + idLabel;
      copy.addEventListener("click", async () => {
        try {
          await navigator.clipboard.writeText(id);
          copy.textContent = "Copied";
        } catch {
          copy.textContent = id;
        }
      });
      body.append(copy);
    }
    item.append(heading, body);
    grid.append(item);
  }

  const models = new Map();
  for (const call of activity.model_calls) {
    if (!models.has(call.model)) models.set(call.model, new Set());
    models.get(call.model).add(call.stage);
  }
  const modelLines = Array.from(models, ([model, stages]) => (
    model + " · " + Array.from(stages).join(", ")
  ));
  card(activity.text_provider ?? "Gemini", modelLines.length
    ? modelLines
    : [activity.replayed ? "Saved response reused" : "No model call recorded"]);

  card("Gemini embeddings", [
    activity.embedding_attempts > 0
      ? activity.embedding_model + " · " + activity.embedding_attempts + " attempt(s)"
      : "No embedding call recorded",
  ]);
  card("Qdrant Cloud", [
    activity.replayed ? "Saved response reused" : (activity.qdrant_search_attempts ?? 0) + " search attempt(s)",
    activity.collection,
  ]);
  card("Neon", ["Conversation checkpoint · " + activity.thread_id.slice(0, 8)],
       "thread ID", activity.thread_id);
  card("Langfuse", ["Development trace · " + activity.trace_id.slice(0, 8)],
       "trace ID", activity.trace_id);
  panel.append(grid);
  message.append(panel);
}
"""

ANALYTICS_CSS = """
.message.failed {
  padding: 16px 18px;
  border: 1px solid var(--line);
  border-radius: 4px 15px 15px 15px;
  background: #fffdf7;
}
.excerpt-action {
  display: block;
  margin-top: .75rem;
  padding: .4rem .7rem;
  border: 1px solid #a9c2af;
  border-radius: 7px;
  background: #f1f5e8;
  color: #21493f;
}
.excerpt-panel:not(:empty) { margin-top: .75rem; }
.excerpt-panel blockquote {
  margin: .5rem 0 1rem;
  padding-left: .75rem;
  border-left: 2px solid #a9c2af;
}
.sources span {
  color: #1c5143;
  border: 1px solid #d3ddce;
  border-radius: 7px;
  padding: 6px 9px;
  font-size: 12px;
  background: #f1f5e8;
}
.cloud-activity {
  margin-top: 1rem;
  border-top: 1px solid #cddbd2;
  padding-top: .75rem;
  color: #21493f;
  font-size: .875rem;
  white-space: normal;
}
.cloud-activity summary { cursor: pointer; font-weight: 650; }
.cloud-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 220px), 1fr));
  gap: .5rem;
  margin: .7rem 0 0;
}
.cloud-grid > div {
  background: #f4faf5;
  border: 1px solid #d9e6da;
  padding: .65rem .75rem;
  border-radius: 10px;
  overflow-wrap: anywhere;
}
.cloud-grid dt { font-weight: 650; margin-bottom: .25rem; }
.cloud-grid dd { margin: 0; }
.cloud-grid button {
  margin-top: .4rem;
  padding: .2rem .45rem;
  border: 1px solid #a9c2af;
  border-radius: 5px;
  background: #fff;
  color: #21493f;
  cursor: pointer;
}
"""


app = create_app()
