"""Public chat widget for dynamically registered, versioned site knowledge bases."""

import asyncio
import hashlib
import hmac
import json
import logging
import re
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from secrets import token_urlsafe
from time import monotonic, time
from uuid import UUID, uuid4

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from psycopg import Error
from psycopg_pool import PoolTimeout
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.requests import ClientDisconnect

from rag.agent.contracts import ChatRequest
from rag.agent.errors import ChatError, deadline_error
from rag.agent.service import live_service
from rag.api.chat_progress import CHAT_PROGRESS
from rag.api.logging_config import configure_app_logging, exception_type, http_error_level
from rag.api.public_errors import PublicErrorMiddleware, http_error_response
from deploy.runtime import service_factory_with_budget, verify_checkpoint_schema
from rag.indexing.inputs import ENV_PATH, IndexingError, read_environment
from rag.indexing.providers import PROVIDER_GUARD
from rag.storage.sites import SITE_KEY, SiteRegistry, valid_origin

STATIC = Path(__file__).with_name("static")
SHARED_RENDERER = STATIC.parents[1] / "cookr_studio" / "static" / "chat-renderer.js"
ASSETS = {
    "launcher.js": (STATIC / "launcher.js", "text/javascript"),
    "launcher.css": (STATIC / "launcher.css", "text/css"),
    "widget.js": (STATIC / "widget.js", "text/javascript"),
    "widget.css": (STATIC / "widget.css", "text/css"),
    "chat-renderer.js": (SHARED_RENDERER, "text/javascript"),
    "chat-stream.js": (SHARED_RENDERER.with_name("chat-stream.js"), "text/javascript"),
}
SESSION_SECONDS = 8 * 60 * 60
MAX_BODY = 32 * 1024
MAX_RUNNING = 3
SAFE_TOKEN = re.compile(r"[A-Za-z0-9_-]{43}\.[0-9]{1,12}\.[0-9a-f]{64}", re.ASCII)
LOG = logging.getLogger(__name__)
SECURITY = {"X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer"}
PRIVATE = {**SECURITY, "Cache-Control": "no-store"}


@dataclass(frozen=True)
class WidgetSettings:
    origin: str
    frame_ancestors: tuple[str, ...]
    secret: bytes = field(repr=False)

    @classmethod
    def from_environment(cls, values):
        origin = (values.get("COOKR_WIDGET_ORIGIN") or "").strip()
        ancestors = tuple(dict.fromkeys((values.get("COOKR_WIDGET_FRAME_ANCESTORS") or "").split()))
        secret = (values.get("COOKR_WIDGET_SESSION_SECRET") or "").strip()
        if not valid_origin(origin) or not 1 <= len(ancestors) <= 10 or not all(
            valid_origin(item) for item in ancestors
        ):
            raise RuntimeError("Set the widget origin and exact allowed frame origins. Use HTTPS outside loopback.")
        if not re.fullmatch(r"[0-9a-fA-F]{64}", secret):
            raise RuntimeError("Set COOKR_WIDGET_SESSION_SECRET to a random 32-byte key encoded as 64 hex characters.")
        return cls(origin, ancestors, bytes.fromhex(secret))

    def sign(self, release, value):
        signed = f"widget-v2|{release.site_key}|{release.version}|{value}"
        return hmac.new(self.secret, signed.encode("ascii"), hashlib.sha256).hexdigest()

    def mint(self, release):
        value = f"{token_urlsafe(32)}.{int(time()) + SESSION_SECONDS}"
        return f"{value}.{self.sign(release, value)}"

    def owner(self, token, release):
        if not SAFE_TOKEN.fullmatch(token):
            return None
        value, signature = token.rsplit(".", 1)
        nonce, expires = value.split(".")
        if int(expires) <= int(time()) or not hmac.compare_digest(self.sign(release, value), signature):
            return None
        return f"widget:{release.site_key}:{release.version}:{nonce}"


class Window:
    """One bounded minute of counters per worker. All calls run on the app event loop."""

    def __init__(self):
        self.minute = -1
        self.counts = {}

    def charge(self, limits):
        now = monotonic()
        minute = int(now // 60)
        if minute != self.minute:
            self.minute = minute
            self.counts.clear()
        if any(self.counts.get(key, 0) >= cap for key, cap in limits):
            return max(1, 60 - int(now % 60))
        for key, _ in limits:
            self.counts[key] = self.counts.get(key, 0) + 1
        return None


def error(message, status, code, *, retry_after=None, request_id=None):
    headers = PRIVATE if retry_after is None else {**PRIVATE, "Retry-After": str(retry_after)}
    request_id = str(request_id or uuid4())
    LOG.log(http_error_level(status), "widget error request=%s code=%s status=%s", request_id, code, status)
    return JSONResponse({"error": code, "message": message, "request_id": request_id},
                        status_code=status, headers=headers)


def browser_request_id(request: Request) -> UUID | None:
    """Correlate a valid client UUID without trusting arbitrary header text.

    Parsing before rate limiting does not authorize a request or change the
    order of rejection. Missing or invalid IDs are never echoed to clients.
    """
    try:
        request_id = UUID(request.headers.get("idempotency-key", ""))
    except ValueError:
        return None
    request.state.request_id = str(request_id)
    return request_id


def get_release(request):
    request_id = getattr(request.state, "request_id", None)
    keys = request.query_params.getlist("site")
    if len(keys) != 1 or not SITE_KEY.fullmatch(keys[0]):
        return error("This chat is not configured.", 404, "unknown_site", request_id=request_id)
    try:
        release = request.app.state.registry.get(keys[0])
    except (Error, PoolTimeout, IndexingError):
        return error("Chat is temporarily unavailable.", 503, "registry_unavailable", request_id=request_id)
    if release is None:
        return error("This chat is not configured.", 404, "unknown_site", request_id=request_id)
    return release


async def chat_body(request, *, request_id: UUID):
    if request.headers.get("content-type", "").split(";", 1)[0].lower().strip() != "application/json":
        return error("Send the question as JSON.", 415, "invalid_content_type", request_id=request_id)
    buffer = bytearray()
    try:
        async for chunk in request.stream():
            if len(buffer) + len(chunk) > MAX_BODY:
                return error("The request is too large.", 413, "body_too_large", request_id=request_id)
            buffer.extend(chunk)
        return ChatRequest.model_validate(json.loads(buffer), strict=False)
    except (ValidationError, ValueError, ClientDisconnect):
        return error("Enter a question of up to 2,000 characters.", 422, "invalid_question", request_id=request_id)


@contextmanager
def widget_service():
    deadline = monotonic() + 90

    def guard():
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise IndexingError("Widget startup timed out while checking the index and storage.")
        return min(remaining, 12)

    with service_factory_with_budget(lambda: live_service(pinned=False), guard) as service:
        verify_checkpoint_schema(service, include_widget=True)
        yield service


def site_chunks(service, release):
    rows = service.site_index.restore(str(release.doc_id), release.chunk_ids, release.version)
    if rows is None:
        raise IndexingError("The active site index could not be verified.")
    return rows


def create_app(service_factory=widget_service, *, settings=None, registry_factory=None):
    @asynccontextmanager
    async def lifespan(app):
        configure_app_logging()
        app.state.config = settings or WidgetSettings.from_environment(read_environment(ENV_PATH))
        app.state.window = Window()
        app.state.running = 0
        app.state.chat_tasks = set()
        with service_factory() as service:
            # The public entry point never exports prompts, raw responses or evidence to tracing.
            service.trace_content = False
            app.state.service = service
            app.state.registry = (registry_factory(service) if registry_factory else SiteRegistry(service.threads.pool))
            # Catalog is read fresh for each turn. Cache only verified immutable release chunks.
            app.state.site_chunks = lru_cache(maxsize=8)(lambda release: site_chunks(service, release))
            try:
                yield
            finally:
                if app.state.chat_tasks:
                    await asyncio.gather(*app.state.chat_tasks, return_exceptions=True)

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(PublicErrorMiddleware)

    app.add_exception_handler(StarletteHTTPException, http_error_response)

    @app.get("/health/live")
    def health():
        return {"status": "ok"}

    @app.get("/widget/assets/{name}")
    def asset(name: str):
        if name not in ASSETS:
            return error("Asset not found.", 404, "not_found")
        path, media_type = ASSETS[name]
        return FileResponse(path, media_type=media_type, headers={**SECURITY, "Cache-Control": "no-cache"})

    @app.get("/widget")
    def widget(request: Request):
        release = get_release(request)
        if isinstance(release, JSONResponse):
            return release
        allowed = set(request.app.state.config.frame_ancestors)
        origins = " ".join(origin for origin in release.frame_origins if origin in allowed) or "'none'"
        policy = (
            "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
            "base-uri 'none'; form-action 'none'; "
            f"frame-ancestors {origins}"
        )
        return FileResponse(STATIC / "widget.html", media_type="text/html",
                            headers={**PRIVATE, "Content-Security-Policy": policy})

    @app.post("/widget/session")
    async def session(request: Request):
        state = request.app.state
        if request.headers.get("origin") != state.config.origin:
            return error("Open the chat from its widget page.", 403, "invalid_origin")
        request_id = browser_request_id(request)  # Optional for session creation.
        ip = request.client.host if request.client else "unknown"
        after = state.window.charge([(("sessions",), 120), (("sessions", ip), 12)])
        if after is not None:
            return error("Too many requests. Try again shortly.", 429, "rate_limited",
                         retry_after=after, request_id=request_id)
        release = await run_in_threadpool(get_release, request)
        if isinstance(release, JSONResponse):
            return release
        return JSONResponse({
            "token": state.config.mint(release), "pdf_url": release.pdf_url, "display_name": release.display_name,
        }, headers=PRIVATE)

    @app.post("/widget/chat")
    async def chat(request: Request):
        state = request.app.state
        if request.headers.get("origin") != state.config.origin:
            return error("Open the chat from its widget page.", 403, "invalid_origin")
        request_id = browser_request_id(request)
        ip = request.client.host if request.client else "unknown"
        after = state.window.charge([(("chat",), 60), (("chat", ip), 15)])
        if after is not None:
            return error("Too many messages. Try again shortly.", 429, "rate_limited",
                         retry_after=after, request_id=request_id)
        release = await run_in_threadpool(get_release, request)
        if isinstance(release, JSONResponse):
            return release
        credentials = request.headers.get("authorization", "")
        owner = state.config.owner(credentials[7:], release) if credentials.startswith("Bearer ") else None
        if owner is None:
            return error("This chat session expired. Reconnect to use the active guide.", 401, "session_expired",
                         request_id=request_id)
        if request_id is None:
            return error("A valid request ID is required.", 422, "invalid_request_id")

        after = state.window.charge([(("owner", owner), 8)])
        if after is not None:
            return error("Too many messages. Try again shortly.", 429, "rate_limited",
                         retry_after=after, request_id=request_id)
        body = await chat_body(request, request_id=request_id)
        if not isinstance(body, ChatRequest):
            return body
        if state.running >= MAX_RUNNING:
            return error("Chat is busy. Try again shortly.", 503, "busy", retry_after=2, request_id=request_id)
        state.running += 1
        if request.headers.get("accept") != "application/x-ndjson":
            return await run_chat(state, release, owner, body, request_id)

        loop = asyncio.get_running_loop()
        queue = asyncio.Queue()

        def emit_stage(stage):
            if message := CHAT_PROGRESS.get(stage):
                loop.call_soon_threadsafe(queue.put_nowait, {"type": "progress", "message": message})

        async def complete():
            result = await run_chat(state, release, owner, body, request_id, on_stage=emit_stage)
            event = {"type": "answer" if result.status_code == 200 else "error", "data": json.loads(result.body)}
            if result.status_code != 200:
                event["status"] = result.status_code
            queue.put_nowait(event)

        # Keep the accepted turn alive until its receipt is committed, even if the iframe disconnects.
        task = asyncio.create_task(complete())
        state.chat_tasks.add(task)
        task.add_done_callback(state.chat_tasks.discard)

        async def events():
            yield json.dumps({"type": "progress", "message": "Starting chat…"}) + "\n"
            last = None
            while True:
                event = await queue.get()
                if event["type"] != "progress":
                    yield json.dumps(event) + "\n"
                    return
                if event["message"] != last:
                    last = event["message"]
                    yield json.dumps(event) + "\n"

        return StreamingResponse(
            events(), media_type="application/x-ndjson",
            headers={**PRIVATE, "X-Accel-Buffering": "no"},
        )

    return app


async def run_chat(state, release, owner, body, request_id, *, on_stage=None):
    deadline = monotonic() + state.service.deadline

    def guard():
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise deadline_error()
        return remaining

    def run():
        token = PROVIDER_GUARD.set(guard)
        try:
            return state.service.run(
                owner, body, request_id, deadline=deadline, record_scope_excerpts=False, on_stage=on_stage,
                company_name=release.display_name,
                retriever_factory=lambda: state.service.site_index.retriever(
                    str(release.doc_id), state.site_chunks(release),
                ),
            )
        finally:
            PROVIDER_GUARD.reset(token)

    try:
        result = await run_in_threadpool(run)
        return JSONResponse(result.model_dump(mode="json"), headers=PRIVATE)
    except ChatError as exc:
        # Never return provider diagnostics, prompts, thread ownership details or credentials.
        LOG.log(http_error_level(exc.status), "widget chat request=%s status=%s", request_id, exc.status)
        if exc.code == "thread_not_found":
            return error("This conversation is unavailable. Start a new chat.", 404, "thread_not_found",
                         request_id=request_id)
        if exc.status == 409:
            return error("This conversation is busy. Try again shortly.", 409, "conflict", request_id=request_id)
        return error("A verified answer is unavailable right now. Please retry.", 503, "chat_unavailable",
                     request_id=request_id)
    except Exception as exc:  # noqa: BLE001 - exceptions may contain provider credentials
        LOG.error("widget chat failed request=%s exception_type=%s", request_id, exception_type(exc))
        return error("Chat is unavailable right now. Please retry.", 503, "chat_unavailable", request_id=request_id)
    finally:
        state.running -= 1


app = create_app()
