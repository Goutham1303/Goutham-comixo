import asyncio
import hmac
import logging
import os
from contextlib import ExitStack, asynccontextmanager
from threading import Lock
from time import monotonic
from typing import Annotated
from uuid import UUID, uuid4

from fastapi import FastAPI, Header, Request, Security
from fastapi.exceptions import RequestValidationError
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from starlette.exceptions import HTTPException as StarletteHTTPException

from rag.agent.contracts import ChatRequest, ChatResponse
from rag.agent.errors import ChatError, deadline_error
from rag.agent.service import live_service
from rag.agent.settings import chat_settings, settings_values
from rag.api.logging_config import configure_app_logging, exception_type
from rag.api.public_errors import PublicErrorMiddleware, http_error_response, public_error_response
from rag.indexing.inputs import IndexingError
from rag.indexing.providers import PROVIDER_GUARD

BEARER = HTTPBearer(auto_error=False)
LOG = logging.getLogger(__name__)


def authenticate(credentials, tokens):
    if tokens is None:
        configured = os.getenv("COOKR_DEV_AUTH_TOKEN", "")
        if len(configured) < 32 or not configured.isascii() or not configured.isalnum():
            raise ChatError("auth_unconfigured", 503, "Configure a local development bearer token.")
        tokens = {configured: "local-dev"}
    supplied = credentials.credentials if credentials else ""
    for token, owner in tokens.items():
        if hmac.compare_digest(supplied.encode(), token.encode()):
            return owner
    raise ChatError("unauthorized", 401, "A valid development bearer token is required.")


def create_app(service=None, tokens=None):
    slot, lock = [service], Lock()

    @asynccontextmanager
    async def lifespan(app):
        configure_app_logging()
        with ExitStack() as stack:
            app.state.resources = stack
            yield
        if service is None:
            slot[0] = None

    app = FastAPI(title="Cookr RAG", lifespan=lifespan, docs_url=None,
                  redoc_url=None, openapi_url=None)
    app.add_middleware(PublicErrorMiddleware)

    @app.get("/health/live")
    def liveness() -> dict[str, str]:
        return {"status": "ok"}

    app.add_exception_handler(StarletteHTTPException, http_error_response)

    @app.exception_handler(ChatError)
    async def chat_error(request: Request, exc: ChatError):
        return public_error_response(request, exc)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        return public_error_response(request, ChatError("invalid_request", 422, ""))

    @app.post("/v1/chat", response_model=ChatResponse)
    async def chat(
        body: ChatRequest,
        request: Request,
        credentials: Annotated[HTTPAuthorizationCredentials | None, Security(BEARER)],
        request_key: Annotated[UUID | None, Header(alias="Idempotency-Key")] = None,
    ):
        request_id = request_key or uuid4()
        request.state.request_id = str(request_id)
        owner = authenticate(credentials, tokens)
        try:
            ready = slot[0]
            budget = ready.deadline if ready is not None else chat_settings(settings_values(), persistent=False).deadline
            deadline = monotonic() + budget

            def guard():
                remaining = deadline - monotonic()
                if remaining <= 0:
                    raise deadline_error()
                return remaining

            def work():
                token = PROVIDER_GUARD.set(guard)
                try:
                    if not lock.acquire(timeout=max(0, deadline - monotonic())):
                        raise deadline_error()
                    try:
                        guard()
                        if slot[0] is None:
                            slot[0] = app.state.resources.enter_context(live_service())
                    finally:
                        lock.release()
                    return slot[0].run(owner, body, request_id, deadline=deadline)
                finally:
                    PROVIDER_GUARD.reset(token)

            async with asyncio.timeout(budget):
                return await asyncio.to_thread(work)
        except TimeoutError:
            raise deadline_error() from None
        except IndexingError:
            raise ChatError("retrieval_unavailable", 503, "The verified development index is unavailable.",
                            retryable=True) from None
        except ChatError:
            raise
        except Exception as exc:  # noqa: BLE001 - report an opaque fault rather than SDK or DSN details
            LOG.error("unexpected chat failure request=%s exception_type=%s", request_id, exception_type(exc))
            raise ChatError("internal_error", 500, "The chat request could not be completed.") from None

    return app


app = create_app()
