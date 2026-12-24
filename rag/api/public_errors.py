"""Allowlisted HTTP error contract. Never serialize an internal exception."""

import logging
import math
import re
from uuid import uuid4

from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from rag.agent.errors import ChatError
from rag.api.logging_config import exception_type, http_error_level

LOG = logging.getLogger(__name__)

# Preserve stable existing machine-readable codes for clients and evaluations.
# Messages are static and never derived from the exception text.
MESSAGES = {
    "unauthorized": "Authentication is required.",
    "auth_unconfigured": "Chat is temporarily unavailable.",
    "thread_not_found": "This conversation is unavailable. Start a new chat.",
    "thread_busy": "This conversation is busy. Please try again shortly.",
    "idempotency_conflict": "This request conflicts with an earlier request.",
    "invalid_request": "Please send a nonempty question up to 2000 characters and valid UUIDs.",
    "provider_throttled": "Chat is temporarily busy. Please try again shortly.",
    "provider_invalid_request": "A verified answer is unavailable right now.",
    "provider_failure": "A verified answer is unavailable right now.",
    "provider_timeout": "Your request took too long. Please try again.",
    "deadline_exceeded": "Your request took too long. Please try again.",
    "invalid_model_response": "A verified answer is unavailable right now.",
    "invalid_retrieval_response": "A verified answer is unavailable right now.",
    "checkpoint_unavailable": "Chat is temporarily unavailable.",
    "retrieval_unavailable": "Chat is temporarily unavailable.",
    "chat_configuration": "Chat is temporarily unavailable.",
    "graph_limit": "A verified answer is unavailable right now.",
    "not_found": "The requested resource was not found.",
    "method_not_allowed": "This request method is not supported.",
    "forbidden": "This request is not allowed.",
    "http_error": "The request could not be completed.",
    "staging_unavailable": "Chat is temporarily unavailable.",
    "internal_error": "Something went wrong. Please try again later.",
}


def public_error_response(request, exc):
    request_id = getattr(request.state, "request_id", None) or str(uuid4())
    code = exc.code if exc.code in MESSAGES else "internal_error"
    headers = {"Cache-Control": "no-store"}
    if exc.status == 401:
        headers["WWW-Authenticate"] = "Bearer"

    body = {
        "error": code,
        "message": MESSAGES[code],
        "request_id": request_id,
    }

    # Keep retry advice in the standard HTTP header only.
    # Reject malformed, non-finite or unreasonable hints.
    delay = getattr(exc, "retry_after", None)
    if (exc.status in (429, 503) and (type(delay) is int or type(delay) is float)
            and 0 <= delay <= 86400):
        seconds = math.ceil(delay)
        headers["Retry-After"] = str(seconds)

    # Trace IDs are for authorized operators only. Never log raw exceptions,
    # request text, arbitrary codes or the unfiltered diagnostic object.
    trace_id = getattr(exc, "trace_id", None)
    trace_id = trace_id if isinstance(trace_id, str) and re.fullmatch(r"[0-9a-f]{32}", trace_id) else None
    LOG.log(http_error_level(exc.status), "chat request=%s code=%s status=%s trace_id=%s",
            request_id, code, exc.status, trace_id)

    return JSONResponse(status_code=exc.status, content=body, headers=headers)


def http_error_response(request, exc):
    """Normalize framework-generated errors without exposing exception detail."""
    codes = {401: "unauthorized", 403: "forbidden", 404: "not_found",
             405: "method_not_allowed", 422: "invalid_request"}
    response = public_error_response(
        request, ChatError(codes.get(exc.status_code, "http_error"), exc.status_code, "")
    )
    if exc.status_code == 405:
        allow = next((value for name, value in (exc.headers or {}).items()
                      if name.lower() == "allow"), None)
        if allow:
            response.headers["Allow"] = allow
    return response


class PublicErrorMiddleware:
    """Catch unhandled HTTP failures before the response starts.

    Keep the boundary inside Starlette's server-error middleware so ordinary
    pre-response failures do not get re-raised into server exception logs.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        started = False

        async def track_start(message: Message) -> None:
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
            await send(message)

        try:
            await self.app(scope, receive, track_start)
        except Exception as exc:
            request = Request(scope, receive=receive)
            request_id = getattr(request.state, "request_id", None) or str(uuid4())
            request.state.request_id = request_id
            # Do not log the exception, traceback, headers or request content.
            LOG.error("unexpected HTTP failure request=%s exception_type=%s response_started=%s",
                      request_id, exception_type(exc), started)
            if started:
                # HTTP status and headers are already committed. Abort the
                # response rather than sending a second header or fake success.
                raise RuntimeError("Unexpected failure after HTTP response started.") from None
            response = public_error_response(request, ChatError("internal_error", 500, ""))
            await response(scope, receive, send)
