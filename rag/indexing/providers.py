"""SDK adapters with bounded retries and redacted diagnostics."""

import math
from collections.abc import Callable
from contextvars import ContextVar
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from time import sleep

import httpx
from google import genai
from google.genai import errors, types
from qdrant_client import QdrantClient
from qdrant_client.common.client_exceptions import ResourceExhaustedResponse
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse


from rag.agent.errors import ChatError
from rag.indexing.inputs import IndexingError

TRANSIENT_STATUS = {408, 429, 500, 502, 503, 504, 529}
MIN_RETRY_WINDOW_SECONDS = 1.0
PROVIDER_GUARD: ContextVar[Callable[[], float] | None] = ContextVar(
    "provider_guard", default=None
)


class ProviderError(IndexingError):
    def __init__(self, message, *, reason, retryable, attempts):
        super().__init__(message)
        self.reason, self.retryable, self.attempts = reason, retryable, attempts
        self.retry_after: float | None = None


def provider_failure(exc):
    if isinstance(exc, ResourceExhaustedResponse):
        return "HTTP 429", True
    if isinstance(exc, ResponseHandlingException):
        exc = exc.source
    status = (
        exc.code if isinstance(exc, errors.APIError)
        else exc.status_code if isinstance(exc, UnexpectedResponse)
        else exc.response.status_code if isinstance(exc, httpx.HTTPStatusError)
        else None
    )
    if type(status) is int and 100 <= status <= 599:
        return f"HTTP {status}", status in TRANSIENT_STATUS
    if isinstance(exc, (httpx.TimeoutException, TimeoutError)):
        return "request timed out", True
    if isinstance(exc, (httpx.NetworkError, httpx.RemoteProtocolError, ConnectionError)):
        return "network connection failed", True
    # google-genai can use httpx2 in place of httpx.
    if type(exc).__module__.startswith(("httpx2.", "httpcore.")) and any(
        cls.__name__ in {"TimeoutException", "NetworkError", "RemoteProtocolError"} for cls in type(exc).__mro__
    ):
        timeout = "Timeout" in type(exc).__name__
        return ("request timed out" if timeout else "network connection failed"), True
    return "unexpected provider response or client configuration error", False


def remaining_budget():
    guard = PROVIDER_GUARD.get()
    return guard() if guard else None


def retry_delay(exc):
    if isinstance(exc, ResourceExhaustedResponse):
        return max(0, exc.retry_after_s)
    headers = getattr(getattr(exc, "response", None), "headers", {}) or getattr(exc, "headers", {})
    value = headers.get("retry-after") if headers else None
    if value is None and isinstance(getattr(exc, "details", None), dict):
        error = exc.details.get("error", exc.details)
        details = error.get("details", []) if isinstance(error, dict) else []
        for item in details if isinstance(details, list) else ():
            if isinstance(item, dict) and item.get("@type") == "type.googleapis.com/google.rpc.RetryInfo":
                value = str(item.get("retryDelay", "")).removesuffix("s")
                break
    if value is None:
        return None

    try:
        delay = float(value)
    except (ValueError, TypeError):
        if not isinstance(value, str):
            return None
        try:
            delay = (parsedate_to_datetime(value) - datetime.now(UTC)).total_seconds()
        except (ValueError, TypeError, AttributeError, OverflowError):
            return None

    return max(0, delay) if math.isfinite(delay) else None


PAUSE_ON_THROTTLE = ContextVar("pause_on_throttle", default=False)


def provider_call(operation, action, retries, *, hint=None):
    guard = PROVIDER_GUARD.get()
    for attempt in range(retries + 1):
        if guard is not None:
            guard()
        try:
            result = action()
        except (IndexingError, ChatError):
            raise
        except Exception as exc:  # noqa: BLE001 - SDK exceptions can carry request secrets
            reason, transient = provider_failure(exc)
            remaining = guard() if guard is not None and reason != "HTTP 400" else None
            delay = retry_delay(exc)
            backoff = max(min(0.5 * 2**attempt, 2), delay or 0)
            if (not transient or attempt == retries or backoff > 2
                    or (remaining is not None and remaining - backoff < MIN_RETRY_WINDOW_SECONDS)
                    or (reason == "HTTP 429" and PAUSE_ON_THROTTLE.get())):
                suffix = f"; {hint}" if hint else ""
                failure = ProviderError(
                    f"{operation} failed ({reason}, {attempt + 1} attempt(s)){suffix}",
                    reason=reason, retryable=transient, attempts=attempt + 1,
                )
                failure.retry_after = delay
                raise failure from None
        else:
            if guard is not None:
                guard()
            return result
        sleep(backoff)


def normalized_vector(values, dimensions):
    if not isinstance(values, list) or len(values) != dimensions:
        raise IndexingError("embedding vector has the wrong number of values")
    if not all(type(value) in (float, int) and math.isfinite(value) for value in values):
        raise IndexingError("embedding vector contains invalid or non-finite data")
    norm = math.hypot(*values)
    if not math.isfinite(norm) or not norm:
        raise IndexingError("embedding vector norm is zero or non-finite")
    return [value / norm for value in values]


def embed(gemini, texts, contract, *, task, operation, counters, retries):
    def request():
        counters[task] += 1
        budget = remaining_budget()
        options = types.HttpOptions(timeout=max(1, int(budget * 1000))) if budget is not None else None
        return gemini.models.embed_content(
            model=contract.embedding_model,
            contents=texts,
            config=types.EmbedContentConfig(task_type=task, output_dimensionality=contract.dimensions, http_options=options),
        )

    result = provider_call(operation, request, retries)
    embeddings = getattr(result, "embeddings", None)
    if not isinstance(embeddings, list) or len(embeddings) != len(texts) or getattr(result, "truncated", False):
        raise IndexingError(f"{operation} returned a mismatched embedding count or truncated inputs")
    vectors = []
    # The synchronous batch response follows request order and has no per-item ID.
    for position, item in enumerate(embeddings, 1):
        try:
            vectors.append(normalized_vector(getattr(item, "values", None), contract.dimensions))
        except IndexingError as exc:
            raise IndexingError(f"{operation}, item {position}: {exc}") from None
    return vectors


def gemini_client(settings):
    return genai.Client(
        api_key=settings.gemini_key,
        vertexai=False,
        http_options=types.HttpOptions(
            base_url="https://generativelanguage.googleapis.com", api_version="v1beta",
            timeout=settings.timeout * 1000, retry_options=types.HttpRetryOptions(attempts=1),
            client_args={"trust_env": False, "follow_redirects": False},
        ),
    )


def bound_qdrant_request(request):
    budget = remaining_budget()
    if budget is not None:
        timeouts = request.extensions["timeout"]
        for key, cap in timeouts.items():
            timeouts[key] = min(cap, budget) if cap is not None else budget


def qdrant_client(settings):
    return QdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_key,
        timeout=settings.timeout,
        cloud_inference=True,
        event_hooks={"request": [bound_qdrant_request]},
        check_compatibility=False,
        trust_env=False,
        follow_redirects=False,
    )
