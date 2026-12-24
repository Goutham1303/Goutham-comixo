"""Offline G5/G6 checks for the inner API and the real root-mounted wrapper."""

import asyncio
import logging
from contextlib import contextmanager
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient

from deploy.runtime import deployment
from rag.agent.contracts import ChatResponse
from rag.agent.errors import ChatError
from rag.api.main import create_app
from rag.api.public_errors import PublicErrorMiddleware

TOKEN = "SyntheticTestToken12345678901234567890"
TRACE = "a" * 32
PRIVATE = ("PRIVATE_PROVIDER_ERROR", "PRIVATE_DIAGNOSTIC", "PRIVATE_CODE")
CASES = {
    "provider_throttled": (429, True),
    "provider_invalid_request": (502, False),
    "provider_failure": (503, True),
    "provider_timeout": (504, True),
    "checkpoint_unavailable": (503, True),
    "invalid_model_response": (502, False),
    "thread_not_found": (404, False),
    "thread_busy": (409, True),
    "idempotency_conflict": (409, False),
    "deadline_exceeded": (504, True),
    "auth_unconfigured": (503, False),
    "PRIVATE_CODE": (500, False),
}


class FakeService:
    collection = "fixture_collection"
    deadline = 30
    delay = 9.2

    def run(self, owner, body, request_id, *, deadline):
        question = body.question
        if question == "test-success":
            return ChatResponse(
                request_id=request_id, thread_id=uuid4(),
                outcome="insufficient_evidence", text="Synthetic response.", citations=[],
            )
        if question == "unexpected":
            raise RuntimeError(PRIVATE[0])
        status, retryable = CASES[question]
        error = ChatError(question, status, PRIVATE[0], retryable=retryable)
        error.trace_id = TRACE
        error.provider_diagnostic = {"stage": "verify", "schema_name": PRIVATE[1]}
        if status == 429:
            error.retry_after = self.delay
        raise error


@pytest.fixture(params=["inner", "mounted"])
def api(request, monkeypatch):
    service = FakeService()

    @contextmanager
    def factory():
        yield service

    if request.param == "mounted":
        monkeypatch.setenv("COOKR_DEV_AUTH_TOKEN", TOKEN)
        monkeypatch.setattr("deploy.runtime.require_staging", lambda: {})
        monkeypatch.setattr("deploy.runtime.suppress_provider_logs", lambda: None)
        app = deployment(service_factory=factory, verify=lambda: SimpleNamespace(collection=service.collection))
    else:
        app = create_app(service=service, tokens={TOKEN: "fixture-owner"})
    with TestClient(app) as client:
        yield client, service, request.param


def send(client, question):
    request_id = str(uuid4())
    response = client.post(
        "/v1/chat", json={"question": question},
        headers={"Authorization": f"Bearer {TOKEN}", "Idempotency-Key": request_id},
    )
    return response, request_id


@pytest.mark.parametrize("path", ["/docs", "/openapi.json", "/redoc", "/docs/oauth2-redirect"])
def test_documentation_is_not_public(api, path):
    client, _, _ = api
    response = client.get(path, follow_redirects=False)
    assert response.status_code == 404
    assert set(response.json()) == {"error", "message", "request_id"}


@pytest.mark.parametrize("code", list(CASES))
def test_public_error_does_not_expose_internal_details(api, code, caplog):
    client, _, _ = api
    status, _ = CASES[code]
    # Exercise the application startup logging configuration, not a test-only level.
    response, request_id = send(client, code)
    body = response.json()
    allowed = {"error", "message", "request_id"}
    if status == 429:
        assert response.headers["Retry-After"] == "10"
    else:
        assert "Retry-After" not in response.headers
    assert set(body) == allowed
    assert response.status_code == status
    assert body["error"] == ("internal_error" if code == "PRIVATE_CODE" else code)
    assert body["request_id"] == request_id
    assert response.headers["Cache-Control"] == "no-store"
    assert all(marker not in response.text and marker not in caplog.text for marker in PRIVATE)
    assert TRACE not in response.text
    assert request_id in caplog.text and TRACE in caplog.text
    if status >= 500 or status == 429:
        assert any(record.levelno >= logging.WARNING and request_id in record.getMessage()
                   for record in caplog.records)


@pytest.mark.parametrize("delay", [-1, float("inf"), float("nan"), "10", True, 86401])
def test_invalid_retry_hint_is_not_exposed(api, delay):
    client, service, _ = api
    service.delay = delay
    response, _ = send(client, "provider_throttled")
    assert response.status_code == 429
    assert set(response.json()) == {"error", "message", "request_id"}
    assert "Retry-After" not in response.headers


def test_functionality_and_generic_exception(api):
    client, _, variant = api
    assert client.get("/health/live").status_code == 200
    if variant == "mounted":
        assert client.get("/health/ready").status_code == 200

    unauthenticated = client.post("/v1/chat", json={"question": "test-success"})
    assert unauthenticated.status_code == 401
    assert set(unauthenticated.json()) == {"error", "message", "request_id"}
    assert unauthenticated.headers["WWW-Authenticate"] == "Bearer"
    invalid, _ = send(client, "")
    assert invalid.status_code == 422
    assert set(invalid.json()) == {"error", "message", "request_id"}
    assert invalid.json()["error"] == "invalid_request"
    assert invalid.headers["Cache-Control"] == "no-store"

    response, request_id = send(client, "test-success")
    assert response.status_code == 200
    assert response.json()["request_id"] == request_id

    unexpected, _ = send(client, "unexpected")
    assert unexpected.status_code == 500
    assert set(unexpected.json()) == {"error", "message", "request_id"}
    assert unexpected.json()["error"] == "internal_error"
    assert PRIVATE[0] not in unexpected.text


def test_method_not_allowed_contract(api):
    client, _, _ = api
    response = client.get("/v1/chat")
    assert response.status_code == 405
    assert "POST" in response.headers["Allow"]
    assert set(response.json()) == {"error", "message", "request_id"}


def test_unready_deployment_contract():
    app = deployment()
    # Do not start live dependencies; the root wrapper is intentionally unready.
    response = TestClient(app).post("/v1/chat", json={"question": "test"})
    assert response.status_code == 503
    assert set(response.json()) == {"error", "message", "request_id"}
    assert response.json()["error"] == "staging_unavailable"


def test_unexpected_error_before_chat_service(api, monkeypatch, caplog):
    client, _, _ = api

    def unexpected_auth(*args):
        raise RuntimeError(PRIVATE[0])

    monkeypatch.setattr("rag.api.main.authenticate", unexpected_auth)
    response, request_id = send(client, "test-success")
    assert response.status_code == 500
    assert response.json() == {
        "error": "internal_error",
        "message": "Something went wrong. Please try again later.",
        "request_id": request_id,
    }
    assert response.headers["Cache-Control"] == "no-store"
    assert any(record.levelno >= logging.ERROR and request_id in record.getMessage()
               and "exception_type=RuntimeError" in record.getMessage()
               for record in caplog.records)
    assert PRIVATE[0] not in response.text and PRIVATE[0] not in caplog.text
    assert client.get("/health/live").status_code == 200


def test_unexpected_error_in_deployment_wrapper(caplog):
    app = deployment()

    async def broken_app(scope, receive, send):
        raise RuntimeError(PRIVATE[0])

    app.state.chat_app = broken_app
    response = TestClient(app).post("/v1/chat", json={"question": "test"})
    assert response.status_code == 500
    assert set(response.json()) == {"error", "message", "request_id"}
    assert response.json()["error"] == "internal_error"
    request_id = response.json()["request_id"]
    assert str(UUID(request_id)) == request_id
    assert any(record.levelno >= logging.ERROR and request_id in record.getMessage()
               and "exception_type=RuntimeError" in record.getMessage()
               for record in caplog.records)
    assert PRIVATE[0] not in caplog.text
    assert PRIVATE[0] not in response.text


def test_no_second_response_if_stream_already_started(caplog):
    sent = []

    async def broken_stream(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        raise RuntimeError(PRIVATE[0])

    async def receive():
        return {"type": "http.request", "body": b""}

    async def send_message(message):
        sent.append(message)

    with pytest.raises(RuntimeError, match="Unexpected failure after HTTP response started") as error:
        asyncio.run(PublicErrorMiddleware(broken_stream)({"type": "http"}, receive, send_message))
    assert error.value.__suppress_context__
    assert PRIVATE[0] not in str(error.value) and PRIVATE[0] not in caplog.text
    assert len(sent) == 1 and sent[0]["type"] == "http.response.start"


def test_unexpected_chat_service_failure_logs_type(api, caplog):
    client, _, _ = api
    response, request_id = send(client, "unexpected")
    assert response.status_code == 500
    assert response.json()["request_id"] == request_id
    assert set(response.json()) == {"error", "message", "request_id"}
    assert any(record.levelno >= logging.ERROR and request_id in record.getMessage()
               and "exception_type=RuntimeError" in record.getMessage()
               for record in caplog.records)
    assert PRIVATE[0] not in response.text and PRIVATE[0] not in caplog.text
    assert all(not record.exc_info for record in caplog.records if request_id in record.getMessage())


def test_default_logging_uses_stderr_once_in_fresh_process():
    """Do not rely on pytest's logging configuration or set the log level."""
    import subprocess
    import sys

    script = """
import logging
from rag.api.logging_config import configure_app_logging
root_level = logging.getLogger().level
provider_level = logging.getLogger("httpx").level
configure_app_logging()
configure_app_logging()
assert logging.getLogger().level == root_level
assert logging.getLogger("httpx").level == provider_level
logging.getLogger("rag.api.public_errors").info("api-default-log")
logging.getLogger("cookr_widget.app").warning("widget-default-log")
logging.getLogger("deploy.runtime").error("deployment-default-log")
"""
    result = subprocess.run([sys.executable, "-c", script], capture_output=True,
                            text=True, check=True, timeout=15)
    assert result.stderr.count("api-default-log") == 1
    assert result.stderr.count("widget-default-log") == 1
    assert result.stderr.count("deployment-default-log") == 1
