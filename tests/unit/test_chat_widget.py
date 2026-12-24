import json
import logging
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace
from threading import Event
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient

from cookr_widget.app import MAX_BODY, WidgetSettings, create_app
from rag.agent.contracts import ChatResponse
from rag.agent.errors import ChatError
from rag.storage.sites import SiteRelease

ORIGIN = "http://127.0.0.1:8766"
HOST = "http://127.0.0.1:5500"
HEADERS = {"Origin": ORIGIN}


@pytest.fixture
def widget():
    settings = WidgetSettings.from_environment({
        "COOKR_WIDGET_ORIGIN": ORIGIN,
        "COOKR_WIDGET_FRAME_ANCESTORS": f"{HOST} https://www.cookr.in",
        "COOKR_WIDGET_SESSION_SECRET": "a7" * 32,
    })

    cookr = SiteRelease("cookr", "Cookr", uuid4(), "a" * 64, ("1" * 64,), (HOST, "https://www.cookr.in"))
    first = SiteRelease("firstclub", "First Club", uuid4(), "b" * 64, ("2" * 64,), (HOST,))
    releases = {"cookr": cookr, "firstclub": first}

    class Service:
        deadline = 15
        index_loads = []
        retrievers = []
        trace_content = True
        threads = {}
        calls = []
        fail = False

        def restore(self, doc_id, chunk_ids, version):
            self.index_loads.append((doc_id, version))
            return ((doc_id, chunk_ids),)

        def retriever(self, doc_id, rows):
            assert rows[0][0] == doc_id
            return doc_id

        def run(self, owner, body, request_id, *, record_scope_excerpts, on_stage=None,
                company_name, deadline, retriever_factory):
            self.retrievers.append((company_name, retriever_factory()))
            self.calls.append((owner, body, request_id, record_scope_excerpts))
            if on_stage:
                for stage in ("resolve", "scope", "retrieve", "generate", "validate"):
                    on_stage(stage)
                if hasattr(self, "before_answer"):
                    self.before_answer()
            if self.fail:
                raise ChatError("provider_invalid_request", 502, "PRIVATE provider diagnostic")
            thread_id = body.thread_id or uuid4()
            if self.threads.setdefault(thread_id, owner) != owner:
                raise ChatError("thread_not_found", 404, "PRIVATE thread owner")
            return ChatResponse(request_id=request_id, thread_id=thread_id, text="Fixture answer.",
                                outcome="answer", citations=[])

    service = Service()
    service.site_index = service
    service.releases = releases

    @contextmanager
    def factory():
        yield service

    with TestClient(create_app(factory, settings=settings, registry_factory=lambda _: SimpleNamespace(get=releases.get)), base_url=ORIGIN) as client:
        yield client, service, settings


def token(client, site="cookr"):
    result = client.post(f"/widget/session?site={site}", headers=HEADERS)
    assert result.status_code == 200
    assert "set-cookie" not in result.headers
    return result.json()["token"]


def auth(value):
    return {**HEADERS, "Authorization": f"Bearer {value}", "Idempotency-Key": str(uuid4())}


def test_widget_only_allows_registered_sites_and_configured_frame_origins(widget):
    client, _, _ = widget
    page = client.get("/widget?site=cookr")
    assert page.status_code == 200 and 'type="file"' not in page.text
    assert f"frame-ancestors {HOST} https://www.cookr.in" in page.headers["content-security-policy"]
    assert page.headers["cache-control"] == "no-store"
    for suffix in ("", "?site=unknown", "?site=cookr&site=other", "?site=https://example.com/a.pdf"):
        assert client.get("/widget" + suffix).status_code == 404
    assert client.get("/widget/assets/chat-renderer.js").status_code == 200
    missing = client.get("/widget/assets/widget.html")
    assert missing.status_code == 404
    assert set(missing.json()) == {"error", "message", "request_id"}
    unknown_route = client.post("/api/documents", files={"file": b"file"})
    assert unknown_route.status_code == 404
    assert set(unknown_route.json()) == {"error", "message", "request_id"}
    assert client.post("/widget/session?site=cookr", headers={"Origin": HOST}).status_code == 403


def test_widget_issues_isolated_sessions_and_logs_reasons_only(widget):
    client, service, _ = widget
    a, b = auth(token(client)), auth(token(client))
    first = client.post("/widget/chat?site=cookr", headers=a, json={"question": "What is Cookr?"})
    assert first.status_code == 200 and first.json()["request_id"] == a["Idempotency-Key"]
    thread = first.json()["thread_id"]
    follow = {"question": "Who runs it?", "thread_id": thread}
    assert client.post("/widget/chat?site=cookr", headers=a, json=follow).status_code == 200
    refused = client.post("/widget/chat?site=cookr", headers=b, json=follow)
    assert refused.status_code == 404 and "PRIVATE" not in refused.text
    assert service.calls[0][0] == service.calls[1][0] != service.calls[2][0]
    assert all(call[0].startswith("widget:cookr:") and call[3] is False for call in service.calls)
    assert service.trace_content is False


def test_widget_rejects_expired_tokens_large_requests_and_private_errors(widget, monkeypatch):
    client, service, settings = widget
    session = token(client)
    headers = auth(session)
    data = {"question": "What is Cookr?"}
    assert client.post("/widget/chat?site=other", headers=headers, json=data).status_code == 404
    assert client.post("/widget/chat?site=cookr", headers={**headers, "Origin": HOST}, json=data).status_code == 403
    assert client.post("/widget/chat?site=cookr", headers=auth("x" + session), json=data).status_code == 401
    invalid = client.post("/widget/chat?site=cookr", headers=headers, json={"question": "  "})
    assert invalid.status_code == 422 and invalid.json()["request_id"] == headers["Idempotency-Key"]
    oversized = client.post("/widget/chat?site=cookr", headers={**headers, "Content-Type": "application/json"},
                            content=b"x" * (MAX_BODY + 1))
    assert oversized.status_code == 413 and oversized.json()["request_id"] == headers["Idempotency-Key"]
    service.fail = True
    reply = client.post("/widget/chat?site=cookr", headers=headers, json=data)
    assert reply.status_code == 503 and "PRIVATE" not in reply.text
    assert set(reply.json()) == {"error", "message", "request_id"}
    assert reply.json()["request_id"] == headers["Idempotency-Key"]
    expiry = int(session.split(".")[1])
    monkeypatch.setattr("cookr_widget.app.time", lambda: expiry)
    assert settings.owner(session, service.releases["cookr"]) is None
    assert client.post("/widget/chat?site=cookr", headers=headers, json=data).status_code == 401


def test_widget_bounds_session_issuance_and_chat_attempts(widget, monkeypatch):
    client, service, _ = widget
    monkeypatch.setattr("cookr_widget.app.monotonic", lambda: 241.0)
    headers = auth(token(client))
    for _ in range(8):
        assert client.post("/widget/chat?site=cookr", headers=headers, json={"question": "Hello"}).status_code == 200
    rejected = client.post("/widget/chat?site=cookr", headers=headers, json={"question": "Hello"})
    assert rejected.status_code == 429 and rejected.headers["retry-after"] == "59"
    assert set(rejected.json()) == {"error", "message", "request_id"}
    assert rejected.json()["request_id"] == headers["Idempotency-Key"]
    assert len(service.calls) == 8
    for _ in range(11):
        token(client)
    request_id = str(uuid4())
    rejected_session = client.post("/widget/session?site=cookr", headers={**HEADERS, "Idempotency-Key": request_id})
    assert rejected_session.status_code == 429
    assert rejected_session.json()["request_id"] == request_id


@pytest.mark.parametrize("origin", [
    "https://www.cookr.in;frame-ancestors *",
    "https://www.cookr.in/app",
    "https://www.cookr.in:443",
    "http://www.cookr.in",
    "https://user@www.cookr.in",
])
def test_widget_rejects_unsafe_or_noncanonical_origins(origin):
    with pytest.raises(RuntimeError, match="exact allowed frame origins"):
        WidgetSettings.from_environment({
            "COOKR_WIDGET_ORIGIN": ORIGIN, "COOKR_WIDGET_FRAME_ANCESTORS": origin,
            "COOKR_WIDGET_SESSION_SECRET": "a7" * 32,
        })


def test_widget_progress_reaches_the_client_before_the_verified_answer(widget):
    client, service, _ = widget
    headers = {**auth(token(client)), "Accept": "application/x-ndjson", "Content-Type": "application/json"}
    verified = Event()
    events = []

    def before_answer():
        assert verified.wait(timeout=5), "No progress reached the client while the turn was in verification"

    async def send(message):
        if message["type"] == "http.response.start":
            assert message["status"] == 200
            assert dict(message["headers"])[b"content-type"].startswith(b"application/x-ndjson")
            assert dict(message["headers"])[b"x-accel-buffering"] == b"no"
        elif message.get("body"):
            event = json.loads(message["body"])
            events.append(event)
            if event.get("message") == "Checking the answer against the sources…":
                verified.set()

    async def receive():
        return {"type": "http.request", "body": b'{"question":"What is Cookr?"}'}

    service.before_answer = before_answer
    client.portal.call(client.app, {
        "type": "http", "http_version": "1.1", "asgi": {"version": "3.0", "spec_version": "2.4"},
        "method": "POST", "scheme": "http", "path": "/widget/chat", "query_string": b"site=cookr",
        "headers": [(name.lower().encode(), value.encode()) for name, value in headers.items()],
        "client": ("127.0.0.1", 17000), "server": ("127.0.0.1", 8766),
    }, receive, send)

    assert [event["message"] for event in events[:-1]] == [
        "Starting chat…", "Checking your request…", "Searching the document…",
        "Drafting the answer…", "Checking the answer against the sources…",
    ]
    assert all(event["type"] == "progress" for event in events[:-1])
    assert events[-1]["type"] == "answer"
    assert events[-1]["data"]["request_id"] == headers["Idempotency-Key"]
    assert events[-1]["data"]["text"] == "Fixture answer."
    assert client.app.state.running == 0


def test_widget_stream_failure_has_safe_terminal_event(widget):
    client, service, _ = widget
    service.fail = True
    headers = {**auth(token(client)), "Accept": "application/x-ndjson"}
    response = client.post("/widget/chat?site=cookr", headers=headers, json={"question": "What is Cookr?"})
    assert response.status_code == 200
    events = [json.loads(line) for line in response.text.splitlines()]
    assert all(event["type"] == "progress" for event in events[:-1])
    assert events[-1]["type"] == "error"
    assert events[-1]["status"] == 503 and events[-1]["data"]["error"] == "chat_unavailable"
    assert set(events[-1]["data"]) == {"error", "message", "request_id"}
    assert events[-1]["data"]["request_id"] == headers["Idempotency-Key"]
    assert "PRIVATE" not in response.text and client.app.state.running == 0

    rejected = client.post("/widget/chat?site=cookr", headers={**headers, "Authorization": "Bearer invalid"},
                           json={"question": "What is Cookr?"})
    assert rejected.status_code == 401 and rejected.json()["error"] == "session_expired"
    assert set(rejected.json()) == {"error", "message", "request_id"}


def test_published_sites_are_isolated_and_stale_tokens_cannot_cross_versions(widget):
    client, service, _ = widget
    a = auth(token(client, "cookr"))
    b = auth(token(client, "firstclub"))
    data = {"question": "What do you offer?"}
    assert client.post("/widget/chat?site=cookr", headers=a, json=data).status_code == 200
    assert client.post("/widget/chat?site=firstclub", headers=a, json=data).status_code == 401
    assert client.post("/widget/chat?site=firstclub", headers=b, json=data).status_code == 200
    assert "https://www.cookr.in" not in client.get("/widget?site=firstclub").headers["content-security-policy"]
    assert service.retrievers == [(site.display_name, str(site.doc_id)) for site in service.releases.values()]

    old = service.releases["cookr"]
    service.releases["cookr"] = replace(old, doc_id=uuid4(), index_fingerprint="c" * 64)
    assert client.post("/widget/chat?site=cookr", headers=a, json=data).status_code == 401
    fresh = auth(token(client, "cookr"))
    for _ in range(2):
        assert client.post("/widget/chat?site=cookr", headers=fresh, json=data).status_code == 200
    assert service.retrievers[-1] == ("Cookr", str(service.releases["cookr"].doc_id))
    assert len(service.index_loads) == 3


@pytest.mark.parametrize("path,method", [
    ("/widget?site=cookr", "GET"),
    ("/widget/session?site=cookr", "POST"),
    ("/widget/chat?site=cookr", "POST"),
])
def test_unexpected_registry_error_uses_public_contract(widget, monkeypatch, caplog, path, method):
    client, _, _ = widget
    private = "PRIVATE_REGISTRY_FAILURE"

    def broken_registry(site):
        raise RuntimeError(private)

    monkeypatch.setattr(client.app.state.registry, "get", broken_registry)
    with caplog.at_level(logging.INFO, logger="rag.api.public_errors"):
        response = client.request(method, path, headers=HEADERS)
    assert response.status_code == 500
    body = response.json()
    assert set(body) == {"error", "message", "request_id"}
    assert body["error"] == "internal_error"
    assert body["message"] == "Something went wrong. Please try again later."
    assert str(UUID(body["request_id"])) == body["request_id"]
    assert response.headers["Cache-Control"] == "no-store"
    assert body["request_id"] in caplog.text
    assert private not in response.text and private not in caplog.text
    assert client.get("/health/live").status_code == 200


def test_widget_server_errors_are_logged_at_warning(widget, caplog):
    client, service, _ = widget
    headers = auth(token(client))
    service.fail = True
    response = client.post("/widget/chat?site=cookr", headers=headers, json={"question": "Hello"})
    request_id = headers["Idempotency-Key"]
    assert response.status_code == 503
    assert response.json()["request_id"] == request_id
    assert any(record.levelno >= logging.WARNING and request_id in record.getMessage()
               for record in caplog.records)
    assert "PRIVATE" not in response.text and "PRIVATE" not in caplog.text


def test_widget_unexpected_error_logs_type(widget, monkeypatch, caplog):
    client, service, _ = widget
    headers = auth(token(client))
    request_id = headers["Idempotency-Key"]

    def broken_service(*args, **kwargs):
        raise ConnectionError("PRIVATE_WIDGET_EXCEPTION")

    monkeypatch.setattr(service, "run", broken_service)
    response = client.post("/widget/chat?site=cookr", headers=headers, json={"question": "Hello"})
    assert response.status_code == 503
    assert response.json()["request_id"] == request_id
    assert set(response.json()) == {"error", "message", "request_id"}
    assert any(record.levelno >= logging.ERROR and request_id in record.getMessage()
               and "exception_type=ConnectionError" in record.getMessage()
               for record in caplog.records)
    assert "PRIVATE_WIDGET_EXCEPTION" not in response.text
    assert "PRIVATE_WIDGET_EXCEPTION" not in caplog.text
    assert all(not record.exc_info for record in caplog.records if request_id in record.getMessage())


@pytest.mark.parametrize("body", [b'{"question":""}', b'{"question":"   "}',
                                 b'{"question":null}', b'{"question":', b'{}'])
def test_widget_invalid_question_preserves_browser_id(widget, body, caplog):
    client, service, _ = widget
    headers = {**auth(token(client)), "Content-Type": "application/json"}
    request_id = headers["Idempotency-Key"]
    response = client.post("/widget/chat?site=cookr", headers=headers, content=body)
    assert response.status_code == 422
    assert response.json()["error"] == "invalid_question"
    assert set(response.json()) == {"error", "message", "request_id"}
    assert response.json()["request_id"] == request_id
    assert request_id in caplog.text
    assert service.calls == []


def test_widget_ip_rate_limit_preserves_browser_id_before_auth(widget, monkeypatch, caplog):
    client, service, _ = widget
    monkeypatch.setattr("cookr_widget.app.monotonic", lambda: 241.0)
    # Invalid credentials still consume the existing IP budget; no provider calls.
    for _ in range(15):
        assert client.post("/widget/chat?site=cookr", headers=auth("invalid"), json={"question": "Hello"}).status_code == 401
    headers = auth("invalid")
    response = client.post("/widget/chat?site=cookr", headers=headers, json={"question": "Hello"})
    assert response.status_code == 429 and response.headers["retry-after"] == "59"
    assert response.json()["request_id"] == headers["Idempotency-Key"]
    assert headers["Idempotency-Key"] in caplog.text
    assert service.calls == []
    # Preserve the rate-limit decision even when the client sends an invalid ID.
    invalid = "PRIVATE_INVALID_ID"
    rejected = client.post("/widget/chat?site=cookr", headers={**headers, "Idempotency-Key": invalid},
                           json={"question": "Hello"})
    assert rejected.status_code == 429
    assert str(UUID(rejected.json()["request_id"])) == rejected.json()["request_id"]
    assert invalid not in rejected.text and invalid not in caplog.text


@pytest.mark.parametrize("bad_id", [None, "", "PRIVATE_INVALID_ID"])
def test_widget_invalid_id_stays_rejected_without_echo(widget, bad_id, caplog):
    client, service, _ = widget
    headers = auth(token(client))
    if bad_id is None:
        del headers["Idempotency-Key"]
    else:
        headers["Idempotency-Key"] = bad_id
    response = client.post("/widget/chat?site=cookr", headers=headers, json={"question": "Hello"})
    assert response.status_code == 422
    assert response.json()["error"] == "invalid_request_id"
    assert str(UUID(response.json()["request_id"])) == response.json()["request_id"]
    if bad_id:
        assert bad_id not in response.text and bad_id not in caplog.text
    assert service.calls == []


def test_widget_global_rate_limit_preserves_browser_id(widget, monkeypatch):
    client, service, _ = widget
    monkeypatch.setattr("cookr_widget.app.monotonic", lambda: 241.0)
    headers = auth(token(client))
    # Simulate aggregate traffic from other IPs without generating provider calls.
    client.app.state.window.counts[("chat",)] = 60
    response = client.post("/widget/chat?site=cookr", headers=headers, json={"question": "Hello"})
    assert response.status_code == 429 and response.headers["retry-after"] == "59"
    assert response.json()["request_id"] == headers["Idempotency-Key"]
    assert service.calls == []
