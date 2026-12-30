import asyncio
import json
from time import monotonic
from uuid import uuid4

import httpx
import pytest

from rag.agent.contracts import Rewrite
from rag.agent.errors import ChatError
from rag.agent.graph import Turn
from rag.agent.openrouter_chat import OPENROUTER_BASE_URL, OpenRouterChat
from rag.agent.settings import chat_settings


@pytest.mark.parametrize("model", ["google/gemini-3.8-flash", "anthropic/claude-haiku-4.5"])
@pytest.mark.parametrize("first_failure", ["HTTP 429", "request timed out"])
def test_openrouter_request_retries_and_logs_safe_status(model, first_failure, monkeypatch, capsys):
    monkeypatch.setattr("rag.indexing.providers.sleep", lambda _: None)
    config = chat_settings({
        "CHAT_PROVIDER": "openrouter", "OPENROUTER_API_KEY": "fixture-key", "OPENROUTER_CHAT_MODEL": model,
    }, persistent=False)
    assert "fixture-key" not in repr(config)
    requests = []

    def respond(request):
        assert request.url.path == "/api/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer fixture-key"
        body = json.loads(request.content)
        assert body["model"] == model
        assert body["provider"] == {
            "require_parameters": True, "data_collection": "deny", "zdr": True,
        }
        assert body["response_format"]["json_schema"]["strict"] is True
        requests.append(body)
        if len(requests) == 1:
            if first_failure == "request timed out":
                raise httpx.ReadTimeout("PRIVATE_PROVIDER_ERROR", request=request)
            return httpx.Response(429, json={"error": {"message": "PRIVATE_PROVIDER_ERROR"}})
        return httpx.Response(200, json={
            "id": "test", "object": "chat.completion", "created": 0, "model": model,
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": '{"query":"fixture rewrite"}'}}],
        })

    with httpx.Client(base_url=OPENROUTER_BASE_URL, headers={"Authorization": f"Bearer {config.api_key}"},
                      transport=httpx.MockTransport(respond)) as client:
        adapter = OpenRouterChat(client, config.model, 12, 1)
        turn = Turn(adapter, None, uuid4(), uuid4(), monotonic() + 30, debug_calls={})
        result = turn.ask("rewrite", "Rewrite the query", Rewrite, {"question": "PRIVATE_PROMPT"})
    assert result.query == "fixture rewrite"
    debug = turn.debug_calls[0]
    assert debug["input"]["data"] == {"question": "PRIVATE_PROMPT"}
    assert debug["output"] == {"query": "fixture rewrite"}
    assert debug["responses"] == [{
        "attempt": 2, "model": model, "finish_reason": "stop", "text": '{"query":"fixture rewrite"}',
    }]
    assert len(requests) == turn.calls[0]["attempts"] == 2
    assert turn.execution.logical_calls == 1 and turn.execution.http_attempts == 2
    assert requests[0]["max_tokens"] == 2500
    assert requests[0] == requests[1]
    output = capsys.readouterr().out
    assert f"[OpenRouter timing] rewrite / {model} / attempt 1" in output and first_failure in output
    assert f"[OpenRouter timing] rewrite / {model} / attempt 2" in output and " / ok" in output
    assert all(secret not in output for secret in ("fixture-key", "PRIVATE_PROMPT", "PRIVATE_PROVIDER_ERROR"))


@pytest.mark.parametrize("status,attempts,code,public_status,retryable", [
    (400, 1, "provider_invalid_request", 502, False),
    (402, 1, "provider_failure", 502, False),
    (403, 1, "provider_failure", 502, False),
    (404, 1, "provider_failure", 502, False),
    (429, 2, "provider_throttled", 429, True),
    (503, 2, "provider_failure", 503, True),
])
def test_openrouter_fails_closed_without_relaxing_privacy(
    status, attempts, code, public_status, retryable, monkeypatch, capsys,
):
    monkeypatch.setattr("rag.indexing.providers.sleep", lambda _: None)
    requests = []
    model = "google/gemini-3.5-flash-lite"

    def respond(request):
        body = json.loads(request.content)
        requests.append(body)
        assert body["model"] == model
        assert body["provider"] == {
            "require_parameters": True, "data_collection": "deny", "zdr": True,
        }
        return httpx.Response(status, json={
            "error": {"message": "No eligible endpoint: PRIVATE_PROVIDER_ERROR"},
        })

    with httpx.Client(
        base_url=OPENROUTER_BASE_URL,
        headers={"Authorization": "Bearer fixture-key"},
        transport=httpx.MockTransport(respond),
    ) as client:
        adapter = OpenRouterChat(client, model, 12, 1)
        turn = Turn(adapter, None, uuid4(), uuid4(), monotonic() + 30)
        with pytest.raises(ChatError) as error:
            turn.ask("rewrite", "Rewrite the query", Rewrite, {"question": "PRIVATE_PROMPT"})

    assert (error.value.code, error.value.status, error.value.retryable) == (
        code, public_status, retryable,
    )
    assert len(requests) == turn.calls[0]["attempts"] == attempts
    assert all(body == requests[0] for body in requests)
    assert error.value.__suppress_context__
    safe_output = str(error.value) + json.dumps(turn.calls) + capsys.readouterr().out
    assert all(secret not in safe_output for secret in (
        "fixture-key", "PRIVATE_PROMPT", "PRIVATE_PROVIDER_ERROR",
    ))


@pytest.mark.parametrize("body", [
    {"error": {"message": "PRIVATE_PROVIDER_ERROR"}},
    {"choices": [{"finish_reason": "stop", "message": {"content": {"query": "not text"}}}]},
])
def test_openrouter_rejects_incomplete_payloads_without_exposing_provider_messages(body, capsys):
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=body))
    with httpx.Client(base_url=OPENROUTER_BASE_URL, transport=transport) as client:
        adapter = OpenRouterChat(client, "google/gemini-3.8-flash", 12, 0)
        turn = Turn(adapter, None, uuid4(), uuid4(), monotonic() + 30)
        with pytest.raises(ChatError) as error:
            turn.ask("rewrite", "Rewrite the query", Rewrite, {"question": "Fixture"})
    assert error.value.code == "invalid_model_response"
    assert "PRIVATE_PROVIDER_ERROR" not in str(error.value) + capsys.readouterr().out


@pytest.mark.parametrize("override", [
    {"CHAT_PROVIDER": "gemini"},
    {"OPENROUTER_API_KEY": ""},
    {"OPENROUTER_CHAT_MODEL": ""},
])
def test_chat_requires_openrouter_credentials_and_model(override):
    values = {"OPENROUTER_API_KEY": "fixture-key", "OPENROUTER_CHAT_MODEL": "google/gemini-3.5-flash-lite"}
    with pytest.raises(ChatError) as error:
        chat_settings({**values, **override}, persistent=False)
    assert error.value.code == "chat_configuration" and "fixture-key" not in str(error.value)


def test_local_studio_uses_openrouter_without_embedding_credentials(monkeypatch):
    from cookr_studio.app import default_model
    from rag.agent import settings

    monkeypatch.setattr(settings, "settings_values", lambda: {
        "OPENROUTER_API_KEY": "fixture-key",
        "OPENROUTER_CHAT_MODEL": "google/gemini-3.5-flash-lite",
    })

    client_factory = httpx.Client
    mock_transport = httpx.MockTransport(lambda _: httpx.Response(500))
    monkeypatch.setattr("rag.agent.openrouter_chat.httpx.Client",
                        lambda **kwargs: client_factory(**kwargs, transport=mock_transport))

    async def exercise():
        async with default_model() as (adapter, config):
            assert isinstance(adapter, OpenRouterChat) and adapter.model == config.model
            assert adapter.client.headers["authorization"] == "Bearer fixture-key"
            assert not adapter.client.is_closed
        assert adapter.client.is_closed

    asyncio.run(exercise())


@pytest.mark.parametrize("failure", [None, 429, 503, "timeout", "truncated"])
def test_bounded_adapter_enforces_http_budget_and_privacy(failure):
    from rag.agent.execution import BOUNDED_STAGES, ExecutionBudget

    requests = []

    def respond(request):
        requests.append(json.loads(request.content))
        if failure == "timeout":
            raise httpx.ReadTimeout("PRIVATE_PROVIDER_ERROR", request=request)
        if isinstance(failure, int):
            return httpx.Response(failure, json={"error": {"message": "PRIVATE_PROVIDER_ERROR"}})
        return httpx.Response(200, json={
            "choices": [{"finish_reason": "length" if failure == "truncated" else "stop",
                         "message": {"content": '{"query":"fixture"}'}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110},
        })

    with httpx.Client(base_url=OPENROUTER_BASE_URL, transport=httpx.MockTransport(respond)) as client:
        adapter = OpenRouterChat(client, "google/gemini-3.5-flash-lite", 12, 3)
        turn = Turn(adapter, None, uuid4(), uuid4(), monotonic() + 30,
                    execution=ExecutionBudget(bounded=True))
        # A small fixture schema isolates transport behavior from the future graph schemas.
        if failure is None:
            for stage in BOUNDED_STAGES:
                assert turn.ask(stage, "Fixture", Rewrite, {}).query == "fixture"
            expected_limits = [300, 600, 300]
            with pytest.raises(ChatError) as error:
                turn.ask("verify", "Fixture", Rewrite, {})
            assert error.value.code == "llm_budget_exhausted"
            assert all(call["usage"]["total"] == 110 for call in turn.calls)
        else:
            with pytest.raises(ChatError):
                turn.ask("resolve_scope", "Fixture", Rewrite, {})
            expected_limits = [300]
            with pytest.raises(ChatError) as error:
                turn.ask("resolve_scope", "Fixture", Rewrite, {})
            assert error.value.code == "llm_budget_exhausted"

        assert len(requests) == turn.execution.http_attempts == turn.execution.logical_calls
        assert [body["max_tokens"] for body in requests] == expected_limits
        assert all(body["provider"] == {
            "require_parameters": True, "data_collection": "deny", "zdr": True,
        } for body in requests)
        assert all(call["attempts"] == 1 for call in turn.calls)
        assert all(call["diagnostic"]["attempts"][0]["elapsed_ms"] >= 0 for call in turn.calls)
        assert "PRIVATE_PROVIDER_ERROR" not in json.dumps(turn.calls)
