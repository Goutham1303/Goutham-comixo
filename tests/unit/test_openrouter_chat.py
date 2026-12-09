import json
from time import monotonic
from uuid import uuid4

import httpx
import pytest

from rag.agent.contracts import Rewrite
from rag.agent.errors import ChatError
from rag.agent.graph import Turn
from rag.agent.openrouter_chat import OPENROUTER_BASE_URL, OpenRouterChat
from rag.agent.settings import chat_provider_settings


@pytest.mark.parametrize("model", ["google/gemini-3.8-flash", "anthropic/claude-haiku-4.5"])
def test_openrouter_request_retries_and_logs_safe_status(model, monkeypatch, capsys):
    monkeypatch.setattr("rag.indexing.providers.sleep", lambda _: None)
    provider, key, configured_model = chat_provider_settings({
        "CHAT_PROVIDER": "openrouter", "OPENROUTER_API_KEY": "fixture-key", "OPENROUTER_CHAT_MODEL": model,
    })
    assert provider == "openrouter"
    requests = []

    def respond(request):
        assert request.url.path == "/api/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer fixture-key"
        body = json.loads(request.content)
        assert body["model"] == model
        assert body["provider"]["require_parameters"] is True
        assert body["response_format"]["json_schema"]["strict"] is True
        requests.append(body)
        if len(requests) == 1:
            return httpx.Response(429, json={"error": {"message": "PRIVATE_PROVIDER_ERROR"}})
        return httpx.Response(200, json={
            "id": "test", "object": "chat.completion", "created": 0, "model": model,
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": '{"query":"fixture rewrite"}'}}],
        })

    with httpx.Client(base_url=OPENROUTER_BASE_URL, headers={"Authorization": f"Bearer {key}"},
                      transport=httpx.MockTransport(respond)) as client:
        adapter = OpenRouterChat(client, configured_model, 12, 1)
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
    output = capsys.readouterr().out
    assert f"[OpenRouter timing] rewrite / {model} / attempt 1" in output and "HTTP 429" in output
    assert f"[OpenRouter timing] rewrite / {model} / attempt 2" in output and " / ok" in output
    assert all(secret not in output for secret in ("fixture-key", "PRIVATE_PROMPT", "PRIVATE_PROVIDER_ERROR"))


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
