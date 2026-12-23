"""Run the actual service and graph with the actual adapter, offline."""

import json
from uuid import uuid4

import httpx
import pytest
from pydantic import ValidationError

from rag.agent.contracts import ChatRequest
from rag.agent.errors import ChatError
from rag.agent.openrouter_chat import OPENROUTER_BASE_URL, OpenRouterChat
from rag.agent.service import ChatService
from rag.agent.settings import chat_settings
from rag.indexing.inputs import read_environment
from rag.storage.chat import MemoryThreads
from test_bounded_verify import QUESTION, draft_output, retrieval, scope_output, verdict_output


@pytest.mark.parametrize("scenario,expected,calls", [
    ("answer", "answer", 3),
    ("refusal", "insufficient_evidence", 1),
    ("clarification", "clarification", 1),
    ("no_evidence", "insufficient_evidence", 1),
    ("bad_quote", "insufficient_evidence", 2),
    ("negative_verdict", "insufficient_evidence", 3),
    ("provider_failure", None, 3),
])
def test_real_service_graph(scenario, expected, calls):
    requests, searches, stages, telemetry = [], [], [], {}

    def respond(request):
        body = json.loads(request.content)
        requests.append(body)
        stage = body["response_format"]["json_schema"]["name"]
        if stage == "ResolveScopeDecision":
            content = scope_output()
            if scenario == "refusal":
                content.update(action="refuse", in_scope_question="", outside_scope=True)
            elif scenario == "clarification":
                content.update(action="clarification", in_scope_question="",
                               clarification="Which delivery service are you asking about?")
        elif stage == "BoundedAssessedDraft":
            key = json.loads(body["messages"][1]["content"])["evidence"][0]["id"]
            content = draft_output(key)
            if scenario == "bad_quote":
                content["claims"][0]["sources"][0]["quote"] = "Not in the document."
        else:
            assert stage == "BoundedVerification"
            if scenario == "provider_failure":
                return httpx.Response(503, json={"error": {"message": "private fixture"}})
            content = verdict_output(policy_compliant=scenario != "negative_verdict")
        return httpx.Response(200, json={
            "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(content)}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 25, "total_tokens": 125},
        })

    search = retrieval()
    hybrid = search.hybrid

    def counted(question, *, fusion):
        searches.append(question)
        return [] if scenario == "no_evidence" else hybrid(question, fusion=fusion)

    search.hybrid = counted
    with httpx.Client(base_url=OPENROUTER_BASE_URL, transport=httpx.MockTransport(respond)) as client:
        service = ChatService(MemoryThreads(), OpenRouterChat(client, "fixture", 12, 3),
                              lambda: search, mode="bounded")
        request, key = ChatRequest(question=QUESTION), uuid4()
        if expected is None:
            with pytest.raises(ChatError):
                service.run("owner", request, key, telemetry=telemetry, on_stage=stages.append)
        else:
            result = service.run("owner", request, key, telemetry=telemetry, on_stage=stages.append,
                                 combined_answer=True, skip_partial_rewrite=True)
            assert result.outcome == expected
            assert bool(result.citations) == (expected == "answer")
            assert service.run("owner", request, key) == result
    assert len(requests) == calls
    assert telemetry["chat_execution_mode"] == "bounded"
    assert telemetry["chat_logical_calls"] == telemetry["chat_http_attempts"] == calls
    assert [body["max_tokens"] for body in requests] == [300, 600, 300][:calls]
    assert all(body["provider"] == {
        "require_parameters": True, "data_collection": "deny", "zdr": True,
    } for body in requests)
    assert len(searches) == (0 if scenario in {"refusal", "clarification"} else 1)
    assert stages[:2] == ["prepare_input", "resolve_scope"]
    assert not set(stages) & {"resolve", "scope", "assess", "generate", "rewrite"}
    assert ("verify" in stages) == (calls == 3)


def test_live_workflow_configuration_is_server_controlled(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("OPENROUTER_API_KEY=fixture\nOPENROUTER_CHAT_MODEL=google/gemini-flash\n",
                   encoding="utf-8")
    for key in ("CHAT_WORKFLOW_MODE", "CHAT_PROVIDER", "OPENROUTER_API_KEY", "OPENROUTER_CHAT_MODEL"):
        monkeypatch.delenv(key, raising=False)
    assert chat_settings(read_environment(env), persistent=False).workflow_mode == "bounded"
    monkeypatch.setenv("CHAT_WORKFLOW_MODE", "legacy")
    assert chat_settings(read_environment(env), persistent=False).workflow_mode == "legacy"
    assert chat_settings(read_environment(env), persistent=False, mode="bounded").workflow_mode == "bounded"
    monkeypatch.setenv("CHAT_WORKFLOW_MODE", "typo")
    with pytest.raises(ChatError):
        chat_settings(read_environment(env), persistent=False)
    with pytest.raises(ValidationError):
        ChatRequest(question=QUESTION, workflow_mode="legacy")
