"""Prove the per-question budget across real, persisted multi-turn graphs.

Only the remote HTTP transport and retrieved source rows are fixtures.
ChatService, MemoryThreads, LangGraph, Turn, ExecutionBudget, the OpenRouter
adapter, structured validation and publishing all run normally.
"""

import json
from dataclasses import dataclass
from uuid import uuid4

import httpx
import pytest

from rag.agent.contracts import BoundedVerification, ChatRequest
from rag.agent.errors import ChatError
from rag.agent.openrouter_chat import OPENROUTER_BASE_URL, OpenRouterChat
from rag.agent.service import ChatService
from rag.storage.chat import MemoryThreads
from test_bounded_verify import FACT, OTHER, QUESTION, draft_output, retrieval, scope_output, verdict_output


FOLLOW_UP = "What about Fridays?"
RESOLVED = "Is delivery available on Fridays?"
CLARIFICATION = "Which delivery service do you mean?"
STAGES = ("resolve_scope", "assess_generate", "verify")
SCHEMAS = ("ResolveScopeDecision", "BoundedAssessedDraft", "BoundedVerification")
LIMITS = (300, 600, 300)
PROVIDER = {"require_parameters": True, "data_collection": "deny", "zdr": True}


class CapturingService(ChatService):
    """Observe the real completed turn without replacing any execution logic."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.turns = []

    def record(self, turn, result, error, telemetry):
        self.turns.append(turn)
        return super().record(turn, result, error, telemetry)


@dataclass(frozen=True)
class Scenario:
    name: str
    calls: int
    outcome: str | None
    error: str | None = None
    failed_stage: str | None = None
    verification: str | None = None


SCENARIOS = (
    Scenario("supported", 3, "answer", verification="passed"),
    Scenario("ambiguous", 1, "clarification"),
    Scenario("refused", 1, "insufficient_evidence"),
    Scenario("no_evidence", 1, "insufficient_evidence"),
    Scenario("bad_quote", 2, "insufficient_evidence", verification="skipped"),
    Scenario("negative_verdict", 3, "insufficient_evidence", verification="rejected"),
    Scenario("scope_timeout", 1, None, "provider_timeout", "resolve_scope"),
    Scenario("assessment_timeout", 2, None, "provider_timeout", "assess_generate"),
    Scenario("verify_timeout", 3, None, "provider_timeout", "verify", "technical_error"),
    Scenario("verify_503", 3, None, "provider_failure", "verify", "technical_error"),
    Scenario("verify_429", 3, None, "provider_throttled", "verify", "technical_error"),
    Scenario("verify_invalid_json", 3, None, "invalid_model_response", "verify", "technical_error"),
    Scenario("verify_invalid_schema", 3, None, "invalid_model_response", "verify", "technical_error"),
    Scenario("verify_wrong_count", 3, None, "invalid_model_response", "verify", "technical_error"),
    Scenario("verify_truncated", 3, None, "invalid_model_response", "verify", "technical_error"),
)


class ScriptedTransport:
    """Record actual HTTP attempts before returning or raising a scripted result."""

    def __init__(self):
        self.requests = []
        self.searches = []
        self.scenario = "supported"
        self.follow_up = False
        self.search = retrieval()
        self.hybrid = self.search.hybrid
        self.search.hybrid = self.retrieve

    def retrieve(self, question, *, fusion):
        self.searches.append((question, fusion))
        return [] if self.follow_up and self.scenario == "no_evidence" else self.hybrid(question, fusion=fusion)

    def respond(self, request):
        body = json.loads(request.content)
        self.requests.append(body)
        schema = body["response_format"]["json_schema"]["name"]
        data = json.loads(body["messages"][1]["content"])
        scenario = self.scenario if self.follow_up else "supported"
        if (schema, scenario) in {
            ("ResolveScopeDecision", "scope_timeout"),
            ("BoundedAssessedDraft", "assessment_timeout"),
            ("BoundedVerification", "verify_timeout"),
        }:
            raise httpx.ReadTimeout("fixture timeout", request=request)

        if schema == "ResolveScopeDecision":
            value = scope_output(RESOLVED if self.follow_up else QUESTION)
            if self.follow_up:
                value["resolved_query"] = RESOLVED
                if scenario == "ambiguous":
                    value.update(action="clarification", resolved_query="", in_scope_question="",
                                 clarification=CLARIFICATION)
                elif scenario == "refused":
                    value.update(action="refuse", resolved_query="", in_scope_question="", outside_scope=True)
        elif schema == "BoundedAssessedDraft":
            fact = OTHER if self.follow_up else FACT
            evidence = next(row for row in data["evidence"] if row["source_text"] == fact)
            value = draft_output(evidence["id"])
            value["facts"][0]["text"] = fact
            value["facts"][0]["sources"][0]["quote"] = (
                "Not in the reference." if scenario == "bad_quote" else fact
            )
        else:
            assert schema == "BoundedVerification"
            if scenario == "verify_503":
                return httpx.Response(503, json={"error": {"message": "private fixture"}})
            if scenario == "verify_429":
                return httpx.Response(429, headers={"Retry-After": "0"},
                                      json={"error": {"message": "private fixture"}})
            value = verdict_output()
            if scenario == "negative_verdict":
                value["supported"] = [False]
            elif scenario == "verify_invalid_schema":
                value["policy_compliant"] = "not a boolean"
            elif scenario == "verify_wrong_count":
                value["supported"] = []

        content = "{" if schema == "BoundedVerification" and scenario == "verify_invalid_json" else json.dumps(value)
        finish = "length" if schema == "BoundedVerification" and scenario == "verify_truncated" else "stop"
        return httpx.Response(200, json={
            "choices": [{"finish_reason": finish, "message": {"content": content}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 25, "total_tokens": 125},
        })


def assert_attempts(script, start, telemetry, count):
    # Count dispatches independently of service telemetry; exact stage sequence,
    # not merely <= 3, detects unexpectedly skipped or duplicate calls.
    bodies = script.requests[start:]
    assert len(bodies) == count
    assert telemetry["chat_execution_mode"] == "bounded"
    assert telemetry["chat_logical_calls"] == telemetry["chat_http_attempts"] == count
    assert telemetry["transport_retries"] == 0
    assert [body["response_format"]["json_schema"]["name"] for body in bodies] == list(SCHEMAS[:count])
    assert [body["max_tokens"] for body in bodies] == list(LIMITS[:count])
    assert all(body["provider"] == PROVIDER for body in bodies)
    assert [entry["stage"] for entry in telemetry["model_calls"]] == list(STAGES[:count])
    assert all(entry["attempts"] == 1 for entry in telemetry["model_calls"])
    return bodies


def payload(body):
    return json.loads(body["messages"][1]["content"])


def assert_replay_and_conflict(service, script, request, key, result):
    before = len(script.requests), len(script.searches), len(service.turns)
    telemetry, stages = {}, []
    replay = service.run("owner", request, key, telemetry=telemetry, on_stage=stages.append)
    assert replay == result
    assert not telemetry and not stages
    assert (len(script.requests), len(script.searches), len(service.turns)) == before

    changed = ChatRequest(question="A different question", thread_id=result.thread_id)
    with pytest.raises(ChatError) as caught:
        service.run("owner", changed, key)
    assert caught.value.code == "idempotency_conflict"
    assert (len(script.requests), len(script.searches), len(service.turns)) == before


@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda scenario: scenario.name)
def test_same_thread_followup_never_exceeds_three_provider_calls(scenario):
    script = ScriptedTransport()
    with httpx.Client(base_url=OPENROUTER_BASE_URL, transport=httpx.MockTransport(script.respond)) as client:
        # Configure retries deliberately > 0 to prove bounded execution overrides them.
        service = CapturingService(MemoryThreads(), OpenRouterChat(client, "fixture", 12, 3),
                                   lambda: script.search, mode="bounded")

        first_request, first_key = ChatRequest(question=QUESTION), uuid4()
        first_stats = {}
        first = service.run("owner", first_request, first_key, telemetry=first_stats)
        first_bodies = assert_attempts(script, 0, first_stats, 3)
        assert payload(first_bodies[0])["history"] == []
        assert first.outcome == "answer" and FACT in first.text and first.citations
        assert_replay_and_conflict(service, script, first_request, first_key, first)

        # Use the server-issued thread ID. No synthetic prior_turns are supplied.
        script.follow_up, script.scenario = True, scenario.name
        second_request = ChatRequest(question=FOLLOW_UP, thread_id=first.thread_id)
        second_key, second_stats, stages = uuid4(), {}, []
        start, search_start = len(script.requests), len(script.searches)
        if scenario.error:
            with pytest.raises(ChatError) as caught:
                service.run("owner", second_request, second_key, telemetry=second_stats, on_stage=stages.append)
            assert caught.value.code == scenario.error
            assert second_stats["failed_stage"] == scenario.failed_stage
            second = None
            assert (first.thread_id, second_key) not in service.threads.receipts
        else:
            second = service.run("owner", second_request, second_key, telemetry=second_stats,
                                 on_stage=stages.append)
            assert second.thread_id == first.thread_id and second.request_id == second_key
            assert second.outcome == scenario.outcome
            assert bool(second.citations) == (scenario.outcome == "answer")
            if scenario.outcome == "answer":
                assert OTHER in second.text and second.citations[0].chunk_id == "two"
            else:
                assert OTHER not in second.text
            assert_replay_and_conflict(service, script, second_request, second_key, second)

        second_bodies = assert_attempts(script, start, second_stats, scenario.calls)
        history = [{"role": "user", "content": QUESTION}, {"role": "assistant", "content": first.text}]
        assert payload(second_bodies[0])["question"] == FOLLOW_UP
        assert payload(second_bodies[0])["history"] == history
        assert second_stats["history_selected_messages"] == 2
        if scenario.calls >= 2:
            assert payload(second_bodies[1])["question"] == RESOLVED
            assert "history" not in payload(second_bodies[1])
        if scenario.calls == 3:
            assert payload(second_bodies[2])["question"] == RESOLVED
            assert "history" not in payload(second_bodies[2])
        assert script.searches[search_start:] == (
            [] if scenario.name in {"ambiguous", "refused", "scope_timeout"} else [(RESOLVED, "dbsf")]
        )
        assert stages[:2] == ["prepare_input", "resolve_scope"]
        assert not set(stages) & {"resolve", "scope", "assess", "generate", "rewrite"}
        if scenario.verification:
            assert second_stats["verification_status"] == scenario.verification

        # Deliberately attempt a fourth logical call on the real service Turn,
        # including a rejected verdict and provider/structured-response failures.
        if scenario.calls == 3:
            turn = service.turns[-1]
            before = len(script.requests), len(turn.calls)
            with pytest.raises(ChatError) as caught:
                turn.ask("verify", "must never be sent", BoundedVerification, {})
            assert caught.value.code == "llm_budget_exhausted"
            assert turn.execution.logical_calls == turn.execution.http_attempts == 3
            assert (len(script.requests), len(turn.calls)) == before

        # New user turn resets budget, not the conversation. Technical failures
        # must not write failed draft content or a receipt to the history.
        script.follow_up, script.scenario = False, "supported"
        start = len(script.requests)
        third_stats = {}
        third = service.run("owner", ChatRequest(question=QUESTION, thread_id=first.thread_id),
                            uuid4(), telemetry=third_stats)
        third_bodies = assert_attempts(script, start, third_stats, 3)
        if second is not None:
            history += [{"role": "user", "content": FOLLOW_UP},
                        {"role": "assistant", "content": second.text}]
        assert payload(third_bodies[0])["history"] == history
        assert third.outcome == "answer" and third.thread_id == first.thread_id
        assert len(script.requests) == 6 + scenario.calls
