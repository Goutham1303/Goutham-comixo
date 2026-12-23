"""Bounded call 2 graph and provider regression tests."""

import json
from time import monotonic
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest

from rag.agent.contracts import AssessedDraft, BoundedAssessedDraft, ResolveScopeDecision, ScopeDecision
from rag.agent.errors import ChatError
from rag.agent.execution import ExecutionBudget
from rag.agent.graph import (
    SAFE_CLARIFICATION, State, Turn, after_bounded_assess_generate, after_bounded_retrieve,
    after_resolve_scope, assess_generate, finish, measured, prepare_input, resolve_scope, retrieve,
)
from rag.agent.openrouter_chat import OPENROUTER_BASE_URL, OpenRouterChat
from rag.retrieval.search import RankedChunk

FACT = "The service includes delivery."
QUESTION = "Is delivery available and what is the fee?"


def scope_output():
    return {
        "action": "retrieve", "resolved_query": "", "in_scope_question": QUESTION,
        "clarification": "", "outside_scope": False, "restricted_health": False,
        "restricted_financials": False, "flagged_parts": [],
    }


def assessed_output(key, **changes):
    return {
        "outcome": "partial_answer",
        "supported_facts": [{"statement": FACT, "evidence_ids": [key]}],
        "missing_details": ["delivery fee"],
        "claims": [{"text": FACT, "sources": [{"evidence_id": key, "quote": FACT}]}],
        "clarification": "",
        **changes,
    }


def retrieval():
    hit = RankedChunk("one", "cookr", "fixture.pdf", "a" * 64, 1, ("Delivery",),
                      FACT, FACT, 1, 0.9, "dbsf")
    return SimpleNamespace(hybrid=lambda question, fusion: [hit])


class Model:
    def __init__(self, output=None):
        self.output = output
        self.calls = []

    def ask(self, stage, instruction, schema, data, turn):
        self.calls.append((stage, instruction, schema, data))
        if stage == "resolve_scope":
            assert schema is ResolveScopeDecision
            return schema.model_validate(scope_output(), strict=True)
        assert stage == "assess_generate" and schema is BoundedAssessedDraft
        assert set(data) == {"question", "evidence"}
        key = data["evidence"][0]["id"]
        values = self.output(key) if self.output is not None else assessed_output(key)
        return schema.model_validate(values, strict=True)


def prefix(output=None):
    model = Model(output)
    turn = Turn(model, retrieval(), uuid4(), uuid4(), monotonic() + 30,
                execution=ExecutionBudget(bounded=True))
    state = {"question": QUESTION, "history": []}
    state.update(prepare_input(state, turn))
    state.update(resolve_scope(state, turn))
    state.update(retrieve(state, turn))
    return state, turn, model


def test_second_call_uses_compact_payload_and_is_not_verified():
    state, turn, model = prefix()
    state.update(assess_generate(state, turn))
    assert [call[0] for call in model.calls] == ["resolve_scope", "assess_generate"]
    assert turn.execution.logical_calls == 2
    assert state["assessment"].missing_details == ["delivery fee"]
    assert after_bounded_assess_generate(state) == "validate"
    assert state["valid"] is False and state["repair"] is False
    assert finish(state, turn)["result"].outcome == "insufficient_evidence"
    assert not finish(state, turn)["result"].citations
    assert turn.assessment_metrics["assessment_source_quotes"] == 1
    assert FACT not in json.dumps(turn.assessment_metrics)


def test_full_answer_requires_validation_too():
    state, turn, _ = prefix(lambda key: assessed_output(key, outcome="answer", missing_details=[]))
    state.update(assess_generate(state, turn))
    assert state["assessment"].outcome == "answer"
    assert after_bounded_assess_generate(state) == "validate"
    assert turn.execution.logical_calls == 2


def test_independent_facts_are_preserved_even_if_draft_omits_one():
    def output(key):
        values = assessed_output(key)
        values["supported_facts"].append({"statement": "Another supported fact.", "evidence_ids": [key]})
        return values
    state, turn, _ = prefix(output)
    state.update(assess_generate(state, turn))
    assert len(state["assessment"].supported_facts) == 2
    assert len(state["draft"].claims) == 1
    assert after_bounded_assess_generate(state) == "validate"


def test_insufficient_evidence_stops_after_call_two():
    state, turn, _ = prefix(lambda key: assessed_output(
        key, outcome="insufficient_evidence", supported_facts=[], claims=[],
    ))
    state.update(assess_generate(state, turn))
    assert after_bounded_assess_generate(state) == "finish"
    assert state.get("draft") is None and turn.execution.logical_calls == 2
    result = finish(state, turn)["result"]
    assert result.outcome == "insufficient_evidence" and not result.citations


@pytest.mark.parametrize("text,expected", [
    ("Which service?", "Which service?"),
    ("Do you have diabetes?", SAFE_CLARIFICATION),
    ("What is your medical history?", SAFE_CLARIFICATION),
])
def test_post_retrieval_clarification_is_safe(text, expected):
    state, turn, _ = prefix(lambda key: assessed_output(
        key, outcome="clarification", supported_facts=[], claims=[],
        missing_details=[], clarification=text,
    ))
    state.update(assess_generate(state, turn))
    assert after_bounded_assess_generate(state) == "finish"
    assert turn.execution.logical_calls == 2
    assert finish(state, turn)["result"].text == expected


@pytest.mark.parametrize("field", ["supported_facts", "claims"])
def test_stale_evidence_id_is_technical_failure(field):
    def output(key):
        values = assessed_output(key)
        if field == "supported_facts":
            values[field][0]["evidence_ids"] = ["E1-other-turn"]
        else:
            values[field][0]["sources"][0]["evidence_id"] = "E1-other-turn"
        return values
    state, turn, model = prefix(output)
    with pytest.raises(ChatError) as caught:
        assess_generate(state, turn)
    assert caught.value.code == "invalid_model_response"
    assert turn.execution.logical_calls == len(model.calls) == 2


def test_contradictory_response_does_not_retry():
    state, turn, model = prefix(lambda key: assessed_output(key, claims=[]))
    with pytest.raises(ChatError) as caught:
        assess_generate(state, turn)
    assert caught.value.code == "invalid_model_response"
    assert turn.execution.logical_calls == len(model.calls) == 2


def test_repeated_assessment_is_blocked_before_model_call():
    state, turn, model = prefix()
    state.update(assess_generate(state, turn))
    with pytest.raises(ChatError):
        assess_generate(state, turn)
    assert turn.execution.logical_calls == len(model.calls) == 2


@pytest.mark.parametrize("tamper", ["empty", "unprepared", "scope"])
def test_invalid_prerequisites_do_not_consume_call_two(tamper):
    state, turn, model = prefix()
    if tamper == "empty":
        state["evidence"] = {}
    elif tamper == "unprepared":
        turn.bounded_retrieval_started = False
    else:
        state["scope"] = ScopeDecision(in_scope_question="", outside_scope=True,
                                       restricted_health=False, restricted_financials=False, flagged_parts=[])
    with pytest.raises(ChatError):
        assess_generate(state, turn)
    assert turn.execution.logical_calls == len(model.calls) == 1


@pytest.mark.parametrize("failure", [None, 503, "truncated"])
def test_actual_adapter_uses_600_token_limit_and_never_retries_second_call(failure):
    requests = []
    def respond(request):
        body = json.loads(request.content)
        requests.append(body)
        if len(requests) == 1:
            content = scope_output()
        else:
            if failure == 503:
                return httpx.Response(503, json={"error": {"message": "PRIVATE_PROVIDER_ERROR"}})
            key = json.loads(body["messages"][1]["content"])["evidence"][0]["id"]
            content = assessed_output(key)
        return httpx.Response(200, json={"choices": [{
            "finish_reason": "length" if len(requests) == 2 and failure == "truncated" else "stop",
            "message": {"content": json.dumps(content)},
        }]})
    with httpx.Client(base_url=OPENROUTER_BASE_URL, transport=httpx.MockTransport(respond)) as client:
        model = OpenRouterChat(client, "fixture", 12, 3)
        turn = Turn(model, retrieval(), uuid4(), uuid4(), monotonic() + 30,
                    execution=ExecutionBudget(bounded=True))
        state = {"question": QUESTION, "history": []}
        state.update(prepare_input(state, turn))
        state.update(resolve_scope(state, turn))
        state.update(retrieve(state, turn))
        if failure is None:
            state.update(assess_generate(state, turn))
            assert after_bounded_assess_generate(state) == "validate"
        else:
            with pytest.raises(ChatError):
                assess_generate(state, turn)
        assert turn.execution.logical_calls == turn.execution.http_attempts == 2
    assert [body["max_tokens"] for body in requests] == [300, 600]
    assert requests[1]["response_format"]["json_schema"]["name"] == "BoundedAssessedDraft"
    assert all(body["provider"] == {
        "require_parameters": True, "data_collection": "deny", "zdr": True,
    } for body in requests)


def test_legacy_combined_path_still_uses_original_contract_and_payload():
    def ask(stage, instruction, schema, data, turn):
        assert schema is AssessedDraft
        assert "retrieval_query" in data
        key = data["evidence"][0]["id"]
        values = assessed_output(key)
        return schema.model_validate({
            "assessment": {"outcome": "partial_answer", "supported_facts": values["supported_facts"],
                           "requested_details": [{"detail": "delivery fee", "status": "missing"}],
                           "clarification": ""},
            "draft": {"claims": values["claims"]},
        })
    turn = Turn(SimpleNamespace(ask=ask), retrieval(), uuid4(), uuid4(), monotonic() + 30)
    state = {"question": QUESTION, "query": QUESTION}
    state.update(retrieve(state, turn))
    result = assess_generate(state, turn)
    assert result["assessment"].outcome == "partial_answer"
    assert result["draft"] is not None and turn.assessment_metrics is None


def test_graph_prefix_stops_after_insufficient_second_call():
    from langgraph.graph import END, START, StateGraph
    model = Model(lambda key: assessed_output(
        key, outcome="insufficient_evidence", supported_facts=[], claims=[],
    ))
    turn = Turn(model, retrieval(), uuid4(), uuid4(), monotonic() + 30,
                execution=ExecutionBudget(bounded=True))

    def unexpected_verify(state: State):
        pytest.fail("Insufficient evidence must not reach verification")

    graph = StateGraph(State, context_schema=Turn)
    for node in (prepare_input, resolve_scope, retrieve, assess_generate, finish):
        graph.add_node(node.__name__, measured(node))
    graph.add_node("validate", unexpected_verify)
    graph.add_edge(START, "prepare_input")
    graph.add_edge("prepare_input", "resolve_scope")
    graph.add_conditional_edges("resolve_scope", after_resolve_scope, ["retrieve", "finish"])
    graph.add_conditional_edges("retrieve", after_bounded_retrieve, ["assess_generate", "finish"])
    graph.add_conditional_edges("assess_generate", after_bounded_assess_generate, ["validate", "finish"])
    graph.add_edge("validate", END)
    graph.add_edge("finish", END)
    state = graph.compile().invoke({"question": QUESTION, "history": []}, context=turn)
    assert state["result"].outcome == "insufficient_evidence"
    assert turn.execution.logical_calls == 2
