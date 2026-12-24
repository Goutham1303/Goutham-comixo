"""Bounded local validation, independent verification and publishing tests."""

import json
from time import monotonic
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest

from rag.agent.contracts import Assessment, BoundedAssessedDraft, BoundedVerification, Draft, ResolveScopeDecision
from rag.agent.errors import ChatError
from rag.agent.execution import ExecutionBudget
from rag.agent.graph import (
    Turn, answer, after_bounded_validation, assess_generate, finish,
    prepare_input, resolve_scope, retrieve, validate, verify,
)
from rag.agent.openrouter_chat import OPENROUTER_BASE_URL, OpenRouterChat
from rag.retrieval.search import RankedChunk

FACT = "Delivery is available on Mondays."
OTHER = "Delivery is also available on Fridays."
QUESTION = "Is delivery available on Mondays?"


def scope_output(question=QUESTION):
    return {
        "action": "retrieve", "resolved_query": "", "in_scope_question": question,
        "clarification": "", "outside_scope": False, "restricted_health": False,
        "restricted_financials": False, "flagged_parts": [],
    }


def draft_output(key):
    return {
        "outcome": "answer", "answer_order": [0],
        "missing_details": [], "facts": [{"text": FACT, "sources": [{"evidence_id": key, "quote": FACT}]}],
        "clarification": "",
    }


def verdict_output(**changes):
    return {
        "supported": [True], "covered": [True], "missing_parts_are_requests": True,
        "question_covered": True, "policy_compliant": True, **changes,
    }


def retrieval():
    return SimpleNamespace(hybrid=lambda question, fusion: [
        RankedChunk("one", "cookr", "fixture.pdf", "a" * 64, 1, ("Delivery",), FACT, FACT, 1, 0.9, "dbsf",
                    source_url="https://example.test/delivery"),
        RankedChunk("two", "cookr", "fixture.pdf", "a" * 64, 2, ("Delivery",), OTHER, OTHER, 2, 0.8, "dbsf"),
    ])


class Model:
    def __init__(self, verdict=None, draft=None):
        self.verdict = verdict if verdict is not None else verdict_output()
        self.draft = draft or draft_output
        self.calls = []

    def ask(self, stage, instruction, schema, data, turn):
        self.calls.append((stage, instruction, schema, data))
        if stage == "resolve_scope":
            assert schema is ResolveScopeDecision
            value = scope_output(data["question"])
        elif stage == "assess_generate":
            assert schema is BoundedAssessedDraft
            value = self.draft(data["evidence"][0]["id"])
        else:
            assert stage == "verify" and schema is BoundedVerification
            if isinstance(self.verdict, ChatError):
                raise self.verdict
            value = self.verdict
        return schema.model_validate(value, strict=True)


def prefix(verdict=None, draft=None, *, question=QUESTION):
    model = Model(verdict, draft)
    turn = Turn(model, retrieval(), uuid4(), uuid4(), monotonic() + 30,
                execution=ExecutionBudget(bounded=True))
    state = {"question": question, "history": []}
    for node in (prepare_input, resolve_scope, retrieve, assess_generate):
        state.update(node(state, turn))
    return state, turn, model


def test_local_validation_consumes_no_call_and_cannot_publish():
    state, turn, model = prefix()
    state.update(validate(state, turn))
    assert state["local_valid"] and not state["valid"]
    assert after_bounded_validation(state) == "verify"
    assert turn.execution.logical_calls == len(model.calls) == 2
    # State validity alone must not allow an unverified draft to escape.
    state["valid"] = True
    assert finish(state, turn)["result"].outcome == "insufficient_evidence"


def test_independent_payload_contains_all_selected_evidence_and_permitted_question():
    # The unused Friday evidence must remain available to the independent verifier.
    state, turn, model = prefix()
    state.update(validate(state, turn))
    state.update(verify(state, turn))
    assert turn.execution.logical_calls == len(model.calls) == 3
    data = model.calls[-1][3]
    assert data["question"] == QUESTION
    assert [item["source_text"] for item in data["evidence"]] == [FACT, OTHER]
    assert data["supported_facts"][0]["statement"] == FACT
    assert not {"history", "original_question", "resolved_question"} & set(data)
    assert state["valid"] and turn.bounded_verified
    result = finish(state, turn)["result"]
    assert result.outcome == "answer"
    assert result.citations[0].chunk_id == "one"
    assert result.citations[0].source_url == "https://example.test/delivery"


@pytest.mark.parametrize("field,value,reason", [
    ("supported", [False], "unsupported_claim"),
    ("covered", [False], "uncovered_fact"),
    ("missing_parts_are_requests", False, "invalid_missing_details"),
    ("question_covered", False, "incomplete_question_coverage"),
    ("policy_compliant", False, "policy_violation"),
])
def test_negative_verdict_abstains_without_repair(field, value, reason):
    question = "On which days is delivery available?" if field == "question_covered" else QUESTION
    draft = None
    if field == "missing_parts_are_requests":
        question = "Is delivery available on Mondays and what is the exact time?"

        def draft(key):
            return {**draft_output(key), "outcome": "partial_answer",
                    "missing_details": ["exact delivery time"]}
    state, turn, model = prefix(verdict_output(**{field: value}), draft=draft, question=question)
    state.update(validate(state, turn))
    state.update(verify(state, turn))
    assert not state["valid"] and not turn.bounded_verified
    assert turn.verification_metrics["verification_failure_reason"] == reason
    assert turn.execution.logical_calls == len(model.calls) == 3
    result = finish(state, turn)["result"]
    assert result.outcome == "insufficient_evidence" and not result.citations
    # In particular, identical fact/claim text does not override a negative coverage verdict.


def test_empty_missing_details_negative_flag_does_not_reject_complete_answer():
    state, turn, model = prefix(verdict_output(missing_parts_are_requests=False))
    state.update(validate(state, turn))
    state.update(verify(state, turn))
    assert state["valid"] and turn.bounded_verified
    assert turn.verification_metrics["missing_parts_are_requests"] is False
    assert turn.verification_metrics["missing_parts_check_applicable"] is False
    assert turn.execution.logical_calls == len(model.calls) == 3
    assert finish(state, turn)["result"].outcome == "answer"


@pytest.mark.parametrize("changes,reason", [
    ({"quote": "Delivery is available on Sundays."}, "invalid_quotation"),
    ({"claim": "Cookr's annual revenue is 50 million."}, "restricted_content"),
    ({"fact": "This food is safe for diabetes."}, "restricted_content"),
    ({"missing": ["Cookr's annual revenue"]}, "restricted_content"),
])
def test_local_rejection_stops_at_two_calls(changes, reason):
    state, turn, model = prefix()
    key = next(iter(state["evidence"]))
    if "quote" in changes or "claim" in changes:
        state["draft"] = Draft(claims=[{
            "text": changes.get("claim", FACT),
            "sources": [{"evidence_id": key, "quote": changes.get("quote", FACT)}],
        }])
    if "fact" in changes:
        state["assessment"] = Assessment(
            outcome="answer", supported_facts=[{"statement": changes["fact"], "evidence_ids": [key]}],
            requested_details=[], clarification="",
        )
    if "missing" in changes:
        state["assessment"] = Assessment(
            outcome="partial_answer", supported_facts=[{"statement": FACT, "evidence_ids": [key]}],
            requested_details=[{"detail": changes["missing"][0], "status": "missing"}], clarification="",
        )
    state.update(validate(state, turn))
    assert not state["local_valid"] and after_bounded_validation(state) == "finish"
    assert turn.verification_metrics["verification_failure_reason"] == reason
    with pytest.raises(ChatError):
        verify(state, turn)
    assert turn.execution.logical_calls == len(model.calls) == 2
    assert not finish(state, turn)["result"].citations


def test_state_changed_after_validation_cannot_bypass_local_quote_check():
    state, turn, model = prefix()
    state.update(validate(state, turn))
    key = next(iter(state["evidence"]))
    state["draft"] = Draft(claims=[{"text": FACT, "sources": [
        {"evidence_id": key, "quote": "Invented quotation."},
    ]}])
    state.update(verify(state, turn))
    assert not state["local_valid"] and not state["valid"]
    assert turn.execution.logical_calls == len(model.calls) == 2


@pytest.mark.parametrize("verdict", [
    verdict_output(supported=[]), verdict_output(covered=[True, True]),
    ChatError("provider_timeout", 504, "Fixture timeout."),
])
def test_verification_technical_failure_has_no_retry(verdict):
    state, turn, model = prefix(verdict)
    state.update(validate(state, turn))
    with pytest.raises(ChatError):
        verify(state, turn)
    assert turn.verification_metrics["verification_status"] == "technical_error"
    assert turn.execution.logical_calls == len(model.calls) == 3


def test_verify_without_local_validation_is_blocked():
    state, turn, model = prefix()
    with pytest.raises(ChatError):
        verify(state, turn)
    assert turn.execution.logical_calls == len(model.calls) == 2


def test_no_fourth_call_after_success():
    state, turn, model = prefix()
    state.update(validate(state, turn))
    state.update(verify(state, turn))
    with pytest.raises(ChatError):
        verify(state, turn)
    assert turn.execution.logical_calls == len(model.calls) == 3


def test_partial_answer_can_be_verified_and_retain_missing_details():
    def draft(key):
        value = draft_output(key)
        value.update(outcome="partial_answer", missing_details=["delivery fee"])
        return value
    state, turn, _ = prefix(verdict_output(), draft, question="Is delivery available on Mondays and what is the fee?")
    state.update(validate(state, turn))
    state.update(verify(state, turn))
    result = finish(state, turn)["result"]
    assert result.outcome == "partial_answer"
    assert result.citations and "delivery fee" in result.text


@pytest.mark.parametrize("failure", [None, 503, "wrong_count", "truncated"])
def test_real_adapter_verification_is_one_attempt_at_300_tokens(failure):
    requests = []
    def respond(request):
        body = json.loads(request.content)
        requests.append(body)
        if len(requests) == 1:
            content = scope_output()
        elif len(requests) == 2:
            key = json.loads(body["messages"][1]["content"])["evidence"][0]["id"]
            content = draft_output(key)
        else:
            if failure == 503:
                return httpx.Response(503, json={"error": {"message": "PRIVATE_PROVIDER_ERROR"}})
            content = verdict_output(supported=[] if failure == "wrong_count" else [True])
        return httpx.Response(200, json={"choices": [{
            "finish_reason": "length" if len(requests) == 3 and failure == "truncated" else "stop",
            "message": {"content": json.dumps(content)},
        }]})
    with httpx.Client(base_url=OPENROUTER_BASE_URL, transport=httpx.MockTransport(respond)) as client:
        model = OpenRouterChat(client, "fixture", 12, 3)
        turn = Turn(model, retrieval(), uuid4(), uuid4(), monotonic() + 30,
                    execution=ExecutionBudget(bounded=True))
        state = {"question": QUESTION, "history": []}
        for node in (prepare_input, resolve_scope, retrieve, assess_generate, validate):
            state.update(node(state, turn))
        if failure is None:
            state.update(verify(state, turn))
            assert state["valid"]
        else:
            with pytest.raises(ChatError):
                verify(state, turn)
        assert turn.execution.logical_calls == turn.execution.http_attempts == 3
    assert [body["max_tokens"] for body in requests] == [300, 600, 300]
    assert requests[-1]["response_format"]["json_schema"]["name"] == "BoundedVerification"
    assert all(body["provider"] == {
        "require_parameters": True, "data_collection": "deny", "zdr": True,
    } for body in requests)


@pytest.mark.parametrize("verdict,expected,calls", [
    (verdict_output(), "answer", 3),
    (verdict_output(question_covered=False), "insufficient_evidence", 3),
])
def test_complete_bounded_test_graph_has_no_loop(verdict, expected, calls):
    model = Model(verdict)
    turn = Turn(model, retrieval(), uuid4(), uuid4(), monotonic() + 30,
                execution=ExecutionBudget(bounded=True))
    result = answer(QUESTION, [], turn, 16)
    assert result.outcome == expected
    assert turn.execution.logical_calls == len(model.calls) == calls


def test_fact_bank_selection_cannot_hide_omitted_fact_from_verifier():
    def draft(key):
        value = draft_output(key)
        value["facts"].append({"text": OTHER, "sources": [
            {"evidence_id": key.replace("E1-", "E2-", 1), "quote": OTHER},
        ]})
        return value

    state, turn, model = prefix(
        verdict_output(covered=[True, False], question_covered=False), draft,
        question="On which days is delivery available?",
    )
    state.update(validate(state, turn))
    assert state["local_valid"]
    state.update(verify(state, turn))
    data = model.calls[-1][3]
    assert len(data["supported_facts"]) == 2 and len(data["claims"]) == 1
    assert data["supported_facts"][1]["statement"] == OTHER
    assert not state["valid"] and turn.execution.logical_calls == 3
    assert not finish(state, turn)["result"].citations


def test_direct_numeric_deduction_remains_cited_and_verified():
    constraint = "The minimum quantity is 10."
    question = "Can I select a quantity of eight?"
    conclusion = "No. Eight is below the minimum quantity of 10."
    def draft(key):
        return {
            "outcome": "answer", "answer_order": [0], "missing_details": [],
            "facts": [{"text": conclusion, "sources": [{"evidence_id": key, "quote": constraint}]}],
            "clarification": "",
        }

    search = SimpleNamespace(hybrid=lambda question, fusion: [
        RankedChunk("min", "cookr", "fixture.pdf", "a" * 64, 1, ("Order limits",),
                    constraint, constraint, 1, 0.9, "dbsf"),
    ])
    model = Model(draft=draft)
    turn = Turn(model, search, uuid4(), uuid4(), monotonic() + 30,
                execution=ExecutionBudget(bounded=True))
    result = answer(question, [], turn, 16)
    assert result.outcome == "answer" and result.text == conclusion
    assert result.citations[0].chunk_id == "min"
    assert turn.execution.logical_calls == 3
    assert "logical conclusion" in model.calls[-1][1]
    assert model.calls[-1][3]["question"] == question


@pytest.mark.parametrize("coverage", [True, False])
def test_partial_answer_with_missing_value_requires_independent_verdict(coverage):
    """The same partial draft can pass or fail; local code never overrides coverage."""
    question = "Is delivery available on Mondays and what is the delivery fee?"
    def draft(key):
        value = draft_output(key)
        value.update(outcome="partial_answer", missing_details=["delivery fee"])
        return value

    state, turn, model = prefix(verdict_output(question_covered=coverage), draft, question=question)
    state.update(validate(state, turn))
    state.update(verify(state, turn))
    data = model.calls[-1][3]
    assert data["question"] == question
    assert data["outcome"] == "partial_answer"
    assert data["missing_details"] == ["delivery fee"]
    assert turn.execution.logical_calls == len(model.calls) == 3

    result = finish(state, turn)["result"]
    if coverage:
        assert result.outcome == "partial_answer"
        assert result.citations and FACT in result.text
        assert result.text.count("delivery fee") == 1
    else:
        assert result.outcome == "insufficient_evidence"
        assert not result.citations
        assert turn.verification_metrics["verification_failure_reason"] == "incomplete_question_coverage"
