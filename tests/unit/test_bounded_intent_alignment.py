"""Intent-alignment contract tests using a different domain from the challenge.

The transport scripts decisions, not real LLM quality. The actual bounded
service, graph, prompts, citation validation and request budget still run.
"""
import json
from dataclasses import dataclass
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest

from rag.agent.contracts import ChatRequest, Message
from rag.agent.openrouter_chat import OPENROUTER_BASE_URL, OpenRouterChat
from rag.agent.service import ChatService
from rag.retrieval.search import RankedChunk
from rag.storage.chat import MemoryThreads
from test_bounded_verify import scope_output, verdict_output


SOURCE = (
    "Library members may renew borrowed books online. "
    "Equipment loans must be renewed at the desk. "
    "Membership requests are reviewed by staff."
)
BOOK = "Library members may renew borrowed books online."
EQUIPMENT = "Equipment loans must be renewed at the desk."
REVIEW = "Membership requests are reviewed by staff."
CLARIFY = "Are you asking about a book or an equipment loan?"
ROLE_CLARIFY = "Are you asking about membership or a volunteer position?"


@dataclass(frozen=True)
class Scenario:
    name: str
    question: str
    outcome: str
    calls: int
    claim: str = ""
    missing: tuple[str, ...] = ()
    clarification: str = ""
    late_clarification: bool = False
    reject: bool = False
    history: tuple[tuple[str, str], ...] = ()
    resolved: str = ""


SCENARIOS = (
    Scenario("unresolved_object", "Can I renew that online?", "clarification", 1,
             clarification=CLARIFY),
    Scenario("unspecified_role", "How do I become part of the library?", "clarification", 1,
             clarification=ROLE_CLARIFY),
    Scenario("late_ambiguity_detection", "Can I extend my loan?", "clarification", 2,
             clarification=CLARIFY, late_clarification=True),
    Scenario("individual_status_only", "Did the library grant my membership request yesterday?",
             "insufficient_evidence", 2),
    Scenario("background_only_rejected_by_verify", "Did the library grant my membership request yesterday?",
             "insufficient_evidence", 3, claim=REVIEW, missing=("individual membership status",), reject=True),
    Scenario("wrong_referent_rejected_by_verify", "Can I renew that online?",
             "insufficient_evidence", 3, claim=BOOK, reject=True),
    Scenario("separate_supported_process_and_unknown_status",
             "Who reviews membership requests, and has mine been accepted?",
             "partial_answer", 3, claim=REVIEW, missing=("individual membership status",)),
    Scenario("explicit_referent", "Can I renew a borrowed book online?",
             "answer", 3, claim=BOOK),
    Scenario("self_contained_pronoun", "If I borrow equipment, where do I renew it?",
             "answer", 3, claim=EQUIPMENT),
    Scenario("history_resolves_referent", "Can I renew it online?", "answer", 3,
             claim=BOOK, history=(("user", "I borrowed a library book."),),
             resolved="Can I renew a borrowed library book online?"),
    Scenario("general_process", "Who reviews membership requests?",
             "answer", 3, claim=REVIEW),
)


@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda scenario: scenario.name)
def test_bounded_intent_and_direct_evidence_contract(scenario):
    requests, searches, telemetry = [], [], {}

    def respond(request):
        body = json.loads(request.content)
        requests.append(body)
        stage = body["response_format"]["json_schema"]["name"]
        instruction = body["messages"][0]["content"]
        data = json.loads(body["messages"][1]["content"])
        if stage == "ResolveScopeDecision":
            assert "Resolve the object of the action and the user's role before permitting retrieval" in instruction
            assert "Do not treat every pronoun as ambiguous" in instruction
            assert "do not assume a default role" in instruction
            assert data["question"] == scenario.question
            assert data["history"] == [{"role": role, "content": text} for role, text in scenario.history]
            decision = scope_output(scenario.resolved or scenario.question)
            if scenario.resolved:
                decision["resolved_query"] = scenario.resolved
            if scenario.clarification and not scenario.late_clarification:
                decision.update(action="clarification", in_scope_question="", clarification=scenario.clarification)
        elif stage == "BoundedAssessedDraft":
            assert "retrieval rank, a prominent heading" in instruction
            assert "Do not convert a status question into a process question" in instruction
            assert data["question"] == (scenario.resolved or scenario.question)
            assert data["evidence"][0]["source_text"] == SOURCE
            if scenario.claim:
                decision = {
                    "outcome": "partial_answer" if scenario.missing else "answer",
                    "facts": [{"text": scenario.claim, "sources": [{
                        "evidence_id": data["evidence"][0]["id"], "quote": scenario.claim,
                    }]}],
                    "answer_order": [0], "missing_details": list(scenario.missing), "clarification": "",
                }
            else:
                decision = {
                    "outcome": "clarification" if scenario.late_clarification else "insufficient_evidence",
                    "facts": [], "answer_order": [], "missing_details": [],
                    "clarification": scenario.clarification,
                }
        else:
            assert stage == "BoundedVerification"
            assert "Retrieval rank is not intent evidence" in instruction
            assert "fact is answered. If the procedure was separately requested and supported" in instruction
            assert data["question"] == (scenario.resolved or scenario.question)
            assert data["claims"][0]["text"] == scenario.claim
            # A semantically off-target claim can be entailed by its citation.
            # The question_covered flag alone must prevent publication.
            decision = verdict_output(question_covered=not scenario.reject)
        return httpx.Response(200, json={
            "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(decision)}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 25, "total_tokens": 125},
        })

    def search(question, *, fusion):
        searches.append((question, fusion))
        return [RankedChunk("library", "fixture", "fixture.pdf", "a" * 64, 1,
                            ("Library policies",), SOURCE, SOURCE, 1, 0.9, "dbsf")]

    history = [Message(role=role, content=text) for role, text in scenario.history]
    with httpx.Client(base_url=OPENROUTER_BASE_URL, transport=httpx.MockTransport(respond)) as client:
        service = ChatService(MemoryThreads(), OpenRouterChat(client, "fixture", 12, 3),
                              lambda: SimpleNamespace(hybrid=search), mode="bounded")
        result = service.run("owner", ChatRequest(question=scenario.question), uuid4(),
                             prior_turns=history, telemetry=telemetry, company_name="LibraryCo")

    assert result.outcome == scenario.outcome
    assert telemetry["chat_logical_calls"] == telemetry["chat_http_attempts"] == len(requests) == scenario.calls
    assert telemetry["transport_retries"] == 0
    assert [body["max_tokens"] for body in requests] == [300, 600, 300][:scenario.calls]
    assert [body["response_format"]["json_schema"]["name"] for body in requests] == [
        "ResolveScopeDecision", "BoundedAssessedDraft", "BoundedVerification",
    ][:scenario.calls]
    assert all(body["provider"] == {
        "require_parameters": True, "data_collection": "deny", "zdr": True,
    } for body in requests)
    assert searches == ([] if scenario.calls == 1 else [(scenario.resolved or scenario.question, "dbsf")])
    if scenario.outcome == "clarification":
        assert scenario.clarification in result.text and not result.citations
    elif scenario.outcome == "insufficient_evidence":
        assert not result.citations
        if scenario.claim:
            assert scenario.claim not in result.text
            assert telemetry["verification_status"] == "rejected"
            assert telemetry["verification_failure_reason"] == "incomplete_question_coverage"
            assert telemetry["unsupported_claim_count"] == 0
    else:
        assert scenario.claim in result.text and result.citations[0].chunk_id == "library"
        assert telemetry["verification_status"] == "passed"
