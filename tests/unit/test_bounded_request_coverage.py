"""Coverage contract regressions with real graph, service and provider adapter.

The model outputs are scripted, not independent evidence of LLM quality.
These tests check the prompt wiring and unchanged application behaviour for
complete answers, genuine partial answers, and rejected drafts.
"""

import json
from dataclasses import dataclass
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest

from rag.agent.contracts import ChatRequest
from rag.agent.openrouter_chat import OPENROUTER_BASE_URL, OpenRouterChat
from rag.agent.service import ChatService
from rag.retrieval.search import RankedChunk
from rag.storage.chat import MemoryThreads
from test_bounded_verify import scope_output, verdict_output


# Deliberately use a different domain than the tuned development question.
SOURCE = "Members may choose morning or afternoon workshop sessions and change the booking day."
GENERAL_QUESTION = "Can I choose a workshop session period and change the booking day?"
FULL_CLAIM = "Yes. Members may choose morning or afternoon sessions and change the booking day."
PART_CLAIM = "Members may choose morning or afternoon workshop sessions."
PART_QUOTE = "Members may choose morning or afternoon workshop sessions"


@dataclass(frozen=True)
class CoverageScenario:
    name: str
    question: str
    claim: str
    quote: str
    missing: tuple[str, ...]
    verdict: dict
    outcome: str
    reason: str = ""


SCENARIOS = (
    CoverageScenario(
        "documented_categories_answer_general_capability", GENERAL_QUESTION,
        FULL_CLAIM, SOURCE, (), {}, "answer",
    ),
    CoverageScenario(
        "explicit_additional_value_is_genuinely_missing",
        "Can I choose a workshop session period and change the booking day, and what is the exact start time?",
        FULL_CLAIM, SOURCE, ("exact start time",), {}, "partial_answer",
    ),
    CoverageScenario(
        "invented_fine_grained_limitation_is_rejected", GENERAL_QUESTION,
        FULL_CLAIM, SOURCE, ("exact start time",),
        {"missing_parts_are_requests": False}, "insufficient_evidence", "invalid_missing_details",
    ),
    CoverageScenario(
        "genuine_requested_condition_cannot_be_omitted", GENERAL_QUESTION,
        PART_CLAIM, PART_QUOTE, (), {"question_covered": False},
        "insufficient_evidence", "incomplete_question_coverage",
    ),
    CoverageScenario(
        "broad_evidence_does_not_establish_specific_choice",
        "Can I choose any instructor for the workshop session?",
        "Yes, members may choose any instructor.", SOURCE, (), {"supported": [False]},
        "insufficient_evidence", "unsupported_claim",
    ),
    CoverageScenario(
        "missing_label_already_answerable_from_evidence", GENERAL_QUESTION,
        PART_CLAIM, PART_QUOTE, ("ability to change the booking day",),
        {"missing_parts_are_requests": False}, "insufficient_evidence", "invalid_missing_details",
    ),
)


@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda scenario: scenario.name)
def test_bounded_coverage_preserves_requested_granularity(scenario):
    requests, searches, telemetry = [], [], {}

    def respond(request):
        body = json.loads(request.content)
        requests.append(body)
        name = body["response_format"]["json_schema"]["name"]
        instruction = body["messages"][0]["content"]
        data = json.loads(body["messages"][1]["content"])
        assert data["question"] == scenario.question
        if name == "ResolveScopeDecision":
            content = scope_output(scenario.question)
        elif name == "BoundedAssessedDraft":
            assert "Match the granularity of the actual request" in instruction
            assert "Remove unrequested refinements" in instruction
            assert "never imply that more specific undocumented options are supported" in instruction
            assert data["evidence"][0]["source_text"] == SOURCE
            content = {
                "outcome": "partial_answer" if scenario.missing else "answer",
                "answer_order": [0], "missing_details": list(scenario.missing),
                "facts": [{"text": scenario.claim, "sources": [{
                    "evidence_id": data["evidence"][0]["id"], "quote": scenario.quote,
                }]}], "clarification": "",
            }
        else:
            assert name == "BoundedVerification"
            assert "Reconstruct the request at its actual granularity" in instruction
            assert "missing_parts_are_requests=false for an invented finer-grained requirement" in instruction
            assert "Never infer a more specific capability" in instruction
            assert data["evidence"][0]["source_text"] == SOURCE
            assert data["missing_details"] == list(scenario.missing)
            assert data["claims"][0]["text"] == scenario.claim
            content = verdict_output(**scenario.verdict)
        return httpx.Response(200, json={
            "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(content)}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 25, "total_tokens": 125},
        })

    def search(question, *, fusion):
        searches.append((question, fusion))
        return [RankedChunk("workshop", "fixture", "fixture.pdf", "a" * 64, 1,
                            ("Workshop bookings",), SOURCE, SOURCE, 1, 0.9, "dbsf")]

    with httpx.Client(base_url=OPENROUTER_BASE_URL, transport=httpx.MockTransport(respond)) as client:
        service = ChatService(MemoryThreads(), OpenRouterChat(client, "fixture", 12, 3),
                              lambda: SimpleNamespace(hybrid=search), mode="bounded")
        result = service.run("owner", ChatRequest(question=scenario.question), uuid4(),
                             telemetry=telemetry, company_name="WorkshopCo")

    assert result.outcome == scenario.outcome
    assert telemetry["chat_logical_calls"] == telemetry["chat_http_attempts"] == len(requests) == 3
    assert telemetry["transport_retries"] == 0
    assert [body["max_tokens"] for body in requests] == [300, 600, 300]
    assert [body["response_format"]["json_schema"]["name"] for body in requests] == [
        "ResolveScopeDecision", "BoundedAssessedDraft", "BoundedVerification",
    ]
    assert all(body["provider"] == {
        "require_parameters": True, "data_collection": "deny", "zdr": True,
    } for body in requests)
    assert searches == [(scenario.question, "dbsf")]
    assert telemetry["local_validation_status"] == "passed"
    assert telemetry["verification_failure_reason"] == scenario.reason
    assert result.presentation is not None
    if scenario.reason:
        assert telemetry["verification_status"] == "rejected"
        assert not result.citations and not result.presentation.claims
        assert not result.presentation.limitations
        assert scenario.claim not in result.text
    else:
        assert telemetry["verification_status"] == "passed"
        assert result.citations[0].chunk_id == "workshop"
        assert scenario.claim in result.text
        assert result.presentation.limitations == [
            f"The reference does not specify {detail}." for detail in scenario.missing
        ]
