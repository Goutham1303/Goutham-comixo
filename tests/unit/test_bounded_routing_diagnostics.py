"""Real-graph routing regressions with a scripted provider, not live quality tests."""

import json
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest

from rag.agent.contracts import ChatRequest, Message
from rag.agent.errors import ChatError
from rag.agent.openrouter_chat import OPENROUTER_BASE_URL, OpenRouterChat
from rag.agent.service import ChatService
from rag.agent.sufficiency import LIVE_SLOT, static_evidence_limit
from rag.storage.chat import MemoryThreads
from test_bounded_verify import scope_output


# Different domain and wording from the evaluated challenge.
SLOT_QUERY = "Is the 09:15 pickup slot available for my reservation tomorrow?"
ROLE_QUERY = "How do I join the equipment club?"
CLARIFICATION = "Are you joining as a member or as a volunteer?"


@pytest.mark.parametrize("question,expected", [
    (SLOT_QUERY, "personal_live_slot_unavailable"),
    ("Are the morning appointment slots available for our reservation next Friday?", "personal_live_slot_unavailable"),
    ("Is the afternoon collection slot available at my branch today?", "personal_live_slot_unavailable"),
    ("Is the morning pickup slot available?", None),
    ("Is the morning pickup slot available for my reservation?", None),
    ("Is the morning pickup slot available for my reservation every Monday?", None),
    ("Is the morning pickup slot available for my reservation tomorrow and what is the fee?", None),
    ("Is the morning pickup slot available for my reservation tomorrow, explain the policy?", None),
    ("Is the morning pickup slot available for my reservation tomorrow according to the document?", None),
    ("Is the morning pickup slot available for my reservation tomorrow; explain the fee?", None),
    ("Is the morning pickup slot available for my reservation tomorrow? What is the fee?", None),
])
def test_slot_check_is_narrow(question, expected):
    assert static_evidence_limit(question) == expected


def clarification_decision(text=CLARIFICATION, **changes):
    return {**scope_output(""), "action": "clarification", "clarification": text, **changes}


@pytest.mark.parametrize("question,decision,expected,reason,history", [
    (SLOT_QUERY, scope_output(SLOT_QUERY), "insufficient_evidence", "original_question_preserved", ()),
    (SLOT_QUERY, clarification_decision("Which reservation number do you mean?"),
     "insufficient_evidence", "static_source_limit_no_clarification", ()),
    (ROLE_QUERY, clarification_decision(), "clarification", None, ()),
    (SLOT_QUERY, clarification_decision(), "clarification", None,
     (Message(role="user", content="I have two different equipment loans."),)),
    # A policy flag must still take precedence over the static limit.
    (SLOT_QUERY, clarification_decision(outside_scope=True), "insufficient_evidence", None, ()),
    (ROLE_QUERY, clarification_decision(in_scope_question=ROLE_QUERY),
     "invalid_model_response", "clarification_has_query", ()),
    (ROLE_QUERY, {**scope_output(""), "action": "refuse"},
     "invalid_model_response", "missing_policy_decision", ()),
    (ROLE_QUERY, clarification_decision("Please specify the role."),
     "invalid_model_response", "invalid_clarification_format", ()),
    (ROLE_QUERY, {**scope_output(ROLE_QUERY), "clarification": CLARIFICATION},
     "invalid_model_response", "retrieve_has_clarification", ()),
    (SLOT_QUERY, clarification_decision(in_scope_question=SLOT_QUERY),
     "invalid_model_response", "clarification_has_query", ()),
], ids=[
    "slot_retrieve_stops", "slot_unnecessary_clarification_stops", "real_ambiguity",
    "history_is_not_ignored", "flagged_scope", "contradictory_clarification",
    "unflagged_refuse", "malformed_clarification", "contradictory_retrieve", "invalid_slot_decision",
])
def test_routing_failures_and_static_limit_no_extra_calls(question, decision, expected, reason, history):
    requests, searches, telemetry = [], [], {}

    def respond(request):
        body = json.loads(request.content)
        requests.append(body)
        assert body["response_format"]["json_schema"]["name"] == "ResolveScopeDecision"
        instruction = body["messages"][0]["content"]
        assert "Never populate the allowed query and clarification together" in instruction
        assert "Do not refuse solely for lack of expected evidence" in instruction
        return httpx.Response(200, json={
            "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(decision)}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 25, "total_tokens": 125},
        })

    def search(question, *, fusion):
        searches.append((question, fusion))
        raise AssertionError("This request must stop before retrieval")

    with httpx.Client(base_url=OPENROUTER_BASE_URL, transport=httpx.MockTransport(respond)) as client:
        service = ChatService(MemoryThreads(), OpenRouterChat(client, "fixture", 12, 3),
                              lambda: SimpleNamespace(hybrid=search), mode="bounded")
        if expected == "invalid_model_response":
            with pytest.raises(ChatError) as exc:
                service.run("owner", ChatRequest(question=question), uuid4(), telemetry=telemetry,
                            prior_turns=list(history), company_name="EquipmentCo")
            assert exc.value.code == expected and exc.value.status == 502
            assert telemetry["failed_stage"] == "resolve_scope"
            assert telemetry["model_calls"][0]["structured_failure_kind"] == "contract_invariant"
        else:
            result = service.run("owner", ChatRequest(question=question), uuid4(), telemetry=telemetry,
                                 prior_turns=list(history), company_name="EquipmentCo")
            assert result.outcome == expected and result.citations == []
            if telemetry.get("assessment_reason") == "personal_live_slot_unavailable":
                assert result.text == LIVE_SLOT
                assert "reservation number" not in result.text
            elif expected == "clarification":
                assert result.text == CLARIFICATION
            else:
                assert decision["outside_scope"]
                assert result.presentation.notices
        assert telemetry.get("resolution_reason") == reason
        assert telemetry["chat_logical_calls"] == telemetry["chat_http_attempts"] == len(requests) == 1
        assert requests[0]["provider"] == {"require_parameters": True, "data_collection": "deny", "zdr": True}
        assert requests[0]["max_tokens"] == 300
        assert not searches
