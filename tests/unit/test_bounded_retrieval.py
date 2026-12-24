"""Bounded retrieval stage and integration tests using local fixtures."""

import json
from time import monotonic
from types import SimpleNamespace
from uuid import uuid4

import pytest

from rag.agent.contracts import Message, ResolveScopeDecision, ScopeDecision
from rag.agent.errors import ChatError
from rag.agent.execution import ExecutionBudget
from rag.agent.graph import (
    State, Turn, after_bounded_retrieve, after_resolve_scope, bounded_source_data,
    finish, measured, prepare_input, resolve_scope, retrieve,
)
from rag.retrieval.search import RankedChunk


def chunk(i, *, text="Exact source passage.", doc_id="cookr"):
    return RankedChunk(
        str(i), doc_id, "cookr.pdf", "a" * 64, i, ("Services",),
        text, "PRIVATE_INDEX_CONTEXT", i, 0.9, "dbsf",
        source_url="https://example.test/services",
    )


class Retriever:
    def __init__(self, hits, *, final_k=5, doc_id="cookr"):
        self.hits = hits
        self.doc_id = doc_id
        self.settings = SimpleNamespace(final_k=final_k)
        self.queries = []

    def hybrid(self, question, *, fusion):
        self.queries.append((question, fusion))
        return self.hits


class Model:
    def ask(self, stage, instruction, schema, data, turn):
        assert stage == "resolve_scope" and schema is ResolveScopeDecision
        return schema.model_validate({
            "action": "retrieve", "resolved_query": "Who founded Cookr?",
            "in_scope_question": "Who founded Cookr?", "clarification": "",
            "outside_scope": False, "restricted_health": False,
            "restricted_financials": False, "flagged_parts": [],
        })


def prefix(hits, *, final_k=5, doc_id="cookr"):
    retriever = Retriever(hits, final_k=final_k, doc_id=doc_id)
    turn = Turn(Model(), retriever, uuid4(), uuid4(), monotonic() + 30,
                execution=ExecutionBudget(bounded=True), company_name="Cookr")
    state = {"question": "Who founded it?", "history": [
        Message(role="user", content="Tell me about Cookr."),
        Message(role="assistant", content="PRIVATE_HISTORY"),
    ]}
    state.update(prepare_input(state, turn))
    state.update(resolve_scope(state, turn))
    return state, turn, retriever


def test_retrieval_uses_only_allowed_query_and_dbsf_once():
    hits = [chunk(i) for i in range(1, 21)]
    state, turn, retriever = prefix(hits, final_k=3)
    state.update(retrieve(state, turn))
    assert retriever.queries == [("Who founded Cookr?", "dbsf")]
    assert list(state["evidence"].values()) == hits[:3]
    assert after_bounded_retrieve(state) == "assess_generate"
    assert turn.execution.logical_calls == 1
    assert turn.evidence_metrics["evidence_selected_count"] == 3


def test_bounded_model_payload_excludes_history_query_duplication_and_backend_metadata():
    original = chunk(1, text="Exact source with  spaces.")
    state, turn, _ = prefix([original])
    state.update(retrieve(state, turn))
    data = bounded_source_data(state)
    assert set(data) == {"question", "evidence"}
    assert data["question"] == "Who founded Cookr?"
    assert data["evidence"] == [{
        "id": next(iter(state["evidence"])), "heading_path": ("Services",),
        "source_text": original.source_text,
    }]
    assert "PRIVATE" not in json.dumps(data)
    assert next(iter(state["evidence"].values())) is original


@pytest.mark.parametrize("hits", [[], [chunk(1, text="🙂" * 4000)], [chunk(1, text="  ")]])
def test_empty_prepared_context_stops_after_call_one(hits):
    state, turn, retriever = prefix(hits)
    state.update(retrieve(state, turn))
    assert after_bounded_retrieve(state) == "finish"
    assert len(retriever.queries) == turn.execution.logical_calls == 1
    result = finish(state, turn)["result"]
    assert result.outcome == "insufficient_evidence" and not result.citations
    with pytest.raises(ChatError):
        bounded_source_data(state)


@pytest.mark.parametrize("change", [
    {"query": "Different query"},
    {"question": "Different question"},
    {"clarification": "Which service?"},
    {"scope": ScopeDecision(in_scope_question="", outside_scope=True,
                           restricted_health=False, restricted_financials=False, flagged_parts=[])},
])
def test_invalid_scope_cannot_reach_provider(change):
    state, turn, retriever = prefix([chunk(1)])
    state.update(change)
    with pytest.raises(ChatError):
        retrieve(state, turn)
    assert retriever.queries == []


def test_repeated_retrieval_is_not_admitted():
    state, turn, retriever = prefix([chunk(1)])
    state.update(retrieve(state, turn))
    with pytest.raises(ChatError):
        retrieve(state, turn)
    assert len(retriever.queries) == 1


def test_document_mismatch_is_technical_failure_not_empty_evidence():
    state, turn, _ = prefix([chunk(1, doc_id="other")], doc_id="cookr")
    with pytest.raises(ChatError) as caught:
        retrieve(state, turn)
    assert caught.value.code == "invalid_retrieval_response"


def test_retrieval_failure_not_converted_to_abstention():
    state, turn, retriever = prefix([])
    def fail(*args, **kwargs):
        raise ChatError("provider_timeout", 504, "Retrieval timed out.")
    retriever.hybrid = fail
    with pytest.raises(ChatError) as caught:
        retrieve(state, turn)
    assert caught.value.code == "provider_timeout"


def test_legacy_retrieval_remains_unbounded_by_new_context_policy():
    hits = [chunk(i, text="x" * 3000) for i in range(1, 6)]
    retriever = Retriever(hits)
    turn = Turn(Model(), retriever, uuid4(), uuid4(), monotonic() + 30)
    state = {"question": "Fixture", "query": "Fixture"}
    assert list(retrieve(state, turn)["evidence"].values()) == hits
    assert turn.evidence_metrics is None


def test_graph_prefix_routes_empty_retrieval_to_finish():
    from langgraph.graph import END, START, StateGraph
    state, turn, retriever = prefix([])
    # Fresh turn and budget: the graph itself must execute the prefix.
    turn = Turn(Model(), retriever, uuid4(), uuid4(), monotonic() + 30,
                execution=ExecutionBudget(bounded=True), company_name="Cookr")

    def unexpected_assessment(state: State):
        pytest.fail("Empty evidence must never reach generation")

    graph = StateGraph(State, context_schema=Turn)
    for node in (prepare_input, resolve_scope, retrieve, finish):
        graph.add_node(node.__name__, measured(node))
    graph.add_node("assess_generate", unexpected_assessment)
    graph.add_edge(START, "prepare_input")
    graph.add_edge("prepare_input", "resolve_scope")
    graph.add_conditional_edges("resolve_scope", after_resolve_scope, ["retrieve", "finish"])
    graph.add_conditional_edges("retrieve", after_bounded_retrieve, ["assess_generate", "finish"])
    graph.add_edge("assess_generate", END)
    graph.add_edge("finish", END)
    output = graph.compile().invoke({"question": "Who founded it?", "history": state["history"]}, context=turn)
    assert output["result"].outcome == "insufficient_evidence"
    assert turn.execution.logical_calls == 1
    assert len(retriever.queries) == 1


def test_prepared_evidence_supports_original_citation_metadata_and_safe_metrics():
    from rag.agent.contracts import Assessment, Draft
    from rag.agent.service import ChatService

    original = chunk(7, text="The founder is a fictional person.")
    state, turn, retriever = prefix([original])
    state.update(retrieve(state, turn))
    key = next(iter(state["evidence"]))
    # Fixture verdict only: exercise citation construction after verification.
    turn.execution.start_call("assess_generate")
    turn.execution.start_call("verify")
    turn.bounded_verified = True
    state.update(valid=True, assessment=Assessment(
        outcome="answer", clarification="", requested_details=[],
        supported_facts=[{"statement": original.source_text, "evidence_ids": [key]}],
    ), draft=Draft(claims=[{
        "text": original.source_text,
        "sources": [{"evidence_id": key, "quote": original.source_text}],
    }]))
    result = finish(state, turn)["result"]
    citation, = result.citations
    assert (citation.doc_id, citation.chunk_id, citation.page, citation.source_url) == (
        original.doc_id, original.chunk_id, original.page, original.source_url,
    )
    assert citation.heading_path == original.heading_path
    assert citation.pdf_sha256 == original.pdf_sha256
    stats = {}
    service = ChatService(None, turn.model, lambda: retriever)
    service.record(turn, result, None, stats)
    assert stats["evidence_selected_count"] == 1
    assert stats["evidence_selected_bytes"] == stats["evidence_input_bytes"]
    assert original.source_text not in json.dumps(stats)
    assert "PRIVATE_HISTORY" not in json.dumps(stats)
