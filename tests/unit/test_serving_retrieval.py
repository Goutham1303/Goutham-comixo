"""Evaluation ranking metrics and actual bounded graph capture tests."""

from pathlib import Path

import httpx
import pytest

from evals.answers import evaluate_case
from evals.metrics import evidence_id
from evals.retrieval_scoring import EvidenceMapper
from evals.serving_retrieval import RetrievalCapture, retrieval_summary
from evals.validate import case_errors, read_cases
from rag.agent.openrouter_chat import OPENROUTER_BASE_URL, OpenRouterChat
from rag.agent.service import ChatService
from rag.storage.chat import MemoryThreads
from test_bounded_conversation_budget import ScriptedTransport
from test_bounded_verify import QUESTION, FACT, OTHER


def row(key, page, source):
    return {"chunk_id": key, "doc_id": "cookr", "page": page, "source_text": source,
            "source_start": 0, "source_end": len(source),
            "source_filename": "fixture.pdf", "pdf_sha256": "a" * 64,
            "heading_path": ["Delivery"]}


def span(page, text):
    return {"doc_id": "cookr", "page": page, "excerpt": text, "heading": "Delivery"}


def case(key, evidence, outcome="answer"):
    return {"id": key, "split": "dev", "question": QUESTION,
            "expected_outcome": outcome, "evidence": evidence}


CHUNKS = {r["chunk_id"]: r for r in (row("one", 1, FACT), row("two", 2, OTHER))}


def test_challenge_is_separate_and_has_twelve_negative_or_unclear_cases():
    cases = [c for _, c in read_cases(Path("evals/golden-challenge-v1.jsonl"))[0]]
    assert len(cases) == len({c["id"] for c in cases}) == 16
    for c in cases:
        assert not list(case_errors(c, None, None))
        assert c["id"].startswith("challenge-") and c["split"] == "dev"
    assert sum(c["expected_outcome"] == "insufficient_evidence" for c in cases) == 6
    assert sum(c["expected_outcome"] == "clarification" for c in cases) == 6
    assert sum(bool(c["evidence"]) for c in cases) == 4
    assert sum("follow_up" in c["tags"] for c in cases) == 1


@pytest.mark.parametrize("scenario,expected_status,calls", [
    ("supported", "captured", 3),
    ("negative_verdict", "captured", 3),
    ("no_evidence", "captured", 1),
    ("ambiguous", "skipped", 1),
    ("verify_timeout", "captured", 3),
    ("scope_timeout", "missing", 1),
])
def test_actual_ranking_capture_independent_of_citations(scenario, expected_status, calls):
    script = ScriptedTransport()
    script.follow_up = True
    script.scenario = scenario
    # The real graph uses the fixture retriever and mock transport. The
    # evaluator observes that very same search, not a second retrieval.
    with httpx.Client(base_url=OPENROUTER_BASE_URL, transport=httpx.MockTransport(script.respond)) as client:
        service = ChatService(MemoryThreads(), OpenRouterChat(client, "fixture", 12, 3),
                              lambda: script.search, mode="bounded")
        record = evaluate_case(case("c", [span(2, OTHER)]), service, CHUNKS, EvidenceMapper(CHUNKS.values()))
    capture = record["retrieval"]
    assert capture["status"] == expected_status
    assert len(script.requests) == calls
    assert len(script.searches) == (1 if expected_status == "captured" else 0)
    if expected_status == "captured":
        ids = [] if scenario == "no_evidence" else ["one", "two"]
        assert capture["chunk_ids"] == {"fused": ids, "selected": ids}
        if ids:
            assert capture["rankings"]["fused"] == [[], [evidence_id(span(2, OTHER))]]
        if scenario == "negative_verdict":
            assert record["response"]["citations"] == []


def test_retrieval_denominators_and_exact_scores():
    cases = [case("found", [span(1, FACT), span(2, OTHER)]),
             case("skip", [span(2, OTHER)]),
             case("missing", [span(2, OTHER)]),
             case("negative", [], "insufficient_evidence")]
    mapper = EvidenceMapper(CHUNKS.values())
    capture = RetrievalCapture()
    capture.observe(("one", "two"), ("two",))
    stats = {"chat_execution_mode": "bounded", "node_ms": {"retrieve": [1]}}
    found = capture.report(cases[0], stats, mapper, completed=True)
    skip = RetrievalCapture().report(cases[1], {"chat_execution_mode": "bounded",
                                               "node_ms": {"resolve_scope": [1]}}, mapper, completed=True)
    summary = retrieval_summary(cases, [
        {"case_id": "found", "retrieval": found},
        {"case_id": "skip", "retrieval": skip},
        {"case_id": "negative", "response": {"outcome": "insufficient_evidence"}},
    ])
    assert summary["gold_eligible_cases"] == 3
    assert summary["gold_missing_ranking_case_ids"] == ["missing"]
    assert summary["gold_skipped_case_ids"] == ["skip"]
    assert not summary["complete_gold_coverage"]
    assert summary["unlabelled_case_ids"] == ["negative"]
    assert summary["stages"]["fused"]["scored_cases"] == 2
    assert summary["stages"]["fused"]["recall_at_5"] == 0.5
    assert summary["stages"]["selected"]["recall_at_5"] == 0.25
    assert summary["stages"]["selected"]["mrr_at_5"] == 0.5
    assert summary["outcomes_by_expected"]["insufficient_evidence"]["matched"] == 1


def test_unknown_and_duplicate_capture_are_not_zero_rankings():
    mapper = EvidenceMapper(CHUNKS.values())
    capture = RetrievalCapture()
    capture.observe(("unknown",), ())
    stats = {"chat_execution_mode": "bounded"}
    assert capture.report(case("c", []), stats, mapper, completed=True)["status"] == "unknown_chunk"
    capture.observe((), ())
    assert capture.report(case("c", []), stats, mapper, completed=True)["status"] == "invalid_capture"


def test_no_gold_returns_null_metrics():
    report = retrieval_summary([case("unclear", [], "clarification")], [])
    assert report["stages"]["fused"]["scored_cases"] == 0
    assert report["stages"]["fused"]["recall_at_5"] is None
    assert report["stages"]["fused"]["mrr_at_5"] is None
