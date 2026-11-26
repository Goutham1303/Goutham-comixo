from fractions import Fraction

import pytest

from evals.metrics import evaluate, evidence_id


def test_hand_scored_rankings_and_cutoffs():
    first, second, third = [
        {"doc_id": "fixture", "page": 1, "heading": "Heading", "excerpt": text}
        for text in ("Span A", "Span B", "Span C")
    ]
    a, b, _ = map(evidence_id, (first, second, third))
    gold_by_case = {
        "first": [first],
        "later": [first],
        "miss": [first],
        "multiple": [first, second, third],
        "duplicate": [first, second],
        "past-cutoff": [second],
        "clarify": [],
        "abstain": [],
        "held": [second],
    }
    cases = [
        {"id": name, "split": "held_out" if name == "held" else "dev", "evidence": gold}
        for name, gold in gold_by_case.items()
    ]
    rankings = {
        "first": [[a]],
        "later": [[], [a]],
        "miss": [[b]],
        "multiple": [[a, b]],
        "duplicate": [[a, a], [a], [b]],
        "past-cutoff": [[], [], [b]],
        "clarify": [[a]],
        "held": [[b]],
    }

    report = evaluate(cases, rankings, 2)
    expected = {
        "first": (1, 1),
        "later": (1, 0.5),
        "miss": (0, 0),
        "multiple": (2 / 3, 1),
        "duplicate": (0.5, 1),
        "past-cutoff": (0, 0),
    }
    assert set(report["per_case"]) == expected.keys()
    for name, (recall, rr) in expected.items():
        assert report["per_case"][name] == {"recall_at_k": recall, "reciprocal_rank_at_k": rr}
    assert report["scored_cases"] == 6
    assert report["recall_at_k"] == pytest.approx(float(Fraction(19, 36)))
    assert report["mrr_at_k"] == pytest.approx(float(Fraction(7, 12)))
    assert report["without_gold_case_ids"] == ["clarify", "abstain"]
    assert report["missing_ranking_case_ids"] == []

    wider = evaluate(cases, rankings, 3)
    assert wider["per_case"]["duplicate"]["recall_at_k"] == 1
    assert wider["per_case"]["past-cutoff"] == {"recall_at_k": 1, "reciprocal_rank_at_k": 1 / 3}
    assert set(evaluate(cases, rankings, 2, split="held_out")["per_case"]) == {"held"}


def test_evidence_identity_ignores_heading_and_normalizes_whitespace():
    span = {"doc_id": "fixture", "page": 1, "heading": "A", "excerpt": "one two"}
    assert evidence_id(span) == evidence_id({**span, "heading": "B", "excerpt": "one\n   two"})
    assert evidence_id(span) != evidence_id({**span, "page": 2})
    assert evidence_id(span) != evidence_id({**span, "doc_id": "another"})


def test_missing_rankings_are_reported_and_scored_as_misses():
    span = {"doc_id": "fixture", "page": 1, "excerpt": "Span A"}
    case = {"id": "absent", "split": "dev", "evidence": [span, span]}
    report = evaluate([case], {}, 1)
    assert report["missing_ranking_case_ids"] == ["absent"]
    assert report["recall_at_k"] == report["mrr_at_k"] == 0
    assert evaluate([case], {"absent": [[evidence_id(span)]]}, 1)["recall_at_k"] == 1


def test_no_gold_means_no_aggregate_and_k_must_be_positive():
    case = {"id": "no-gold", "split": "dev", "evidence": []}
    report = evaluate([case], {}, 1)
    assert report["scored_cases"] == 0
    assert report["recall_at_k"] is report["mrr_at_k"] is None
    assert report["without_gold_case_ids"] == ["no-gold"]
    with pytest.raises(ValueError, match="positive integer"):
        evaluate([case], {}, 0)
