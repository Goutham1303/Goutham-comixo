import hashlib
import json

import pytest

from evals.validate import validate


@pytest.fixture
def sample(tmp_path):
    import pymupdf

    pdf_path = tmp_path / "fixture.pdf"
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((72, 72), "Page one.\nThe library opens at 9.")
        pdf.new_page().insert_text((72, 72), "Page two.\nThe museum opens at 10.")
        pdf.save(pdf_path)
    manifest_path = tmp_path / "corpus.json"
    manifest_path.write_text(json.dumps({
        "schema_version": 1,
        "doc_id": "fixture",
        "filename": pdf_path.name,
        "sha256": hashlib.sha256(pdf_path.read_bytes()).hexdigest(),
        "page_count": 2,
    }), encoding="utf-8")
    dataset_path = tmp_path / "golden.jsonl"
    case = {
        "id": "case-1",
        "split": "dev",
        "intent_group": "opening",
        "tags": ["fixture"],
        "question": "When does the library open?",
        "expected_outcome": "answer",
        "expected_answer": "At 9.",
        "evidence": [{
            "doc_id": "fixture", "page": 1, "heading": None,
            "excerpt": "Page one.   The library opens at 9.",
        }],
    }
    return dataset_path, manifest_path, tmp_path, case


def write_cases(path, *cases):
    path.write_text("".join(json.dumps(case) + "\n" for case in cases), encoding="utf-8")


def test_validator_checks_physical_pages_and_normalized_quotes(sample):
    dataset, manifest, corpus, case = sample
    write_cases(dataset, case)
    assert validate(dataset, manifest, corpus) == (1, [])

    evidence = case["evidence"][0]
    wrong_page = {**case, "id": "wrong-page", "evidence": [{**evidence, "page": 2}]}
    out_of_range = {**case, "id": "out-of-range", "evidence": [{**evidence, "page": 3}]}
    write_cases(dataset, wrong_page, out_of_range)
    count, errors = validate(dataset, manifest, corpus)
    assert count == 2
    assert any("wrong-page" in error and "not found on physical page 2" in error for error in errors)
    assert any("out-of-range" in error and "valid 1-based" in error for error in errors)


def test_validator_reports_duplicates_split_leakage_and_invalid_outcomes(sample):
    dataset, manifest, corpus, case = sample
    write_cases(
        dataset,
        case,
        {**case, "split": "held_out", "expected_outcome": "guess"},
        {**case, "id": "partial", "expected_outcome": "partial_answer", "evidence": []},
        {**case, "id": "clarify", "expected_outcome": "clarification"},
        {**case, "id": "abstain", "expected_outcome": "insufficient_evidence", "evidence": []},
        {**case, "id": "follow-up", "tags": ["follow_up"]},
    )

    _, errors = validate(dataset, manifest, corpus)
    for label, error_fragment in (
        ("case-1", "duplicate case ID"),
        ("case-1", "leaks across splits"),
        ("case-1", "expected_outcome"),
        ("partial", "supported_facts"),
        ("partial", "missing_parts"),
        ("partial", "at least one evidence"),
        ("clarify", "expected_clarification"),
        ("clarify", "evidence must be empty"),
        ("abstain", "review_note"),
        ("follow-up", "prior_turns"),
    ):
        assert any(label in error and error_fragment in error for error in errors)


def test_validator_rejects_a_different_pdf_version(sample):
    dataset, manifest, corpus, case = sample
    write_cases(dataset, case)
    with (corpus / "fixture.pdf").open("ab") as pdf:
        pdf.write(b"\n% changed version\n")
    count, errors = validate(dataset, manifest, corpus)
    assert count == 1
    assert len(errors) == 1
    assert "SHA-256 mismatch" in errors[0]
