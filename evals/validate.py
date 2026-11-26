"""Validate the golden JSONL against the exact local Cookr PDF."""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

EVALS_DIR = Path(__file__).resolve().parent
GOLDEN_PATH = EVALS_DIR / "golden.jsonl"
MANIFEST_PATH = EVALS_DIR / "corpus.json"
CORPUS_DIR = EVALS_DIR.parent / "data" / "raw"
SPLITS = ("dev", "held_out")
OUTCOMES = ("answer", "partial_answer", "clarification", "insufficient_evidence")


def normalize_whitespace(text):
    return " ".join(text.split())


def is_text(value):
    return isinstance(value, str) and bool(value.strip())


def is_text_list(value):
    return isinstance(value, list) and bool(value) and all(map(is_text, value))


def read_cases(path):
    cases, errors = [], []
    with path.open(encoding="utf-8-sig") as dataset:
        for line_number, line in enumerate(dataset, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except ValueError as exc:
                errors.append(f"line {line_number}: invalid JSON ({exc})")
                continue
            if isinstance(value, dict):
                cases.append((line_number, value))
            else:
                errors.append(f"line {line_number}: expected a JSON object")
    if not cases:
        errors.append("dataset has no cases")
    return cases, errors


def read_manifest(path):
    manifest = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(manifest, dict) or type(manifest.get("schema_version")) is not int:
        raise ValueError("manifest must be an object with an integer schema_version")
    if manifest["schema_version"] != 1:
        raise ValueError("unsupported manifest schema_version")
    filename = manifest.get("filename")
    if not is_text(filename) or re.fullmatch(r"[^/\\:]+\.pdf", filename) is None:
        raise ValueError("manifest filename must be a PDF basename")
    if not is_text(manifest.get("doc_id")):
        raise ValueError("manifest doc_id must be a nonempty string")
    sha256 = manifest.get("sha256")
    if not isinstance(sha256, str) or re.fullmatch(r"[0-9a-f]{64}", sha256) is None:
        raise ValueError("manifest sha256 must be 64 lowercase hex digits")
    if type(manifest.get("page_count")) is not int or manifest["page_count"] < 1:
        raise ValueError("manifest page_count must be a positive integer")
    return manifest


def read_pages(pdf_bytes):
    import pymupdf

    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as pdf:
        if pdf.needs_pass:
            raise ValueError("PDF is password protected")
        return [normalize_whitespace(page.get_text(sort=True)) for page in pdf]


def evidence_key(span):
    return span["doc_id"], span["page"], normalize_whitespace(span["excerpt"])


def evidence_errors(evidence, manifest, pages):
    seen = set()
    for number, span in enumerate(evidence, 1):
        prefix = f"evidence[{number}]"
        if not isinstance(span, dict):
            yield f"{prefix} must be an object"
            continue
        doc_id, page, excerpt = span.get("doc_id"), span.get("page"), span.get("excerpt")
        if not is_text(doc_id) or (manifest and doc_id != manifest["doc_id"]):
            yield f"{prefix}.doc_id must match the corpus manifest"
        if "heading" not in span or (span["heading"] is not None and not is_text(span["heading"])):
            yield f"{prefix}.heading must be a nonempty string or null"
        if type(page) is not int or page < 1 or (manifest and page > manifest["page_count"]):
            yield f"{prefix}.page must be a valid 1-based physical page"
            continue
        if not is_text(excerpt):
            yield f"{prefix}.excerpt must be a nonempty string"
            continue
        if is_text(doc_id):
            key = evidence_key(span)
            if key in seen:
                yield f"{prefix} duplicates an evidence span"
            seen.add(key)
        if pages is not None:
            if not pages[page - 1]:
                yield f"{prefix} refers to a page with no extractable text"
            elif normalize_whitespace(excerpt) not in pages[page - 1]:
                yield f"{prefix}.excerpt was not found on physical page {page}"


def case_errors(case, manifest, pages):
    for field in ("id", "intent_group", "question"):
        if not is_text(case.get(field)):
            yield f"{field} must be a nonempty string"
    if case.get("split") not in SPLITS:
        yield f"split must be one of {', '.join(SPLITS)}"
    tags = case.get("tags")
    if not is_text_list(tags) or len(set(tags)) != len(tags):
        yield "tags must be a nonempty list of distinct strings"
    follow_up = is_text_list(tags) and "follow_up" in tags
    if follow_up:
        turns = case.get("prior_turns")
        if not isinstance(turns, list) or not turns or any(
            not isinstance(turn, dict)
            or turn.get("role") not in ("user", "assistant")
            or not is_text(turn.get("content"))
            for turn in turns
        ):
            yield "follow_up requires prior_turns with user/assistant roles and nonempty content"
    elif "prior_turns" in case:
        yield "prior_turns is reserved for follow_up cases"

    outcome = case.get("expected_outcome")
    if outcome not in OUTCOMES:
        yield f"expected_outcome must be one of {', '.join(OUTCOMES)}"
    if outcome in ("answer", "partial_answer", "insufficient_evidence") and not is_text(case.get("expected_answer")):
        yield "expected_answer is required for answer, partial_answer and insufficient_evidence"
    if outcome == "partial_answer":
        for field in ("supported_facts", "missing_parts"):
            if not is_text_list(case.get(field)):
                yield f"{field} must be a nonempty list for partial_answer"
    if outcome == "clarification" and not is_text(case.get("expected_clarification")):
        yield "expected_clarification is required for clarification"
    if outcome == "insufficient_evidence" and not is_text(case.get("review_note")):
        yield "review_note is required for insufficient_evidence"

    evidence = case.get("evidence")
    if not isinstance(evidence, list):
        yield "evidence must be a list"
        return
    if outcome in ("answer", "partial_answer") and not evidence:
        yield "at least one evidence span is required"
    if outcome in ("clarification", "insufficient_evidence") and evidence:
        yield "evidence must be empty for clarification and insufficient_evidence"
    yield from evidence_errors(evidence, manifest, pages)


def validate(golden_path=GOLDEN_PATH, manifest_path=MANIFEST_PATH, corpus_dir=CORPUS_DIR):
    errors = []
    manifest = pages = None
    try:
        manifest = read_manifest(manifest_path)
        pdf_path = corpus_dir / manifest["filename"]
        pdf_bytes = pdf_path.read_bytes()
        actual_hash = hashlib.sha256(pdf_bytes).hexdigest()
        if actual_hash != manifest["sha256"]:
            raise ValueError(f"{pdf_path}: SHA-256 mismatch (found {actual_hash})")
        extracted_pages = read_pages(pdf_bytes)
        if len(extracted_pages) != manifest["page_count"]:
            raise ValueError(f"{pdf_path}: page count differs from manifest")
        if not any(extracted_pages):
            raise ValueError(f"{pdf_path}: no extractable text")
        pages = extracted_pages
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        errors.append(f"corpus: {exc}")

    try:
        cases, read_errors = read_cases(golden_path)
    except (OSError, UnicodeError) as exc:
        return 0, [*errors, f"dataset: {exc}"]
    errors.extend(read_errors)

    ids, groups = {}, {}
    for line, case in cases:
        case_id = case.get("id")
        label = f"{case_id} (line {line})" if is_text(case_id) else f"line {line}"
        errors.extend(f"{label}: {error}" for error in case_errors(case, manifest, pages))
        if is_text(case_id):
            first_line = ids.setdefault(case_id, line)
            if first_line != line:
                errors.append(f"{label}: duplicate case ID, first seen on line {first_line}")
        intent, split = case.get("intent_group"), case.get("split")
        if is_text(intent) and split in SPLITS:
            first_split, first_label = groups.setdefault(intent, (split, label))
            if split != first_split:
                errors.append(f"{label}: intent group {intent!r} leaks across splits with {first_label}")
    return len(cases), errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=GOLDEN_PATH)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--corpus-dir", type=Path, default=CORPUS_DIR)
    args = parser.parse_args()
    count, errors = validate(args.dataset, args.manifest, args.corpus_dir)
    if errors:
        for error in errors:
            print(error, file=sys.stderr)
        return 1
    print(f"Validated {count} cases against the versioned PDF.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
