import hashlib
import json

import pymupdf
import pytest

from evals.metrics import evidence_id
from rag.ingestion.__main__ import ingest, publish
from rag.ingestion.chunk import build_chunks, count_tokens
from rag.ingestion.coverage import development_coverage
from rag.ingestion.parse import (
    Block,
    Page,
    Tesseract,
    extract_pages,
    verified_pdf_bytes,
)


def manifest_for(page_count, pdf_bytes=b"fixture"):
    return {
        "schema_version": 1,
        "doc_id": "fixture",
        "filename": "fixture.pdf",
        "sha256": hashlib.sha256(pdf_bytes).hexdigest(),
        "page_count": page_count,
    }


def test_stable_order_distinct_occurrences_and_page_offsets():
    blocks = (Block("Pricing", 1), Block("Example cost: INR 20.\nTerms apply."))
    pages = [
        Page(1, "", blocks + blocks),
        Page(2, "", blocks),
    ]
    manifest = manifest_for(2)
    chunks = build_chunks(pages, manifest, "pipeline")
    assert chunks == build_chunks(pages, manifest, "pipeline")
    assert [(row["page"], row["page_position"]) for row in chunks] == [(1, 1), (1, 2), (2, 1)]
    assert len({row["chunk_text"] for row in chunks}) == 1
    assert len({row["chunk_id"] for row in chunks}) == 3
    assert chunks[0]["source_end"] == chunks[1]["source_start"]
    for page in pages:
        assert page.source == "".join(row["source_text"] for row in chunks if row["page"] == page.number)
    bumped = build_chunks(pages, manifest, "new-pipeline")
    assert [row["chunk_id"] for row in bumped] != [row["chunk_id"] for row in chunks]


def test_token_cap_includes_context_and_retains_oversized_text():
    title = "Important eligibility and cancellation conditions"
    paragraph = "தமிழ் " + ("𑀓" * 90) + " " + "Policy clause applies to prepaid orders. " * 90
    page = Page(1, "", (Block(title, 1), Block(paragraph)))
    chunks = build_chunks([page], manifest_for(1), "pipeline", cap=75)
    assert len(chunks) > 2
    assert all(row["chunk_text"].startswith(title + "\n\n") for row in chunks)
    assert all(0 < row["token_count"] == count_tokens(row["chunk_text"]) <= 75 for row in chunks)
    assert any(row["token_count"] > count_tokens(row["source_text"]) for row in chunks[1:])
    assert "".join(row["source_text"] for row in chunks) == page.source


def test_oversized_heading_leaves_room_for_its_source_and_body():
    heading = "Extensive source heading " * 35
    page = Page(1, "", (Block(heading, 1), Block("Short policy body.")))
    chunks = build_chunks([page], manifest_for(1), "pipeline", cap=35)
    assert all(row["token_count"] <= 35 for row in chunks)
    assert chunks[-1]["heading_path"] == [heading.strip()]
    assert "".join(row["source_text"] for row in chunks) == page.source


def test_dev_evidence_across_boundary_overlap_and_gap():
    blocks = (Block("First segment ends with amber"), Block("cobalt and then words outside the excerpt."))
    page = Page(1, "First segment ends with amber cobalt and then words outside the excerpt.", blocks)
    manifest = manifest_for(1)
    chunks = build_chunks([page], manifest, "pipeline", cap=10)
    span = {"doc_id": "fixture", "page": 1, "excerpt": "ends with amber cobalt and"}
    dev_case = {"id": "crossing", "split": "dev", "evidence": [span]}
    held_out = {"id": "withheld", "split": "held_out", "evidence": [span]}
    assert len(chunks) == 2
    left, right = chunks
    assert span["excerpt"] not in left["source_text"] and span["excerpt"] not in right["source_text"]
    for start_offset in (right["source_start"], right["source_start"] - 3):
        right_variant = {**right, "source_start": start_offset, "source_text": page.source[start_offset:]}
        report = development_coverage([dev_case, held_out], [page], [left, right_variant], "fixture")
        assert report["counts"] == {"single_chunk": 0, "adjacent_chunks": 1, "missing": 0}
        assert report["spans"] == [{
            "case_id": "crossing", "evidence_id": evidence_id(span), "page": 1,
            "category": "adjacent_chunks", "chunk_ids": [left["chunk_id"], right["chunk_id"]],
        }]
    assert development_coverage([dev_case], [page], [left], "fixture")["spans"][0]["missing_stage"] == "chunking"


def test_coverage_uses_physical_page_and_source_text():
    pages = [
        Page(1, "Removed text. Kept text.", (Block("Kept text."),)),
        Page(2, "Wrong page.", (Block("Wrong page."),)),
    ]
    chunks = build_chunks(pages, manifest_for(2), "pipeline")
    chunks[0]["chunk_text"] = "Injected heading. Kept text."
    case = {
        "id": "case", "split": "dev",
        "evidence": [
            {"doc_id": "fixture", "page": 1, "excerpt": text}
            for text in ("Removed text.", "Injected heading.", "Wrong page.", "Kept text.")
        ],
    }
    spans = development_coverage([case], pages, chunks, "fixture")["spans"]
    assert [result.get("missing_stage") for result in spans] == ["preprocessing", "extraction", "extraction", None]
    assert spans[3]["category"] == "single_chunk"


def make_text_and_scan():
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((55, 65), "Native text remains readable.")
        page.insert_text((55, 280), "Repeated substantive text.")
        page.insert_text((55, 380), "Repeated substantive text.")
        image, bounds = page.get_pixmap(), page.rect
        pdf.new_page().insert_image(bounds, pixmap=image)
        return pdf.tobytes()


def test_manifest_mismatches(tmp_path):
    data = make_text_and_scan()
    manifest = manifest_for(2, data)
    (tmp_path / manifest["filename"]).write_bytes(data)
    assert verified_pdf_bytes(manifest, tmp_path) == data
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verified_pdf_bytes(manifest_for(2, b"other"), tmp_path)
    with pytest.raises(ValueError, match="physical page count mismatch"):
        extract_pages(data, 1, Tesseract())


def test_selective_ocr_and_failed_rerun_preserve_output(tmp_path, monkeypatch):
    data = make_text_and_scan()
    manifest_path = tmp_path / "corpus.json"
    dataset_path = tmp_path / "golden.jsonl"
    output = tmp_path / "output"
    manifest = manifest_for(2, data)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    (tmp_path / manifest["filename"]).write_bytes(data)
    dataset_path.write_text(
        json.dumps({"id": "case", "split": "dev", "evidence": []}), encoding="utf-8",
    )
    read_pages = []

    def fixture_ocr(self, page):
        read_pages.append(page.number + 1)
        return "Scanned text recovered by the OCR fixture."

    monkeypatch.setattr(Tesseract, "read", fixture_ocr)
    run, report = ingest(manifest_path, tmp_path, dataset_path, output, 400, Tesseract())
    assert read_pages == report["ocr_pages"] == [2]
    chunks = (run / "chunks.jsonl").read_bytes()
    pointer = (output / "current.json").read_bytes()
    assert chunks.count(b"Repeated substantive text.") >= 2
    assert b"Scanned text recovered" in chunks

    def unavailable_ocr(self, page):
        raise FileNotFoundError("tesseract unavailable")

    monkeypatch.setattr(Tesseract, "read", unavailable_ocr)
    with pytest.raises(ValueError, match=r"physical page 2: OCR required.*tesseract unavailable"):
        ingest(manifest_path, tmp_path, dataset_path, output, 400, Tesseract())
    assert (output / "current.json").read_bytes() == pointer
    assert (run / "chunks.jsonl").read_bytes() == chunks
    monkeypatch.setattr(Tesseract, "read", lambda self, page: " \ufffd \ufffd \n")
    with pytest.raises(ValueError, match="physical page 2: OCR required.*no usable page text"):
        ingest(manifest_path, tmp_path, dataset_path, output, 400, Tesseract())


def test_failed_pointer_replacement_preserves_active_run(tmp_path, monkeypatch):
    output = tmp_path / "output"
    run = publish(output, {"chunks.jsonl": b"original\n"})
    pointer = (output / "current.json").read_bytes()

    def fail_replace(source, target):
        raise PermissionError("simulated write failure")

    monkeypatch.setattr("rag.ingestion.__main__.os.replace", fail_replace)
    with pytest.raises(PermissionError, match="simulated write failure"):
        publish(output, {"chunks.jsonl": b"new\n"})
    assert (output / "current.json").read_bytes() == pointer
    assert (run / "chunks.jsonl").read_bytes() == b"original\n"


def test_extracted_table_retains_headers_in_continuations():
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        for y in range(90, 291, 20):
            page.draw_line((65, y), (365, y))
        for x in (65, 260, 365):
            page.draw_line((x, 90), (x, 290))
        for index in range(10):
            page.insert_text((75, 105 + 20 * index), "Dish" if not index else f"Meal category {index}")
            page.insert_text((270, 105 + 20 * index), "Advertised price" if not index else f"INR {90 + index}")
        data = pdf.tobytes()
    extracted = extract_pages(data, 1, Tesseract())
    chunks = build_chunks(extracted, manifest_for(1, data), "pipeline", cap=34)
    assert len(chunks) > 2
    assert all(row["chunk_text"].startswith("Columns: Dish | Advertised price") for row in chunks)
    assert all("Columns:" not in row["source_text"] for row in chunks)
    assert "Meal category 9\tINR 99" in "".join(row["source_text"] for row in chunks)
