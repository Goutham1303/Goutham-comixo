"""Extract Studio uploads into the shared source-preserving chunker."""

import hashlib
from dataclasses import dataclass

from rag.ingestion.chunk import build_chunks, fingerprint
from rag.ingestion.markdown import markdown_page
from rag.ingestion.parse import Block, Page, usable

MAX_BYTES = 12 * 1024 * 1024
MAX_PAGES = 100
MAX_TEXT = 350_000


@dataclass(frozen=True)
class ExtractedDocument:
    rows: tuple[dict, ...]
    pages: int | None
    skipped: int = 0


def pipeline_fingerprint(kind):
    recipe = {"studio": 1} if kind == "pdf" else {"studio": 1, "format": kind}
    return fingerprint(recipe)


def chunks(pages, data, filename, document_id, kind):
    manifest = {
        "doc_id": str(document_id), "filename": filename,
        "sha256": hashlib.sha256(data).hexdigest(), "page_count": len(pages),
    }
    return build_chunks(pages, manifest, pipeline_fingerprint(kind))


def extract_pdf(data, filename, document_id):
    import pymupdf

    pages, physical_pages = [], []
    size = 0
    try:
        with pymupdf.open(stream=data, filetype="pdf") as pdf:
            if not pdf.is_pdf or pdf.is_repaired:
                raise ValueError("The PDF is damaged. Export a fresh copy and try again.")
            if pdf.needs_pass or not 1 <= len(pdf) <= MAX_PAGES:
                raise ValueError("Use an unlocked PDF with 1–100 pages.")
            page_count = len(pdf)
            for page in pdf:
                text = page.get_text(sort=True).strip()
                size += len(text)
                if size > MAX_TEXT:
                    raise ValueError("This PDF has too much text. Upload a shorter section.")
                if usable(text):
                    blocks = tuple(Block(block.strip()) for block in text.split("\n\n") if block.strip())
                    pages.append(Page(len(pages) + 1, text, blocks))
                    physical_pages.append(page.number + 1)
    except (pymupdf.FileDataError, RuntimeError) as exc:
        raise ValueError("Could not read this PDF.") from exc
    if not pages:
        raise ValueError("No searchable text found. Upload a text PDF or run OCR first.")
    rows = chunks(pages, data, filename, document_id, "pdf")
    for row in rows:
        row["page"] = physical_pages[row["page"] - 1]
    return ExtractedDocument(tuple(rows), page_count, page_count - len(pages))


def extract_markdown(data, filename, document_id):
    rows = chunks([markdown_page(data)], data, filename, document_id, "markdown")
    for row in rows:
        row["page"] = None
        row["pdf_sha256"] = None
    return ExtractedDocument(tuple(rows), None)
