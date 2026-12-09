"""Extract Studio uploads into the shared source-preserving chunker."""

import hashlib
import re
from dataclasses import dataclass

from rag.ingestion.chunk import build_chunks, fingerprint
from rag.ingestion.parse import Block, Page, usable

MAX_BYTES = 12 * 1024 * 1024
MAX_PAGES = 100
MAX_TEXT = 350_000
ATX = re.compile(r" {0,3}(#{1,6})[ \t]+(.+)")
SETEXT = re.compile(r" {0,3}(=+|-+)[ \t]*")
FENCE = re.compile(r" {0,3}(`{3,}|~{3,})(.*)")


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


def markdown_blocks(text):
    lines = text.splitlines(keepends=True)
    blocks = []
    fence = None
    index = 0
    while index < len(lines):
        line = lines[index]
        content = line.rstrip("\r\n")
        marker = FENCE.fullmatch(content)
        if fence:
            if marker and marker[1].startswith(fence) and not marker[2].strip():
                fence = None
        elif marker:
            fence = marker[1]
        elif heading := ATX.fullmatch(content):
            title = re.sub(r"[ \t]+#+[ \t]*$", "", heading[2]).strip()
            if title:
                blocks.append(Block(line, len(heading[1]), heading=title))
                index += 1
                continue
        elif content.strip() and not content.startswith(("    ", "\t")) and index + 1 < len(lines):
            underline = SETEXT.fullmatch(lines[index + 1].rstrip("\r\n"))
            if underline:
                blocks.append(Block(line + lines[index + 1], 1 if underline[1][0] == "=" else 2,
                                    heading=content.strip()))
                index += 2
                continue
        blocks.append(Block(line))
        index += 1
    return tuple(blocks)


def extract_markdown(data, filename, document_id):
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("Save the Markdown document as UTF-8 and try again.") from exc
    if "\x00" in text:
        raise ValueError("Save the Markdown document as UTF-8 text and try again.")
    if len(text) > MAX_TEXT:
        raise ValueError("This Markdown file has too much text. Upload a shorter section.")
    if not usable(text):
        raise ValueError("No searchable text found in this Markdown document.")
    rows = chunks([Page(1, text, markdown_blocks(text), separator="")], data, filename, document_id, "markdown")
    for row in rows:
        row["page"] = None
        row["pdf_sha256"] = None
    return ExtractedDocument(tuple(rows), None)
