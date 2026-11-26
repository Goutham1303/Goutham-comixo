"""Build deterministic chunks with page-local source offsets and a hard token cap."""

import hashlib
import json
import re
from bisect import bisect_right
from dataclasses import dataclass
from functools import cache

from evals.validate import normalize_whitespace

DEFAULT_CAP = 400
ENCODING = "cl100k_base"


@cache
def tokenizer():
    from bpe_openai import get_encoding

    return get_encoding(ENCODING)


def count_tokens(text):
    return len(tokenizer().encode_ordinary(text))


def fingerprint(value):
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class Section:
    heading_path: tuple[str, ...]
    start: int
    ends: tuple[int, ...]
    columns: tuple[str, ...]


def sections(page):
    path = []
    start = 0
    ends = []
    columns = ()
    table = None
    has_body = False
    offset = 0
    for index, block in enumerate(page.blocks):
        if ends and (table != block.table or (block.level and has_body)):
            yield Section(tuple(text for _, text in path), start, tuple(ends), columns)
            start, ends, has_body = offset, [], False
        if block.level:
            while path and path[-1][0] >= block.level:
                path.pop()
            path.append((block.level, normalize_whitespace(block.heading or block.text)))
        elif block.text.strip():
            has_body = True
        table, columns = block.table, block.columns
        offset += len(block.text) + (len(page.separator) if index + 1 < len(page.blocks) else 0)
        ends.append(offset)
    if ends:
        yield Section(tuple(text for _, text in path), start, tuple(ends), columns)


def prefix(section, start, source, cap):
    table_context = []
    if section.columns:
        table_context.append("Columns: " + " | ".join(section.columns))
        index = bisect_right(section.ends, start)
        row_start = section.ends[index - 1] if index else section.start
        if start > row_start:
            column = source.count("\t", row_start, start)
            name = section.columns[column] if column < len(section.columns) else ""
            table_context.append(f"Starting column: {name or column + 1}")
    heading = " > ".join(section.heading_path)

    def render(title):
        parts = ([title] if title else []) + table_context
        return "\n".join(parts) + "\n\n" if parts else ""

    # Keep a source budget even when the full heading is unusually long. Its
    # original text stays in source_text and the full path stays in metadata.
    budget = cap - min(16, cap // 2)
    if heading and count_tokens(render(heading)) > budget:
        lo, hi = 1, len(heading)
        best = ""
        while lo <= hi:
            middle = (lo + hi) // 2
            clipped = heading[:middle].rstrip() + "…"
            if count_tokens(render(clipped)) <= budget:
                best, lo = clipped, middle + 1
            else:
                hi = middle - 1
        heading = best
    return render(heading)


def split_block(source, start, end, fits):
    """Find a fitting prefix and prefer a nearby sentence or word boundary."""
    lo, hi = start + 1, end - 1
    best = start
    while lo <= hi:
        middle = (lo + hi) // 2
        if fits(middle):
            best, lo = middle, middle + 1
        else:
            hi = middle - 1
    if best == start:
        raise ValueError("the heading or table context leaves no room for source text")
    minimum = (start + best) // 2
    for pattern in (r"(?<=[.!?;])\s+", r"\s+"):
        candidates = [start + match.end() for match in re.finditer(pattern, source[start:best])]
        for edge in reversed(candidates):
            if edge > minimum and fits(edge):
                return edge
    return best


def page_chunks(page, manifest, pipeline_fingerprint, cap):
    source = page.source
    position = 0
    for section in sections(page):
        start = section.start
        while start < section.ends[-1]:
            context = prefix(section, start, source, cap)

            def render(stop, start=start, context=context):
                return context + source[start:stop].strip(" \r\n")

            def fits(stop):
                return count_tokens(render(stop)) <= cap

            candidate = bisect_right(section.ends, start)
            end = start
            for edge in section.ends[candidate:]:
                if not fits(edge):
                    break
                end = edge
            if end == start:
                try:
                    end = split_block(source, start, section.ends[candidate], fits)
                except ValueError as exc:
                    raise ValueError(f"physical page {page.number}: {exc}") from exc
            if not source[start:end].strip() and end < section.ends[-1]:
                raise ValueError(f"physical page {page.number}: cap cannot fit a source unit with its context")

            position += 1
            text = render(end)
            yield {
                "chunk_id": fingerprint([
                    manifest["doc_id"], manifest["filename"], manifest["sha256"], pipeline_fingerprint,
                    page.number, start, end, text,
                ]),
                "doc_id": manifest["doc_id"],
                "source_filename": manifest["filename"],
                "pdf_sha256": manifest["sha256"],
                "pipeline_fingerprint": pipeline_fingerprint,
                "page": page.number,
                "page_position": position,
                "source_start": start,
                "source_end": end,
                "heading_path": list(section.heading_path),
                "source_text": source[start:end],
                "chunk_text": text,
                "token_count": count_tokens(text),
            }
            start = end


def build_chunks(pages, manifest, pipeline_fingerprint, cap=DEFAULT_CAP):
    if type(cap) is not int or cap < 1:
        raise ValueError("max tokens must be a positive integer")
    chunks = []
    seen = set()
    for number, page in enumerate(pages, 1):
        page_output = list(page_chunks(page, manifest, pipeline_fingerprint, cap))
        if page.number != number or not page_output:
            raise ValueError(f"missing or out-of-order physical page {number}")
        offset = 0
        for position, chunk in enumerate(page_output, 1):
            length = len(chunk["source_text"])
            if (
                chunk["chunk_id"] in seen
                or chunk["page"] != number
                or chunk["page_position"] != position
                or chunk["source_start"] != offset
                or chunk["source_end"] != offset + length
                or not chunk["source_text"].strip()
                or not 0 < chunk["token_count"] == count_tokens(chunk["chunk_text"]) <= cap
            ):
                raise ValueError(f"invalid chunk at physical page {number}, position {position}")
            seen.add(chunk["chunk_id"])
            offset += length
        if "".join(chunk["source_text"] for chunk in page_output) != page.source:
            raise ValueError(f"chunked text differs from the preprocessed source on physical page {number}")
        chunks.extend(page_output)
    if len(pages) != manifest["page_count"]:
        raise ValueError("chunked page count differs from the corpus manifest")
    return chunks
