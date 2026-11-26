"""Map development evidence to the source ranges retained in chunks."""

import re
from bisect import bisect_right
from collections import defaultdict

from evals.metrics import evidence_id
from evals.validate import normalize_whitespace


def excerpt_ranges(source, excerpt):
    """Translate whitespace-normalized matches back to source character ranges."""
    words = list(re.finditer(r"\S+", source))
    starts = []
    offset = 0
    for word in words:
        starts.append(offset)
        offset += len(word[0]) + 1
    normalized = " ".join(word[0] for word in words)
    match = normalized.find(excerpt)
    while match != -1:
        last = match + len(excerpt) - 1
        left = bisect_right(starts, match) - 1
        right = bisect_right(starts, last) - 1
        yield words[left].start() + match - starts[left], words[right].start() + last - starts[right] + 1
        match = normalized.find(excerpt, match + 1)


def matching_chunks(start, end, chunks):
    for chunk in chunks:
        if chunk["source_start"] <= start and chunk["source_end"] >= end:
            return [chunk["chunk_id"]]
    # Every range is an exact slice of the same page stream. Only new coverage
    # advances the cursor, so overlaps count once and gaps cannot make a hit.
    cursor, index = start, 0
    contributing = []
    while cursor < end:
        best = None
        limit = cursor
        while index < len(chunks) and chunks[index]["source_start"] <= cursor:
            chunk = chunks[index]
            if chunk["source_end"] > limit:
                best, limit = chunk, chunk["source_end"]
            index += 1
        if best is None:
            return []
        contributing.append(best["chunk_id"])
        cursor = limit
    return contributing


def development_coverage(cases, pages, chunks, doc_id):
    sources = {page.number: page.source for page in pages}
    raw = {page.number: normalize_whitespace(page.raw_text) for page in pages}
    by_page = defaultdict(list)
    for chunk in sorted(chunks, key=lambda row: (row["page"], row["source_start"], row["page_position"])):
        page = chunk["page"]
        start, end = chunk["source_start"], chunk["source_end"]
        if (
            page not in sources
            or chunk["doc_id"] != doc_id
            or not 0 <= start < end <= len(sources[page])
            or chunk["source_text"] != sources[page][start:end]
        ):
            raise ValueError(f"invalid source range for chunk {chunk['chunk_id']}")
        by_page[page].append(chunk)

    results = []
    without_gold = []
    counts = {"single_chunk": 0, "adjacent_chunks": 0, "missing": 0}
    for case in cases:
        if case["split"] != "dev":
            continue
        if not case["evidence"]:
            without_gold.append(case["id"])
        for span in case["evidence"]:
            page = span["page"]
            excerpt = normalize_whitespace(span["excerpt"])
            if not excerpt:
                raise ValueError(f"{case['id']}: empty evidence excerpt")
            cause = "source_mismatch"
            match = []
            if span["doc_id"] == doc_id and page in sources:
                occurrences = list(excerpt_ranges(sources[page], excerpt))
                cause = "preprocessing" if excerpt in raw[page] else "extraction"
                if occurrences:
                    cause = "chunking"
                    matches = [matching_chunks(start, end, by_page[page]) for start, end in occurrences]
                    match = min((ids for ids in matches if ids), key=len, default=[])
            category = "single_chunk" if len(match) == 1 else "adjacent_chunks" if match else "missing"
            result = {
                "case_id": case["id"], "evidence_id": evidence_id(span),
                "page": page, "category": category, "chunk_ids": match,
            }
            if not match:
                result["missing_stage"] = cause
            counts[category] += 1
            results.append(result)
    return {"split": "dev", "counts": counts, "case_ids_without_gold": without_gold, "spans": results}
