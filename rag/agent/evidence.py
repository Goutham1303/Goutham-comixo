"""Bounded evidence preparation with exact source text and provenance intact."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from rag.agent.contracts import EVIDENCE_LIMIT
from rag.agent.errors import ChatError

if TYPE_CHECKING:
    from rag.retrieval.search import RankedChunk

# Candidate budget for the serialized evidence list, not total prompt tokens.
MAX_EVIDENCE_BYTES = 12000
MAX_FUSED_CANDIDATES = 20


def retrieval_error():
    return ChatError("invalid_retrieval_response", 502, "The retrieval provider returned an invalid response.")


def model_evidence(evidence: Mapping[str, RankedChunk]) -> list[dict]:
    # Preserve the original source text, including whitespace and qualifiers.
    # Backend metadata remains in RankedChunk and is used when constructing citations.
    return [
        {"id": key, "heading_path": hit.heading_path, "source_text": hit.source_text}
        for key, hit in evidence.items()
    ]


def evidence_bytes(evidence: Mapping[str, RankedChunk]) -> int:
    return len(json.dumps(model_evidence(evidence), ensure_ascii=False).encode("utf-8"))


@dataclass(frozen=True)
class PreparedEvidence:
    evidence: dict[str, RankedChunk]
    metrics: dict[str, int | bool]


def prepare_evidence(
    hits: Sequence[RankedChunk], nonce: str, *,
    limit: int = EVIDENCE_LIMIT, doc_id: str | None = None,
) -> PreparedEvidence:
    """Select at most the retrieved top-k unique, whole passages in rank order.

    Never truncate source text or headings to fit. Do not introduce lower-ranked
    replacements after the unique top-k window has been established.
    """
    if not 1 <= limit <= EVIDENCE_LIMIT or len(hits) > MAX_FUSED_CANDIDATES:
        raise retrieval_error()

    unique: dict[str, RankedChunk] = {}
    for hit in hits:
        if doc_id is not None and hit.doc_id != doc_id:
            raise retrieval_error()
        if not hit.chunk_id or not isinstance(hit.source_text, str):
            raise retrieval_error()
        previous = unique.get(hit.chunk_id)
        if previous is not None and (
            previous.doc_id != hit.doc_id or previous.source_text != hit.source_text
            or previous.source_filename != hit.source_filename
            or previous.pdf_sha256 != hit.pdf_sha256 or previous.page != hit.page
            or previous.heading_path != hit.heading_path or previous.source_url != hit.source_url
        ):
            # Duplicate IDs must not refer to conflicting provenance or text.
            raise retrieval_error()
        unique.setdefault(hit.chunk_id, hit)

    # Keep the per-turn nonce: a bare E1 could incorrectly accept a stale citation.
    candidates = {
        f"E{index}-1-{nonce}": hit
        for index, hit in enumerate(list(unique.values())[:limit], 1)
    }
    selected: dict[str, RankedChunk] = {}
    budget_drops = empty_drops = 0
    for key, hit in candidates.items():
        if not hit.source_text.strip():
            empty_drops += 1
            continue
        proposed = {**selected, key: hit}
        if evidence_bytes(proposed) > MAX_EVIDENCE_BYTES:
            budget_drops += 1
            continue
        selected = proposed

    metrics = {
        "evidence_retrieved_candidates": len(hits),
        "evidence_unique_candidates": len(unique),
        "evidence_duplicate_candidates": len(hits) - len(unique),
        "evidence_top_k_candidates": len(candidates),
        "evidence_selected_count": len(selected),
        "evidence_input_bytes": evidence_bytes(candidates),
        "evidence_selected_bytes": evidence_bytes(selected),
        "evidence_budget_drops": budget_drops,
        "evidence_empty_drops": empty_drops,
        "evidence_context_omitted": len(selected) < len(candidates),
    }
    return PreparedEvidence(selected, metrics)
