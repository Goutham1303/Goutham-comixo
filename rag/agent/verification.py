"""Deterministic bounded draft and independent-verdict checks."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING

from rag.agent.contracts import Assessment, BoundedVerification, Draft
from rag.agent.errors import invalid_model

if TYPE_CHECKING:
    from rag.retrieval.search import RankedChunk


def local_draft_failure(
    assessment: Assessment, draft: Draft, evidence: Mapping[str, RankedChunk],
    nonce: str, restricted: Callable[[str], bool],
) -> str | None:
    """Return a safe reason code, or None. No model or network calls."""
    if (assessment.outcome not in {"answer", "partial_answer"}
            or not assessment.supported_facts or not draft.claims
            or bool(assessment.missing_details) != (assessment.outcome == "partial_answer")
            or assessment.clarification.strip()):
        return "inconsistent_draft"

    def current(key: str) -> bool:
        return key in evidence and key.endswith(f"-1-{nonce}")

    for fact in assessment.supported_facts:
        if not fact.evidence_ids or not all(current(key) for key in fact.evidence_ids):
            return "invalid_evidence_id"
    for claim in draft.claims:
        if not claim.sources:
            return "invalid_evidence_id"
        for support in claim.sources:
            if not current(support.evidence_id):
                return "invalid_evidence_id"
            # Same whitespace normalization as the legacy exact-quote check.
            quote = " ".join(support.quote.split())
            source = " ".join(evidence[support.evidence_id].source_text.split())
            if not quote or quote not in source:
                return "invalid_quotation"

    # Missing-detail labels can become public limitation text too.
    if any(restricted(text) for text in [
        *(fact.statement for fact in assessment.supported_facts),
        *(claim.text for claim in draft.claims),
        *assessment.missing_details,
    ]):
        return "restricted_content"
    return None


def verdict_failure(verdict: BoundedVerification, *, claims: int, facts: int, missing_details_count: int) -> str | None:
    """Reject malformed lists and every applicable negative verdict."""
    if len(verdict.supported) != claims or len(verdict.covered) != facts or claims < 1 or facts < 1:
        raise invalid_model("verify", "verification verdict count differs from draft or assessment")
    if not verdict.policy_compliant:
        return "policy_violation"
    if not all(verdict.supported):
        return "unsupported_claim"
    if not all(verdict.covered):
        return "uncovered_fact"
    # A verdict about missing labels has no object when the validated draft has none.
    if missing_details_count and not verdict.missing_parts_are_requests:
        return "invalid_missing_details"
    if not verdict.question_covered:
        return "incomplete_question_coverage"
    return None
