"""Expand the compact fact bank into the existing internal verifier contracts."""

from rag.agent.contracts import Assessment, BoundedAssessedDraft, Claim, Draft, RequestedDetail, SupportedFact
from rag.agent.errors import invalid_model


def unpack_bounded_assessment(response: BoundedAssessedDraft) -> tuple[Assessment, Draft | None]:
    """Preserve all assessed facts, even if the selected answer omits one.

    The model writes each statement with its citations once. Zero-based
    answer_order indices select those statements verbatim for publication.
    The verifier still receives all assessed facts and the full selected evidence.
    """
    bank = response.facts
    order = response.answer_order
    missing = list(dict.fromkeys(response.missing_details))
    clarification = response.clarification.strip()

    if len(set(order)) != len(order) or any(not 0 <= index < len(bank) for index in order):
        raise invalid_model("assess_generate", "invalid answer_order")

    if response.outcome == "answer":
        consistent = bool(bank and order and not missing and not clarification)
    elif response.outcome == "partial_answer":
        consistent = bool(bank and order and missing and not clarification)
    elif response.outcome == "insufficient_evidence":
        consistent = not (bank or order or clarification)
    else:
        consistent = bool(clarification and not (bank or order or missing))

    if not consistent:
        raise invalid_model("assess_generate", "inconsistent assessment and draft")

    facts = [SupportedFact(statement=fact.text, evidence_ids=list(dict.fromkeys(
        source.evidence_id for source in fact.sources
    ))) for fact in bank]
    claims = [Claim(text=bank[index].text, sources=bank[index].sources) for index in order]
    assessment = Assessment(
        outcome=response.outcome,
        supported_facts=facts,
        requested_details=[RequestedDetail(detail=detail, status="missing") for detail in missing],
        clarification=clarification,
    )
    return assessment, Draft(claims=claims) if claims else None
