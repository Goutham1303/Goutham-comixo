"""Translate the bounded wire response into the existing verifier contracts."""

from rag.agent.contracts import Assessment, BoundedAssessedDraft, Draft, RequestedDetail
from rag.agent.errors import invalid_model


def unpack_bounded_assessment(response: BoundedAssessedDraft) -> tuple[Assessment, Draft | None]:
    """Check outcome invariants without inferring assessment facts from the draft.

    Keep independent facts for downstream coverage verification. Only missing
    labels are carried on the wire; the old internal assessment still supports
    requested_details for the legacy path.
    """
    facts = response.supported_facts
    claims = response.claims
    missing = list(dict.fromkeys(response.missing_details))
    clarification = response.clarification.strip()

    if response.outcome == "answer":
        consistent = bool(facts and claims and not missing and not clarification)
    elif response.outcome == "partial_answer":
        consistent = bool(facts and claims and missing and not clarification)
    elif response.outcome == "insufficient_evidence":
        consistent = not (facts or claims or clarification)
    else:
        consistent = bool(clarification and not (facts or claims or missing))

    if not consistent:
        raise invalid_model("assess_generate", "inconsistent assessment and draft")

    assessment = Assessment(
        outcome=response.outcome,
        supported_facts=facts,
        requested_details=[RequestedDetail(detail=detail, status="missing") for detail in missing],
        clarification=clarification,
    )
    return assessment, Draft(claims=claims) if claims else None
