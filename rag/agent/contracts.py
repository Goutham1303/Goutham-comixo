"""Public chat and private structured model contracts."""

from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

Outcome = Literal["answer", "partial_answer", "clarification", "insufficient_evidence"]
ScopeReason = Literal["outside_scope", "restricted_health", "restricted_financials"]
Question = Annotated[str, StringConstraints(min_length=1, max_length=2000, pattern=r"\S")]
ShortText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=220)]
ClaimText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=800)]
HISTORY_LIMIT = 8
HISTORY_MESSAGE_LIMIT = 2000
EVIDENCE_LIMIT = 5


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ChatRequest(StrictModel):
    question: Question
    thread_id: UUID | None = None


class Citation(StrictModel):
    doc_id: str
    source_filename: str
    pdf_sha256: str | None
    page: int | None = Field(ge=1)
    heading_path: tuple[str, ...]
    chunk_id: str
    source_url: str | None = None


class PresentedClaim(StrictModel):
    text: ClaimText
    citation_indices: list[Annotated[int, Field(ge=0)]] = Field(min_length=1, max_length=EVIDENCE_LIMIT)


class AnswerPresentation(StrictModel):
    message: str = ""
    claims: list[PresentedClaim] = Field(default_factory=list, max_length=8)
    limitations: list[str] = Field(default_factory=list, max_length=8)
    notices: list[str] = Field(default_factory=list, max_length=3)


class ChatResponse(StrictModel):
    request_id: UUID
    thread_id: UUID
    outcome: Outcome
    text: str
    citations: list[Citation]
    presentation: AnswerPresentation | None = None


class Message(StrictModel):
    role: Literal["user", "assistant"]
    content: Annotated[str, StringConstraints(min_length=1, max_length=HISTORY_MESSAGE_LIMIT)]


class Resolution(StrictModel):
    action: Literal["verbatim", "resolved", "clarification"]
    text: str = Field(max_length=2000)


class FlaggedPart(StrictModel):
    reason: ScopeReason
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]


class ScopeDecision(StrictModel):
    in_scope_question: str = Field(max_length=2000)
    outside_scope: bool
    restricted_financials: bool
    restricted_health: bool
    flagged_parts: list[FlaggedPart] = Field(max_length=16)


class ResolveScopeDecision(ScopeDecision):
    """Single pre-retrieval classification; no evidence or answer content."""

    action: Literal["retrieve", "clarification", "refuse"]
    # Empty for a standalone request; otherwise resolve all original asks.
    resolved_query: str = Field(max_length=2000)
    clarification: str = Field(max_length=300)


class Rewrite(StrictModel):
    query: str = Field(max_length=2000)


class SupportedFact(StrictModel):
    statement: ShortText
    evidence_ids: list[str] = Field(min_length=1, max_length=EVIDENCE_LIMIT)


class RequestedDetail(StrictModel):
    detail: ShortText
    status: Literal["answered", "missing"]


class Assessment(StrictModel):
    outcome: Outcome
    supported_facts: list[SupportedFact] = Field(max_length=8)
    requested_details: list[RequestedDetail] = Field(max_length=8)
    clarification: str = Field(max_length=300)

    @property
    def missing_details(self) -> list[str]:
        return [request.detail for request in self.requested_details if request.status == "missing"]


class Excerpt(StrictModel):
    evidence_id: str
    quote: ClaimText


class Claim(StrictModel):
    text: ClaimText
    sources: list[Excerpt] = Field(min_length=1, max_length=EVIDENCE_LIMIT)


class Draft(StrictModel):
    claims: list[Claim] = Field(min_length=1, max_length=8)


class AssessedDraft(StrictModel):
    assessment: Assessment
    draft: Draft | None


class GroundedFact(StrictModel):
    """One concise, answer-ready fact and its exact source quotations."""

    text: ShortText
    sources: list[Excerpt] = Field(min_length=1, max_length=EVIDENCE_LIMIT)


class BoundedAssessedDraft(StrictModel):
    """Call 2 fact bank: write each grounded statement once, then select it."""

    outcome: Outcome
    facts: list[GroundedFact] = Field(max_length=8)
    answer_order: list[Annotated[int, Field(ge=0)]] = Field(max_length=8)
    missing_details: list[ShortText] = Field(max_length=8)
    clarification: str = Field(max_length=300)


class Verification(StrictModel):
    # The graph checks exact lengths against the current draft and assessment.
    supported: list[bool]
    covered: list[bool]
    missing_parts_are_requests: bool


class BoundedVerification(Verification):
    """Independent verdict for the permitted question, not just the draft."""

    question_covered: bool
    policy_compliant: bool
