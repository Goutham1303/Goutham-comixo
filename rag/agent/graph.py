"""Bounded, turn-local LangGraph workflow for Cookr answers."""

import re
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import cache
from time import monotonic, perf_counter, time_ns
from typing import Any, NotRequired, Protocol, TypedDict, TypeVar, cast
from pydantic import BaseModel
from uuid import UUID, uuid4

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langsmith import tracing_context

from evals.validate import normalize_whitespace
from rag.agent import prompts
from rag.agent.assessment import unpack_bounded_assessment
from rag.agent.contracts import (
    EVIDENCE_LIMIT,
    HISTORY_LIMIT,
    AnswerPresentation,
    AssessedDraft,
    BoundedAssessedDraft,
    BoundedVerification,
    Assessment,
    ChatResponse,
    Citation,
    Draft,
    Message,
    PresentedClaim,
    Resolution,
    ResolveScopeDecision,
    Rewrite,
    FlaggedPart,
    ScopeDecision,
    ScopeReason,
    SupportedFact,
    Verification,
)
from rag.agent.context import prepare_context
from rag.agent.errors import ChatError, deadline_error, invalid_model
from rag.agent.evidence import MAX_EVIDENCE_BYTES, evidence_bytes, model_evidence, prepare_evidence
from rag.agent.execution import ExecutionBudget
from rag.agent.resolution import cookr_availability_followup, cookr_clarification_hint
from rag.agent.sufficiency import static_evidence_limit, static_limit_message
from rag.agent.verification import local_draft_failure, verdict_failure
from rag.indexing.providers import PROVIDER_GUARD
from rag.retrieval.search import RankedChunk
from rag.storage.sites import source_url

ABSTAIN = "The Cookr reference does not provide enough verified information to answer this request."
OUTSIDE_SCOPE = "This assistant can help with questions about the selected company and its services."
DOCUMENT_OUTSIDE_SCOPE = "This assistant can help with questions about the selected document."
RESTRICTED_FINANCIALS = "Corporate financial figures are outside the scope of this service."
RESTRICTED_HEALTH = (
    "For advice about whether a food or supplement is suitable for a health condition, "
    "please speak with your doctor or a registered dietitian."
)
MEDICAL_CONDITION = re.compile(
    r"\b(?:cancers?|diabet(?:es|ic|ics)|prediabet(?:es|ic)|hypertension|"
    r"high blood pressure|kidney disease|celiac disease|food allerg(?:y|ies)|"
    r"chemotherapy|pregnan(?:cy|t))\b",
    re.IGNORECASE,
)
MEDICAL_SUITABILITY = re.compile(
    r"\b(?:safe|suitable|okay|ok|should|good for|recommend\w*|help\w*|"
    r"what (?:can|could) (?:i|we) eat|can (?:i|we|they) (?:eat|drink|take)|"
    r"treat\w*|cur(?:e|es|ing)|prevent\w*|revers(?:e|es|ing))\b",
    re.IGNORECASE,
)
HEALTH_EFFECT = re.compile(
    r"\b(?:health benefits?|health claims?|medical advice|"
    r"(?:boost\w*|strengthen\w*) (?:your |the )?(?:immunity|immune system)|"
    r"(?:lower\w*|reduc\w*|control\w*) (?:your |my |the )?(?:blood sugar|blood pressure)|"
    r"(?:treat\w*|cur(?:e|es|ing)|prevent\w*) (?:a |the )?(?:disease|illness|symptoms?))\b",
    re.IGNORECASE,
)
PERSONAL_SUITABILITY = re.compile(
    r"\b(?:safe|suitable|okay|ok|good)\s+for\s+(?:me|us)\b"
    r"|\b(?:can|could|should)\s+(?:i|we)\s+(?:eat|drink|take|have|consume)\b",
    re.IGNORECASE,
)


PERSONAL_SUITABILITY = re.compile(
    r"\b(?:safe|suitable|okay|ok|good)\s+for\s+(?:me|us)\b"
    r"|\b(?:can|could|should)\s+(?:i|we)\s+(?:eat|drink|take|have|consume)\b",
    re.IGNORECASE,
)


def has_restricted_health(text: str) -> bool:
    return bool(
        HEALTH_EFFECT.search(text)
        or (MEDICAL_CONDITION.search(text) and MEDICAL_SUITABILITY.search(text))
    )


COVERAGE_FAILURE = "All draft claims were supported, but the draft omitted at least one supported assessment fact."
FINANCIAL_TERMS = r"(?:revenues?|turnover|profits?|net income|valuation|funding|financial performance)"
PERIOD_REVENUE = r"\b(?:annual|yearly)\s+revenues?\b"
WORKER = r"(?:drivers?|riders?|workers?|couriers?|(?:delivery|service)\s+partners?)"
WORKER_REVENUE = re.compile(
    rf"\b{WORKER}(?:['’]s?)?\s+{PERIOD_REVENUE}"
    rf"|{PERIOD_REVENUE}\s+(?:(?:of|for|do|does|can)\s+)(?:(?:the|an?)\s+)?{WORKER}\b",
    re.IGNORECASE,
)
ANNUAL_REVENUE = re.compile(PERIOD_REVENUE, re.IGNORECASE)


@cache
def corporate_financials(company_name=None):
    subjects = ["company"]
    if company_name:
        subjects.append(re.escape(company_name))
    company = "|".join(subjects)
    return re.compile(
        rf"(?:\b(?:(?:{company})(?:['’]s)?|corporate)\s+"
        rf"(?:(?:annual|yearly|total|gross|net|operating|reported|estimated|company)\s+){{0,3}}{FINANCIAL_TERMS}\b"
        rf"|\b{FINANCIAL_TERMS}\s+(?:of|for)\s+(?:the\s+)?(?:{company})(?!\w))",
        re.IGNORECASE,
    )


def has_restricted_financials(text, company_name):
    return bool(
        corporate_financials(company_name).search(text)
        or ANNUAL_REVENUE.search(WORKER_REVENUE.sub(" ", text))
    )

ModelResponse = TypeVar("ModelResponse", bound=BaseModel)


class ChatModel(Protocol):
    def ask(
        self,
        stage: str,
        instruction: str,
        schema: type[ModelResponse],
        data: dict[str, Any],
        turn: "Turn",
        /,
    ) -> ModelResponse: ...


class TraceObservations(Protocol):
    def start_call(self, index: int, metadata: dict, /) -> None: ...
    def finish_call(self, end_time: int, /) -> None: ...
    def start_retrieval(self) -> Any: ...
    def finish_retrieval(self, retrieval: Any, content: Any, /) -> None: ...

@dataclass
class Turn:
    model: ChatModel
    retriever: object
    request_id: UUID
    thread_id: UUID
    deadline: float
    failed_stage: str | None = None
    timings: dict[str, list[float]] = field(default_factory=dict)
    calls: list[dict] = field(default_factory=list)
    resolution: str | None = None
    resolution_reason: str | None = None
    evidence_nonce: str = field(default_factory=lambda: uuid4().hex[:12])
    local_diagnostic: dict | None = field(default=None, repr=False)

    enforce_scope: bool = False
    company_name: str | None = None
    debug_calls: dict | None = field(default=None, repr=False)
    debug_retrievals: list = field(default_factory=list, repr=False)

    trace_observations: TraceObservations | None = field(default=None, repr=False)
    on_stage: Callable[[str], None] | None = field(default=None, repr=False)
    scope_reasons: tuple[ScopeReason, ...] = ()
    flagged_parts: tuple[FlaggedPart, ...] = ()
    execution: ExecutionBudget = field(default_factory=ExecutionBudget)
    context_metrics: dict[str, int | bool] | None = field(default=None, repr=False)
    evidence_metrics: dict[str, int | bool] | None = field(default=None, repr=False)
    assessment_metrics: dict[str, int | str] | None = field(default=None, repr=False)
    retrieval_observer: Callable[[tuple[str, ...], tuple[str, ...]], None] | None = field(default=None, repr=False)
    bounded_retrieval_started: bool = False
    bounded_local_valid: bool = False
    bounded_verified: bool = False
    verification_metrics: dict[str, int | bool | str] | None = field(default=None, repr=False)

    def record_call(self, metadata):
        index = len(self.calls)
        self.calls.append(metadata)
        if self.trace_observations is not None:
            self.trace_observations.start_call(index, metadata)

    def guard(self):
        remaining = self.deadline - monotonic()
        if remaining <= 0:
            raise deadline_error()
        return min(remaining, getattr(self.model, "timeout", remaining))

    def ask(self, stage, instruction, schema, data):
        self.guard()
        self.execution.start_call(stage)
        rules = (prompts.REFERENCE_RULES if self.execution.bounded
                 else prompts.UPLOAD_RULES if self.uploaded_document else prompts.RULES)
        if self.scope_enabled and stage in {
            "assess", "assess_generate", "rewrite", "generate", "verify"
        }:
            instruction += prompts.SCOPE_EVIDENCE
        instruction = rules + instruction
        first = len(self.calls)
        output = None
        try:
            result = self.model.ask(stage, instruction, schema, data, self)
            if self.debug_calls is not None:
                output = result.model_dump(mode="json")
            return result
        except ChatError as exc:
            output = {"error_code": exc.code}
            raise
        finally:
            if self.trace_observations is not None:
                self.trace_observations.finish_call(time_ns())
            if self.debug_calls is not None:
                for index in range(first, len(self.calls)):
                    debug = self.debug_calls.setdefault(index, {})
                    debug["input"] = {"instruction": instruction, "data": data, "schema": schema.__name__}
                    if index == len(self.calls) - 1:
                        debug["output"] = output

    @property
    def uploaded_document(self):
        return getattr(self.retriever, "doc_id", None) is not None

    @property
    def scope_enabled(self):
        return self.execution.bounded or self.enforce_scope or self.uploaded_document

    @property
    def scoped_company(self):
        return self.company_name or (None if self.uploaded_document else "Cookr")

    @property
    def minimum_attempt_seconds(self):
        return getattr(self.model, "minimum_timeout_seconds", 0)

    @property
    def partial_answer_reserve(self):
        minimum = self.minimum_attempt_seconds
        if not minimum:
            return 0
        timeout = getattr(self.model, "timeout", minimum)
        return 2 * max(timeout, minimum)

    def can_finish_partial(self):
        remaining = self.deadline - monotonic()
        return remaining > 0 and remaining >= 2 * self.minimum_attempt_seconds

    @contextmanager
    def reserve_partial_answer_time(self):
        deadline = self.deadline
        self.deadline -= self.partial_answer_reserve
        try:
            yield
        finally:
            self.deadline = deadline


class State(TypedDict, total=False):
    question: str
    original_question: str
    history: list[Message]
    history_omitted: bool
    query: str
    rewritten: bool
    repair: bool
    combined_answer: bool
    skip_partial_rewrite: bool
    evidence: dict[str, RankedChunk]
    assessment: Assessment
    clarification: str
    static_evidence_limit: str
    draft: Draft
    valid: bool
    local_valid: bool
    validation_error: str
    uncovered_parts: list[SupportedFact]
    previous: tuple[Assessment, dict[str, RankedChunk]] | None
    skip_reassessment: bool
    scope: ScopeDecision
    result: ChatResponse


# StateGraph merges partial node updates, so State must remain total=False.
# These narrow views describe the keys supplied by preceding nodes. Casts
# document those graph invariants without changing runtime access or defaults.
class _InputState(TypedDict):
    question: str
    history: list[Message]


class _PreparedInputState(_InputState):
    original_question: str
    history_omitted: bool


class _QueryState(TypedDict):
    query: str


class _EvidenceState(TypedDict):
    question: str
    evidence: dict[str, RankedChunk]


class _DraftState(_EvidenceState):
    assessment: Assessment
    draft: Draft


class _AssessmentUpdate(TypedDict):
    assessment: Assessment
    clarification: NotRequired[str]


class _HybridRetriever(Protocol):
    def hybrid(self, question: str, /, *, fusion: str) -> list[RankedChunk]: ...


def question_text(value):
    value = value.strip()
    if value.count("?") != 1 or not value.endswith("?") or not 5 <= len(value) <= 300:
        raise invalid_model()
    return value


def prepare_input(state: State, turn: Turn) -> State:
    """Entry node for the bounded graph, not the legacy route."""
    inputs = cast(_InputState, state)
    prepared = prepare_context(inputs["question"], inputs["history"])
    turn.context_metrics = prepared.metrics()
    return {
        "original_question": prepared.original_question,
        "question": prepared.question,
        "history": list(prepared.history),
        "history_omitted": prepared.history_omitted,
    }


def resolve(state, turn):
    if not state["history"]:
        turn.resolution = "verbatim"
        return {"query": state["question"]}
    decision = turn.ask("resolve", prompts.RESOLVE, Resolution, {
        "question": state["question"],
        "history": [item.model_dump() for item in state["history"]],
    })
    turn.resolution = decision.action
    if decision.action == "clarification":
        if turn.scope_enabled and has_restricted_health(state["question"]):
            return {"query": state["question"]}
        return {"clarification": question_text(decision.text)}
    query = state["question"]
    if decision.action == "resolved":
        query = decision.text.strip()
        if not query:
            raise invalid_model("resolve", "empty resolved question")
    return {"query": query}


def scope_context(turn):
    data = {"company_name": turn.scoped_company}
    if turn.uploaded_document:
        rows = getattr(turn.retriever, "chunks", {}).values()
        first_row = next(iter(rows), {})
        headings = dict.fromkeys(
            heading[:120] for row in rows for heading in row["heading_path"]
        )
        data["document"] = {
            "filename": first_row.get("source_filename"),
            "headings": list(headings)[:12],
        }
    return data


def scope(state, turn):
    if not turn.scope_enabled:
        return {}
    company = turn.scoped_company
    data = {"company_name": company, "question": state["question"], "resolved_query": state["query"]}
    data.update(scope_context(turn))
    decision = turn.ask("scope", prompts.SCOPE, ScopeDecision, data)
    question = decision.in_scope_question.strip()
    classifier_kept_ask = bool(question)
    if has_restricted_financials(question, company):
        # Fail closed if classification left an explicitly restricted ask in the query.
        decision = decision.model_copy(update={"restricted_financials": True, "in_scope_question": ""})
        question = ""
    unsafe_health_query = has_restricted_health(question)
    health_restricted = (
        decision.restricted_health
        or has_restricted_health(state["question"])
        or has_restricted_health(state["query"])
        or unsafe_health_query
    )
    if unsafe_health_query or (
        health_restricted and PERSONAL_SUITABILITY.search(question)
    ):
        question = ""
    decision = decision.model_copy(update={
        "in_scope_question": question,
        "restricted_health": health_restricted,
    })
    if not question and not (
        decision.outside_scope or decision.restricted_financials or decision.restricted_health
    ):
        raise invalid_model("scope", "no policy decision")
    record_scope(turn, decision, state["question"], classifier_kept_ask)
    return {"scope": decision, "question": question, "query": question}


def record_scope(turn, decision, original, classifier_kept_ask, *, allowed_query=""):
    """Keep only deduplicated exact excerpts from the original user question."""
    turn.scope_reasons = tuple(
        reason
        for reason, flagged in (
            ("outside_scope", decision.outside_scope),
            ("restricted_health", decision.restricted_health),
            ("restricted_financials", decision.restricted_financials),
        )
        if flagged
    )
    original = original.strip()
    seen = set()
    parts = []
    for part in decision.flagged_parts:
        key = (part.reason, part.text)
        if part.reason not in turn.scope_reasons or part.text not in original or key in seen:
            continue
        if classifier_kept_ask and (part.text == original or (allowed_query and part.text in allowed_query)):
            continue
        parts.append(part)
        seen.add(key)
    turn.flagged_parts = tuple(parts)


SAFE_CLARIFICATION = "Which product, service or document detail are you asking about?"


def safe_bounded_clarification(text: str, turn: Turn) -> str:
    safe = question_text(text)
    if (has_restricted_health(safe) or has_restricted_financials(safe, turn.scoped_company)
            or MEDICAL_CONDITION.search(safe) or PERSONAL_SUITABILITY.search(safe)
            or re.search(r"\b(?:diagnos\w*|medications?|symptoms?|medical history|health conditions?)\b", safe, re.I)
            or "restricted_health" in turn.scope_reasons or "restricted_financials" in turn.scope_reasons):
        return SAFE_CLARIFICATION
    return safe


def validate_resolve_scope(
    state: State, turn: Turn, decision: ResolveScopeDecision, *, prepared_followup: str | None = None,
) -> State:
    """Validate routing locally and fail closed on explicit policy conflicts."""
    original = cast(_PreparedInputState, state)["original_question"]
    company = turn.scoped_company
    resolved = decision.resolved_query.strip()
    allowed = decision.in_scope_question.strip()
    clarification = decision.clarification.strip()

    # Structural contradictions are technical failures, not evidence outcomes.
    routing_failure = None
    if decision.action == "retrieve":
        if not allowed:
            routing_failure = "retrieve_missing_query"
        elif clarification:
            routing_failure = "retrieve_has_clarification"
    elif decision.action == "clarification":
        if allowed:
            routing_failure = "clarification_has_query"
        elif not clarification:
            routing_failure = "clarification_missing_text"
    elif decision.action == "refuse" and (allowed or clarification):
        routing_failure = "refuse_has_route_content"
    if routing_failure is not None:
        turn.resolution_reason = routing_failure
        raise invalid_model("resolve_scope", "inconsistent routing fields")

    checked_queries = (original, resolved, allowed, prepared_followup or "")
    local_health = any(has_restricted_health(text) for text in checked_queries)
    local_financials = any(has_restricted_financials(text, company) for text in checked_queries)
    health = decision.restricted_health or local_health
    financials = decision.restricted_financials or local_financials
    has_flags = health or financials or decision.outside_scope
    # When the classifier missed a restriction, do not trust its rewritten ask.
    # A flagged decision must not pass the full request or a known flagged
    # excerpt through as the permitted retrieval query.
    unsafe_allowed = (
        has_restricted_health(allowed)
        or has_restricted_financials(allowed, company)
        or (health and PERSONAL_SUITABILITY.search(allowed))
        or (local_health and not decision.restricted_health)
        or (local_financials and not decision.restricted_financials)
        or (has_flags and allowed and allowed in (original.strip(), resolved))
        or any(
            part.text in original and part.text in allowed and (
                (part.reason == "restricted_health" and health)
                or (part.reason == "restricted_financials" and financials)
                or (part.reason == "outside_scope" and decision.outside_scope)
            )
            for part in decision.flagged_parts
        )
    )
    if unsafe_allowed:
        allowed = ""

    scoped = ScopeDecision(
        in_scope_question=allowed,
        outside_scope=decision.outside_scope,
        restricted_health=health,
        restricted_financials=financials,
        flagged_parts=decision.flagged_parts,
    )
    record_scope(turn, scoped, original, bool(decision.in_scope_question), allowed_query=allowed)

    if decision.action == "clarification":
        # If there is a restricted ask, do not echo it or solicit more sensitive
        # details. The fixed notice in finish() is the only public response.
        if has_flags:
            turn.resolution = "restricted"
            return {"scope": scoped, "question": "", "query": ""}
        try:
            safe = safe_bounded_clarification(clarification, turn)
        except ChatError:
            turn.resolution_reason = "invalid_clarification_format"
            raise
        # A clear, standalone personal slot-status question cannot be answered
        # by obtaining more personal details. Only this narrow static limit
        # can replace an otherwise valid, unflagged clarification.
        if not resolved and not state.get("history") and not state.get("history_omitted"):
            reason = static_evidence_limit(original)
            if reason == "personal_live_slot_unavailable":
                turn.resolution = "verbatim"
                turn.resolution_reason = "static_source_limit_no_clarification"
                turn.assessment_metrics = {
                    "assessment_outcome": "insufficient_evidence",
                    "assessment_status": "skipped_static_source_limit",
                    "assessment_reason": reason,
                }
                return {"scope": scoped, "question": original, "query": "",
                        "static_evidence_limit": reason}
        turn.resolution = "clarification"
        # Scope must be absent so finish() returns clarification, not refusal.
        return {"question": "", "query": "", "clarification": safe}

    if not allowed:
        if not has_flags:
            turn.resolution_reason = "missing_policy_decision"
            raise invalid_model("resolve_scope", "no policy decision")
        turn.resolution = "restricted"
        return {"scope": scoped, "question": "", "query": ""}

    # Scope and local restrictions take precedence. A narrow, company-owned
    # ambiguity safeguard may only stop a permitted retrieval, never enable one.
    if not has_flags:
        hint = cookr_clarification_hint(original, state.get("history", ()), company_name=company)
        if hint is not None:
            turn.resolution = "clarification"
            turn.resolution_reason = hint.reason
            return {"question": "", "query": "", "clarification": safe_bounded_clarification(hint.question, turn)}

        # No scope filtering or reference resolution is needed for a standalone
        # request. Retain the actual user question instead of a model paraphrase.
        if prepared_followup:
            # Only a permitted, unflagged retrieve decision can use this user-
            # supplied context. A role choice never overrides a refusal.
            allowed = prepared_followup
            scoped = scoped.model_copy(update={"in_scope_question": allowed})
            resolved = prepared_followup
            turn.resolution_reason = "availability_role_selected"
        elif not state.get("history"):
            allowed = original.strip()
            scoped = scoped.model_copy(update={"in_scope_question": allowed})
            resolved = ""
            turn.resolution_reason = "original_question_preserved"

    turn.resolution = "resolved" if resolved else "verbatim"
    # A static corpus cannot establish live status. Only stop an unflagged,
    # narrowly recognized single ask if BOTH original and permitted query agree.
    # Mixed or rewritten-away user requests must remain eligible for assessment.
    reason = static_evidence_limit(original) if not has_flags else None
    if reason and static_evidence_limit(allowed) == reason:
        turn.assessment_metrics = {
            "assessment_outcome": "insufficient_evidence",
            "assessment_status": "skipped_static_source_limit",
            "assessment_reason": reason,
        }
        return {"scope": scoped, "question": allowed, "query": allowed,
                "static_evidence_limit": reason}
    return {"scope": scoped, "question": allowed, "query": allowed}


def resolve_scope(state: State, turn: Turn) -> State:
    """Call 1 of the bounded graph; consume prepared history only here."""
    inputs = cast(_PreparedInputState, state)
    prepared_followup = cookr_availability_followup(
        inputs["question"], inputs["history"], company_name=turn.scoped_company,
    )
    data = {
        **scope_context(turn),
        "question": inputs["question"],
        "history": [message.model_dump() for message in inputs["history"]],
        "history_omitted": inputs["history_omitted"],
    }
    if prepared_followup:
        data["prepared_followup_question"] = prepared_followup
    decision = turn.ask("resolve_scope", prompts.RESOLVE_SCOPE, ResolveScopeDecision, data)
    try:
        return validate_resolve_scope(state, turn, decision, prepared_followup=prepared_followup)
    except ChatError as exc:
        if exc.code == "invalid_model_response" and turn.calls and turn.calls[-1]["stage"] == "resolve_scope":
            turn.calls[-1]["structured_failure_kind"] = "contract_invariant"
        raise


def after_resolve_scope(state: State) -> str:
    """Only validated allowed queries can enter retrieval."""
    scope = state.get("scope")
    return "retrieve" if (
        scope is not None and scope.in_scope_question
        and state.get("query") == scope.in_scope_question
        and state.get("question") == scope.in_scope_question
        and not state.get("clarification")
        and not state.get("static_evidence_limit")
    ) else "finish"


def bounded_retrieve(state: State, turn: Turn) -> State:
    """One hybrid retrieval stage; no rewrite, reranking or LLM calls."""
    if (not turn.execution.bounded or turn.execution.logical_calls != 1
            or after_resolve_scope(state) != "retrieve" or turn.bounded_retrieval_started):
        raise invalid_model("retrieve", "retrieval requires a single validated scope decision")
    turn.guard()
    turn.bounded_retrieval_started = True
    retriever = cast(_HybridRetriever, turn.retriever)
    hits = retriever.hybrid(cast(_QueryState, state)["query"], fusion="dbsf")
    settings = getattr(turn.retriever, "settings", None)
    prepared = prepare_evidence(
        hits, turn.evidence_nonce, limit=getattr(settings, "final_k", EVIDENCE_LIMIT),
        doc_id=getattr(turn.retriever, "doc_id", None),
    )
    turn.evidence_metrics = prepared.metrics
    if turn.retrieval_observer is not None:
        turn.retrieval_observer(tuple(hit.chunk_id for hit in hits),
                                tuple(hit.chunk_id for hit in prepared.evidence.values()))
    record_retrieval_debug(state, turn, prepared.evidence)
    return {"evidence": prepared.evidence}


def retrieve(state, turn):
    if turn.execution.bounded:
        return bounded_retrieve(state, turn)
    previous = state.get("previous")
    if previous and previous[0].outcome == "partial_answer" and turn.partial_answer_reserve:
        try:
            with turn.reserve_partial_answer_time():
                if turn.deadline - monotonic() < turn.minimum_attempt_seconds:
                    raise deadline_error()
                hits = turn.retriever.hybrid(state["query"], fusion="dbsf")[:EVIDENCE_LIMIT]
        except ChatError as exc:
            if exc.code != "deadline_exceeded" or not turn.can_finish_partial():
                raise
            return {"evidence": previous[1], "skip_reassessment": True}
    else:
        hits = turn.retriever.hybrid(state["query"], fusion="dbsf")[:EVIDENCE_LIMIT]
    if previous and previous[0].outcome == "partial_answer":
        assessment, earlier = previous
        supported_ids = dict.fromkeys(
            evidence_id
            for fact in assessment.supported_facts
            for evidence_id in fact.evidence_ids
        )
        # Preserve evidence already judged useful before filling remaining slots.
        hits = [earlier[key] for key in supported_ids] + hits + list(earlier.values())
    unique = {}
    for hit in hits:
        unique.setdefault(hit.chunk_id, hit)
    attempt = int(state.get("rewritten", False)) + 1
    evidence = {
        f"E{index}-{attempt}-{turn.evidence_nonce}": hit
        for index, hit in enumerate(list(unique.values())[:EVIDENCE_LIMIT], 1)
    }
    record_retrieval_debug(state, turn, evidence)
    return {"evidence": evidence}


def record_retrieval_debug(state, turn, evidence):
    if turn.debug_calls is not None:
        turn.debug_retrievals.append((state["query"], [
            {"evidence_id": key, "chunk_id": hit.chunk_id, "source_filename": hit.source_filename,
             "page": hit.page, "heading_path": hit.heading_path, "source_text": hit.source_text}
            for key, hit in evidence.items()
        ]))


def after_bounded_retrieve(state: State) -> str:
    return "assess_generate" if state.get("evidence") else "finish"


def bounded_source_data(state: State) -> dict:
    """The permitted standalone question and whole passages, without duplicate query/history."""
    inputs = cast(_EvidenceState, state)
    evidence = inputs["evidence"]
    if (not evidence or len(evidence) > EVIDENCE_LIMIT
            or evidence_bytes(evidence) > MAX_EVIDENCE_BYTES
            or after_resolve_scope(state) != "retrieve"):
        raise invalid_model("assess_generate", "invalid prepared evidence context")
    return {"question": inputs["question"], "evidence": model_evidence(evidence)}


def source_data(state):
    return {
        "question": state["question"], "retrieval_query": state["query"],
        "evidence": [
            {"id": key, "heading_path": hit.heading_path, "source_text": hit.source_text}
            for key, hit in state["evidence"].items()
        ],
    }


def check_assessment(grade: Assessment, evidence: dict[str, RankedChunk], *, stage: str) -> _AssessmentUpdate:
    if grade.outcome == "clarification":
        if grade.supported_facts or grade.requested_details:
            raise invalid_model(stage, "clarification included facts or requested details")
        return {"assessment": grade, "clarification": question_text(grade.clarification)}
    expected = (
        ("partial_answer" if grade.missing_details else "answer")
        if grade.supported_facts else "insufficient_evidence"
    )
    if any(set(fact.evidence_ids).difference(evidence) for fact in grade.supported_facts):
        raise invalid_model(stage, "supported fact lacks a current evidence ID")
    return {"assessment": grade.model_copy(update={"outcome": expected})}


def assess_evidence(state, turn):
    if state["evidence"]:
        grade = turn.ask("assess", prompts.ASSESS, Assessment, source_data(state))
    else:
        grade = Assessment(outcome="insufficient_evidence", supported_facts=[], requested_details=[], clarification="")
    return check_assessment(grade, state["evidence"], stage="assess")


def recoverable_optional_failure(exc, turn):
    return (
        exc.retryable and exc.code in {"provider_failure", "provider_timeout"} and exc.status in {503, 504}
    ) or (exc.code == "deadline_exceeded" and bool(turn.partial_answer_reserve))


def assess(state, turn):
    evidence = state["evidence"]
    diagnostic = turn.local_diagnostic
    if diagnostic is not None:
        diagnostic["assessment_pages"] = sorted({hit.page for hit in evidence.values() if hit.page is not None})
        diagnostic["supported_parts"] = []
        diagnostic["missing_parts"] = []
    previous = state.get("previous")
    earlier_partial = previous if state.get("rewritten") and previous and previous[0].outcome == "partial_answer" else None
    call_index = len(turn.calls)
    fallback_reason = None
    assessment = None
    try:
        if earlier_partial:
            with turn.reserve_partial_answer_time():
                assessment = assess_evidence(state, turn)
        else:
            assessment = assess_evidence(state, turn)
    except ChatError as exc:
        recoverable = exc.code == "invalid_model_response" or recoverable_optional_failure(exc, turn)
        if earlier_partial is None or not recoverable or not turn.can_finish_partial():
            raise
        fallback_reason = exc.code
    else:
        if earlier_partial and assessment["assessment"].outcome == "insufficient_evidence":
            fallback_reason = "insufficient_evidence"
    if fallback_reason and earlier_partial:
        grade, evidence = earlier_partial
        assessment = {"assessment": grade, "evidence": evidence}
        if len(turn.calls) > call_index:
            turn.calls[-1]["assessment_fallback_reason"] = fallback_reason
    if assessment is None:
        raise RuntimeError("Assessment completed without a result.")
    if diagnostic is not None:
        grade = assessment["assessment"]
        diagnostic["supported_parts"] = [
            {"text": fact.statement, "evidence": [(key, evidence[key].page) for key in fact.evidence_ids]}
            for fact in grade.supported_facts
        ]
        diagnostic["missing_parts"] = grade.missing_details
    return assessment


def rewrite(state, turn):
    partial = state["assessment"].outcome == "partial_answer"
    if partial and turn.deadline - monotonic() < turn.partial_answer_reserve + 2 * turn.minimum_attempt_seconds:
        return {"rewritten": True, "previous": None}
    data = {
        "question": state["question"], "original_query": state["query"],
        "supported_facts": [fact.model_dump() for fact in state["assessment"].supported_facts],
        "missing_details": state["assessment"].missing_details,
    }
    try:
        if partial:
            with turn.reserve_partial_answer_time():
                proposed = turn.ask("rewrite", prompts.REWRITE, Rewrite, data).query.strip()
        else:
            proposed = turn.ask("rewrite", prompts.REWRITE, Rewrite, data).query.strip()
    except ChatError as exc:
        if not partial or not recoverable_optional_failure(exc, turn) or not turn.can_finish_partial():
            raise
        return {"rewritten": True, "previous": None}
    if turn.scope_enabled and (
        has_restricted_financials(proposed, turn.scoped_company) or has_restricted_health(proposed)
    ):
        return {"rewritten": True, "previous": None}
    previous = state["assessment"], state["evidence"]
    canonical = lambda text: re.findall(r"\w+", text.casefold())
    if proposed and canonical(proposed) and canonical(proposed) != canonical(state["query"]):
        return {"rewritten": True, "query": proposed, "previous": previous}
    return {"rewritten": True, "previous": None}


def generate(state, turn):
    data = source_data(state)
    data["supported_facts"] = [fact.model_dump() for fact in state["assessment"].supported_facts]
    data["missing_details"] = state["assessment"].missing_details
    failure = state.get("validation_error")
    instruction = prompts.GENERATE
    if failure:
        data["prior_validation_failure"] = failure
    if failure == COVERAGE_FAILURE:
        data["prior_draft"] = state["draft"].model_dump()
        data["uncovered_parts"] = [part.model_dump() for part in state["uncovered_parts"]]
        instruction += prompts.REPAIR_COVERAGE
    return {
        "draft": turn.ask("generate", instruction, Draft, data),
        "repair": bool(failure),
    }


def bounded_assess_generate(state: State, turn: Turn) -> State:
    """Call 2: compact assessment and draft, never published before verification."""
    if (not turn.execution.bounded or turn.execution.logical_calls != 1
            or not turn.bounded_retrieval_started):
        raise invalid_model("assess_generate", "assessment requires completed bounded retrieval")
    data = bounded_source_data(state)
    response = turn.ask("assess_generate", prompts.BOUNDED_ASSESS_GENERATE, BoundedAssessedDraft, data)
    try:
        assessment, draft = unpack_bounded_assessment(response)
        evidence = cast(_EvidenceState, state)["evidence"]
        result = check_assessment(assessment, evidence, stage="assess_generate")
        # All bank citations must belong to this turn, even if not selected.
        if any(source.evidence_id not in evidence
               for fact in response.facts for source in fact.sources):
            raise invalid_model("assess_generate", "fact lacks a current evidence ID")
    except ChatError:
        if turn.calls and turn.calls[-1]["stage"] == "assess_generate":
            turn.calls[-1]["structured_failure_kind"] = "contract_invariant"
        raise
    if assessment.outcome == "clarification":
        result["clarification"] = safe_bounded_clarification(assessment.clarification, turn)

    turn.assessment_metrics = {
        "assessment_outcome": assessment.outcome,
        "assessment_supported_facts": len(assessment.supported_facts),
        "assessment_missing_details": len(assessment.missing_details),
        "assessment_claims": len(draft.claims) if draft else 0,
        "assessment_source_quotes": sum(len(claim.sources) for claim in draft.claims) if draft else 0,
    }
    # Explicitly reset validity. A model-produced draft is never a verified answer.
    return cast(State, {**result, **({"draft": draft} if draft is not None else {}), "repair": False, "valid": False})


def after_bounded_assess_generate(state: State) -> str:
    assessment = state.get("assessment")
    return "validate" if (
        assessment is not None and assessment.outcome in {"answer", "partial_answer"}
        and state.get("draft") is not None
    ) else "finish"


def assess_generate(state, turn):
    if turn.execution.bounded:
        return bounded_assess_generate(state, turn)
    combined = turn.ask("assess_generate", prompts.ASSESS_GENERATE, AssessedDraft, source_data(state))
    result = check_assessment(combined.assessment, state["evidence"], stage="assess_generate")
    factual = result["assessment"].outcome in {"answer", "partial_answer"}
    if factual != (combined.draft is not None):
        raise invalid_model("assess_generate", "assessment and draft disagree")
    return {**result, "draft": combined.draft, "repair": False} if factual else result


def bounded_local_failure(state: State, turn: Turn) -> str | None:
    def restricted(text):
        return bool(
            has_restricted_health(text)
            or has_restricted_financials(text, turn.scoped_company)
            or ("restricted_health" in turn.scope_reasons and PERSONAL_SUITABILITY.search(text))
        )
    inputs = cast(_DraftState, state)
    return local_draft_failure(
        inputs["assessment"], inputs["draft"], inputs["evidence"], turn.evidence_nonce, restricted,
    )


def validate_bounded_draft(state: State, turn: Turn) -> State:
    """Zero-LLM structural, citation and policy checks before call 3."""
    if (not turn.execution.bounded or turn.execution.logical_calls != 2
            or not turn.bounded_retrieval_started or state.get("draft") is None
            or state.get("assessment") is None):
        raise invalid_model("validate", "validation requires an assessed bounded draft")
    turn.guard()
    bounded_source_data(state)
    failure = bounded_local_failure(state, turn)
    turn.bounded_local_valid = failure is None
    turn.bounded_verified = False
    turn.verification_metrics = {
        "local_validation_status": "passed" if failure is None else "rejected",
        "verification_status": "pending" if failure is None else "skipped",
        "verification_failure_reason": failure or "",
    }
    return {"local_valid": failure is None, "valid": False, "validation_error": failure or ""}


def after_bounded_validation(state: State) -> str:
    return "verify" if state.get("local_valid") else "finish"


def verify(state: State, turn: Turn) -> State:
    """Call 3: one independent verdict, with no retries or repair."""
    if (not turn.execution.bounded or turn.execution.logical_calls != 2
            or not turn.bounded_local_valid or not state.get("local_valid")
            or state.get("draft") is None):
        raise invalid_model("verify", "verification requires a locally validated draft")
    # Recheck the exact inputs in case state changed after local validation.
    data = bounded_source_data(state)
    failure = bounded_local_failure(state, turn)
    if failure is not None:
        turn.bounded_local_valid = False
        turn.bounded_verified = False
        turn.verification_metrics = {
            "local_validation_status": "rejected", "verification_status": "skipped",
            "verification_failure_reason": failure,
        }
        return {"local_valid": False, "valid": False, "validation_error": failure}

    inputs = cast(_DraftState, state)
    assessment = inputs["assessment"]
    claims = inputs["draft"].claims
    facts = assessment.supported_facts
    data.update({
        "supported_facts": [fact.model_dump() for fact in facts],
        "missing_details": assessment.missing_details,
        "claims": [claim.model_dump() for claim in claims],
        "outcome": assessment.outcome,
        "expected_lengths": {"supported": len(claims), "covered": len(facts)},
    })
    metrics = {"local_validation_status": "passed"}
    try:
        verdict = turn.ask("verify", prompts.BOUNDED_VERIFY, BoundedVerification, data)
        failure = verdict_failure(verdict, claims=len(claims), facts=len(facts),
                                  missing_details_count=len(assessment.missing_details))
    except ChatError as exc:
        turn.verification_metrics = {
            **metrics, "verification_status": "technical_error", "verification_failure_reason": exc.code,
        }
        raise

    turn.bounded_verified = failure is None
    turn.verification_metrics = {
        **metrics,
        "verification_status": "passed" if failure is None else "rejected",
        "verification_failure_reason": failure or "",
        "unsupported_claim_count": verdict.supported.count(False),
        "uncovered_part_count": verdict.covered.count(False),
        "missing_parts_are_requests": verdict.missing_parts_are_requests,
        "missing_parts_check_applicable": bool(assessment.missing_details),
        "question_covered": verdict.question_covered,
        "policy_compliant": verdict.policy_compliant,
    }
    return {"valid": turn.bounded_verified, "validation_error": failure or ""}


def validate(state, turn):
    if turn.execution.bounded:
        return validate_bounded_draft(state, turn)
    claims = state["draft"].claims
    evidence = state["evidence"]
    draft_diagnostic = None
    if turn.local_diagnostic is not None:
        draft_diagnostic = {
            "label": "Repair" if state["repair"] else "Original",
            "claims": [
                {"text": claim.text, "pages": sorted({
                    evidence[source.evidence_id].page for source in claim.sources
                    if source.evidence_id in evidence and evidence[source.evidence_id].page is not None
                })}
                for claim in claims
            ],
        }
        turn.local_diagnostic.setdefault("drafts", []).append(draft_diagnostic)
    if turn.scope_enabled and any(
        has_restricted_financials(claim.text, turn.scoped_company) for claim in claims
    ):
        return {"valid": False, "validation_error": "Remove claims about corporate financial figures."}
    if turn.scope_enabled and any(has_restricted_health(claim.text) for claim in claims):
        return {"valid": False, "validation_error": "Remove medical advice and health claims."}
    for claim in claims:
        for support in claim.sources:
            hit = evidence.get(support.evidence_id)
            quote = normalize_whitespace(support.quote)
            if hit is None or not quote or quote not in normalize_whitespace(hit.source_text):
                return {"valid": False, "validation_error": "An evidence ID or exact quote was invalid."}
    supported_facts = state["assessment"].supported_facts
    data = {
        "question": state["question"], "resolved_question": state["query"],
        "supported_parts": [fact.statement for fact in supported_facts],
        "missing_parts": state["assessment"].missing_details,
        "claims": [claim.model_dump() for claim in claims],
        "expected_lengths": {"supported": len(claims), "covered": len(supported_facts)},
    }
    instruction = prompts.VERIFY
    for shape_retry in (False, True):
        call_index = len(turn.calls)
        try:
            verdict = turn.ask("verify", instruction, Verification, data)
        finally:
            if shape_retry and len(turn.calls) > call_index:
                turn.calls[-1]["verification_shape_retry"] = True
        mismatches = [
            {"field": field, "expected": expected, "actual": len(getattr(verdict, field))}
            for field, expected in data["expected_lengths"].items() if len(getattr(verdict, field)) != expected
        ]
        if not mismatches:
            break
        first = mismatches[0]
        if len(turn.calls) > call_index:
            turn.calls[-1].update(verification_length_field=first["field"],
                                  verification_expected_length=first["expected"],
                                  verification_actual_length=first["actual"])
        if shape_retry:
            reason = ("claim verdict count differs from draft" if first["field"] == "supported"
                      else "coverage verdict count differs from supported parts")
            raise invalid_model("verify", reason)
        data = {**data, "prior_length_mismatches": mismatches}
        instruction += prompts.VERIFY_SHAPE_RETRY
    # A verified claim with identical text establishes coverage directly.
    verified_texts = {
        normalize_whitespace(claim.text)
        for claim, supported in zip(claims, verdict.supported, strict=True)
        if supported
    }
    covered = [
        model_covered or normalize_whitespace(fact.statement) in verified_texts
        for fact, model_covered in zip(supported_facts, verdict.covered, strict=True)
    ]
    if draft_diagnostic is not None:
        draft_diagnostic["covered"] = covered
    uncovered_parts = [fact for fact, present in zip(supported_facts, covered, strict=True) if not present]
    exact_match_corrections = covered.count(True) - verdict.covered.count(True)
    if len(turn.calls) > call_index:
        turn.calls[-1].update(
            unsupported_claim_count=verdict.supported.count(False),
            covers_supported_parts=not uncovered_parts,
            uncovered_part_count=len(uncovered_parts),
            missing_parts_are_requests=verdict.missing_parts_are_requests,
        )
        if exact_match_corrections:
            turn.calls[-1]["coverage_exact_match_corrections"] = exact_match_corrections
    claims_supported = all(verdict.supported)
    if claims_supported and verdict.missing_parts_are_requests:
        if not uncovered_parts:
            return {"valid": True, "validation_error": ""}
        return {"valid": False, "validation_error": COVERAGE_FAILURE, "uncovered_parts": uncovered_parts}
    return {
        "valid": False,
        "validation_error": "A claim lacked support or the draft omitted a supported part.",
    }


def finish(state, turn):
    citations = []
    presentation = AnswerPresentation()
    decision = state.get("scope")
    if decision and decision.restricted_financials:
        presentation.notices.append(RESTRICTED_FINANCIALS)
    if decision and decision.restricted_health:
        presentation.notices.append(RESTRICTED_HEALTH)
    if decision and decision.outside_scope:
        presentation.notices.append(OUTSIDE_SCOPE if turn.scoped_company else DOCUMENT_OUTSIDE_SCOPE)

    if decision and not state["question"]:
        outcome = "insufficient_evidence"
    elif state.get("clarification"):
        outcome = "clarification"
        presentation.message = state["clarification"]
        if turn.scope_enabled and has_restricted_health(presentation.message):
            presentation.message = "Which meal or ingredient are you asking about?"
    elif not state.get("valid") or (
        turn.execution.bounded and (not turn.bounded_verified or turn.execution.logical_calls != 3)
    ):
        outcome = "insufficient_evidence"
        presentation.message = (
            "The selected document does not provide enough verified information to answer this request."
            if turn.uploaded_document else ABSTAIN
        )
        if turn.execution.bounded:
            presentation.message = static_limit_message(state.get("static_evidence_limit", "")) or presentation.message
    else:
        outcome = state["assessment"].outcome
        claims = state["draft"].claims
        if outcome == "partial_answer":
            missing = state["assessment"].missing_details
            if turn.scope_enabled:
                missing = [
                    detail for detail in missing
                    if not has_restricted_financials(detail, turn.scoped_company)
                    and not has_restricted_health(detail)
                ]
            presentation.limitations = [
                f"The reference does not specify {detail.rstrip('.')}." for detail in missing
            ]
        if presentation.notices:
            outcome = "partial_answer"

        citation_indices = {}
        for claim in claims:
            for source in claim.sources:
                key = source.evidence_id
                if key in citation_indices:
                    continue
                hit = state["evidence"][key]
                citation_indices[key] = len(citations)
                citations.append(Citation(
                    doc_id=hit.doc_id, source_filename=hit.source_filename, pdf_sha256=hit.pdf_sha256,
                    page=hit.page, heading_path=hit.heading_path, chunk_id=hit.chunk_id,
                    source_url=hit.source_url if source_url(hit.source_url) else None,
                ))
            presentation.claims.append(PresentedClaim(
                text=claim.text.strip(),
                citation_indices=list(dict.fromkeys(citation_indices[source.evidence_id] for source in claim.sources)),
            ))

    body = presentation.message or "\n".join(claim.text for claim in presentation.claims)
    sections = [body, "\n".join(presentation.limitations), *presentation.notices]
    text = "\n\n".join(section for section in sections if section)
    return {"result": ChatResponse(
        request_id=turn.request_id, thread_id=turn.thread_id, outcome=outcome, text=text, citations=citations,
        presentation=presentation,
    )}


def after_assess(state):
    outcome = state["assessment"].outcome
    if outcome == "clarification":
        return "finish"
    if outcome == "partial_answer" and state.get("skip_partial_rewrite"):
        return "generate"
    if outcome in ("partial_answer", "insufficient_evidence") and not state.get("rewritten"):
        return "rewrite"
    return "generate" if outcome in ("answer", "partial_answer") else "finish"


def after_rewrite(state):
    if state.get("previous"):
        return "retrieve"
    return "generate" if state["assessment"].outcome == "partial_answer" else "finish"


def after_retrieve(state):
    if state["combined_answer"]:
        return "assess_generate" if state["evidence"] else "finish"
    if state.get("skip_reassessment"):
        return "generate"
    return "assess"


def measured(node):
    def invoke(state: State, runtime: Runtime[Turn]):
        turn = runtime.context
        if turn is None:
            raise RuntimeError("Graph node requires a Turn context.")

        turn.guard()
        stage = node.__name__
        if turn.on_stage is not None:
            turn.on_stage(stage)

        began = perf_counter()
        trace = turn.trace_observations
        retrieval = None
        debug_count = len(turn.debug_retrievals)
        token = PROVIDER_GUARD.set(turn.guard)

        try:
            if trace is not None and stage == "retrieve":
                retrieval = trace.start_retrieval()

            result = node(state, turn)
            turn.guard()
            return result
        except Exception:
            turn.failed_stage = stage
            raise
        finally:
            PROVIDER_GUARD.reset(token)
            if trace is not None and retrieval is not None:
                content = (
                    turn.debug_retrievals[debug_count]
                    if len(turn.debug_retrievals) > debug_count
                    else None
                )
                trace.finish_retrieval(retrieval, content)
            turn.timings.setdefault(stage, []).append(
                round((perf_counter() - began) * 1000, 2)
            )

    return invoke


def build_graph():
    graph = StateGraph(State, context_schema=Turn)
    for node in (resolve, scope, retrieve, assess, rewrite, generate, assess_generate, validate, finish):
        graph.add_node(node.__name__, measured(node))
    graph.add_edge(START, "resolve")
    graph.add_conditional_edges("resolve", lambda s: "finish" if s.get("clarification") else "scope", ["finish", "scope"])
    graph.add_conditional_edges("scope", lambda s: "retrieve" if s["question"] else "finish", ["retrieve", "finish"])
    graph.add_conditional_edges("retrieve", after_retrieve, ["assess", "assess_generate", "finish", "generate"])
    graph.add_conditional_edges("assess_generate", lambda s: "validate" if s.get("draft") else "finish",
                                ["validate", "finish"])
    graph.add_conditional_edges("assess", after_assess, ["rewrite", "generate", "finish"])
    graph.add_conditional_edges("rewrite", after_rewrite, ["retrieve", "generate", "finish"])
    graph.add_edge("generate", "validate")
    graph.add_conditional_edges("validate", lambda s: "finish" if s["valid"] or s["repair"] else "generate", ["finish", "generate"])
    graph.add_edge("finish", END)
    return graph.compile()


def build_bounded_graph():
    """Acyclic production candidate: no rewrite, repair or retry edges."""
    graph = StateGraph(State, context_schema=Turn)
    for node in (prepare_input, resolve_scope, retrieve, assess_generate, validate, verify, finish):
        graph.add_node(node.__name__, measured(node))
    graph.add_edge(START, "prepare_input")
    graph.add_edge("prepare_input", "resolve_scope")
    graph.add_conditional_edges("resolve_scope", after_resolve_scope, ["retrieve", "finish"])
    graph.add_conditional_edges("retrieve", after_bounded_retrieve, ["assess_generate", "finish"])
    graph.add_conditional_edges("assess_generate", after_bounded_assess_generate, ["validate", "finish"])
    graph.add_conditional_edges("validate", after_bounded_validation, ["verify", "finish"])
    graph.add_edge("verify", "finish")
    graph.add_edge("finish", END)
    return graph.compile()


GRAPH = build_graph()
BOUNDED_GRAPH = build_bounded_graph()


def answer(question, history, turn, recursion_limit, *, combined_answer=False, skip_partial_rewrite=False):
    bounded = turn.execution.bounded
    with tracing_context(enabled=False):
        return (BOUNDED_GRAPH if bounded else GRAPH).invoke(
            {"question": question, "history": history if bounded else history[-HISTORY_LIMIT:],
             "combined_answer": False if bounded else combined_answer,
             "skip_partial_rewrite": False if bounded else skip_partial_rewrite},
            config={"recursion_limit": recursion_limit}, context=turn,
        )["result"]
