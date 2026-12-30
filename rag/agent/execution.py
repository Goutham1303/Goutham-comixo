"""Per-turn chat execution policy; no shared state or provider dependencies."""

from dataclasses import dataclass, field

from rag.agent.errors import ChatError

# Candidate output limits; validate against the real structured response schemas.
BOUNDED_STAGES = ("resolve_scope", "assess_generate", "verify")
STAGE_OUTPUT_LIMITS = dict(zip(BOUNDED_STAGES, (300, 600, 300), strict=True))
LEGACY_OUTPUT_LIMIT = 2500


def budget_error():
    return ChatError("llm_budget_exhausted", 502, "The chat execution budget was exceeded.")


@dataclass
class ExecutionBudget:
    """Count admitted logical calls and actual outbound chat attempts separately.

    Legacy mode records metrics without changing behavior. Bounded mode admits
    only an ordered prefix of the three-stage workflow, once per stage.
    Retrieval APIs and evaluation judges have separate budgets.
    """

    bounded: bool = False
    _stages: list[str] = field(default_factory=list, init=False, repr=False)
    http_attempts: int = field(default=0, init=False)
    _last_attempted_call: int = field(default=0, init=False, repr=False)

    @property
    def logical_calls(self) -> int:
        return len(self._stages)

    def start_call(self, stage: str) -> None:
        if self.bounded and (
            self.logical_calls >= len(BOUNDED_STAGES)
            or stage != BOUNDED_STAGES[self.logical_calls]
        ):
            raise budget_error()
        self._stages.append(stage)

    def start_attempt(self, stage: str) -> None:
        if self.bounded and (
            not self._stages
            or stage != self._stages[-1]
            or self._last_attempted_call == self.logical_calls
            or self.http_attempts >= len(BOUNDED_STAGES)
        ):
            raise budget_error()
        self.http_attempts += 1
        self._last_attempted_call = self.logical_calls

    def output_limit(self, stage: str) -> int:
        if not self.bounded:
            return LEGACY_OUTPUT_LIMIT
        if stage not in STAGE_OUTPUT_LIMITS:
            raise budget_error()
        return STAGE_OUTPUT_LIMITS[stage]

    def transport_retries(self, configured: int) -> int:
        return 0 if self.bounded else configured
