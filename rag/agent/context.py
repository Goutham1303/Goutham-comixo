"""Deterministic model-facing question and history preparation.

History provides reference-resolution context only. It is never evidence.
This module does not read or modify persisted conversation state.
"""

import json
from collections.abc import Sequence
from dataclasses import dataclass

from rag.agent.contracts import HISTORY_LIMIT, Message

# Initial candidate budget for the history JSON list, not a model token count.
MAX_HISTORY_BYTES = 6000


def history_bytes(history: Sequence[Message]) -> int:
    """Measure the UTF-8 JSON representation used by the chat adapter."""
    return len(json.dumps(
        [message.model_dump() for message in history], ensure_ascii=False,
    ).encode("utf-8"))


@dataclass(frozen=True)
class PreparedInput:
    original_question: str
    question: str
    history: tuple[Message, ...]
    input_history_messages: int
    input_history_bytes: int

    @property
    def history_omitted(self) -> bool:
        return len(self.history) < self.input_history_messages

    def metrics(self) -> dict[str, int | bool]:
        """Metadata only: never include questions or message content."""
        return {
            "history_input_messages": self.input_history_messages,
            "history_selected_messages": len(self.history),
            "history_input_bytes": self.input_history_bytes,
            "history_selected_bytes": history_bytes(self.history),
            "history_omitted": self.history_omitted,
            "question_normalized": self.original_question != self.question,
        }


def prepare_context(question: str, history: Sequence[Message]) -> PreparedInput:
    """Retain an unbroken suffix of recent user-led conversation groups.

    A prior user message may have no answer (e.g. evaluation history).
    Never send a detached assistant answer or split a group to fit the budget.
    If even the newest group cannot fit, send no history and mark omission.
    No keyword heuristic, summarization, content rewriting or model calls.
    """
    groups: list[list[Message]] = []
    for message in history:
        if message.role == "user":
            groups.append([message])
        elif groups:
            groups[-1].append(message)

    selected: list[Message] = []
    for group in reversed(groups):
        candidate = group + selected
        if len(candidate) > HISTORY_LIMIT or history_bytes(candidate) > MAX_HISTORY_BYTES:
            break
        selected = candidate

    return PreparedInput(
        original_question=question,
        # Only trim outer whitespace. Interior whitespace, punctuation, case,
        # Unicode, negations and quoted text are intentionally left untouched.
        question=question.strip(),
        history=tuple(selected),
        input_history_messages=len(history),
        input_history_bytes=history_bytes(history),
    )
