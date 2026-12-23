"""Conservative local ambiguity hints for the known Cookr marketplace.

The model remains responsible for general reference resolution and scope.
These narrow rules only prevent retrieval on clear instances of under-specified
service/role questions. Neither history nor a hint can grant policy permission.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass

from rag.agent.contracts import Message

_SUBSCRIPTION = re.compile(r"\b(?:meal[- ]subscriptions?|subscriptions?(?: plans?)?|meal plans?)\b", re.I)
_CATERING = re.compile(r"\b(?:party orders?|party enquir(?:y|ies)|event catering|catering|party catering)\b", re.I)
# Explicit comparison or selection in recent context makes a generic price
# follow-up potentially resolvable; leave those cases to the model.
_EXPLICIT_CHOICE = re.compile(
    r"\b(?:both|each|all|compar\w*|versus|vs|difference\w*|respectively|"
    r"chose|chosen|selected|prefer\w*|decided|only|instead|rather|not)\b",
    re.I,
)
_GENERIC_PRICE = re.compile(
    r"(?:what (?:rates?|prices?|fees?|charges?|costs?) (?:would|will|do) apply(?: to (?:me|us))?"
    r"|what (?:are|is) (?:the |my )?(?:rates?|prices?|fees?|charges?|costs?|pricing)"
    r"|how much (?:does|would|will) (?:it|this|that) cost"
    r"|how much (?:would|will) i pay)[?.!]*",
    re.I,
)
_GENERIC_AVAILABILITY = re.compile(
    r"(?:how (?:do|can|should) i|where (?:do|can) i) "
    r"(?:change|update|edit|adjust|set|submit) my availability"
    r"(?: (?:on|in|with) cookr)?[?.!]*",
    re.I,
)
_ROLE = re.compile(
    r"\b(?:home[- ]chefs?|chefs?|cooks?|kitchens?|delivery[- ]partners?|riders?|drivers?)\b", re.I,
)


@dataclass(frozen=True)
class ClarificationHint:
    reason: str
    question: str


def cookr_clarification_hint(
    question: str, history: Sequence[Message], *, company_name: str | None,
) -> ClarificationHint | None:
    """Return fixed, non-sensitive clarification text or decline to intervene.

    Match only complete generic questions. Explicit entities, comparison
    instructions, additional asks and known roles are left to the classifier.
    Never copy raw history into a user-facing response. Do not apply Cookr's
    service vocabulary to other companies or anonymous uploaded documents.
    """
    if not company_name or company_name.strip().casefold() != "cookr":
        return None
    text = " ".join(question.split())
    user_messages = [message.content for message in history if message.role == "user"]
    latest = user_messages[-1] if user_messages else ""
    if (_GENERIC_PRICE.fullmatch(text) and _SUBSCRIPTION.search(latest)
            and _CATERING.search(latest) and not _EXPLICIT_CHOICE.search(latest)):
        return ClarificationHint(
            "multiple_service_options", "Are you asking about meal subscription rates or party order rates?",
        )
    if (_GENERIC_AVAILABILITY.fullmatch(text)
            and not any(_ROLE.search(message) for message in user_messages)):
        return ClarificationHint(
            "unspecified_marketplace_role",
            "Are you asking about a home chef's cooking availability or a delivery partner's working hours?",
        )
    return None
