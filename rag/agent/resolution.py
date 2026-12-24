"""Conservative local ambiguity hints for the known Cookr marketplace.

The model remains responsible for general reference resolution and scope.
These narrow rules clarify under-specified service/role questions and prepare
explicit role selections. Neither history nor a hint can grant policy permission.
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


_CHEF_CHOICE = re.compile(r"(?:home[- ]?(?:chef|cook)(?: partner)?|chef|cook)", re.I)
_RIDER_CHOICE = re.compile(r"(?:delivery[- ]partner|rider|delivery driver)", re.I)
_CHEF_OPTION = re.compile(r"\b(?:home[- ]?(?:chef|cook)|chef|cook)\b", re.I)
_RIDER_OPTION = re.compile(r"\b(?:delivery[- ]partner|rider|delivery driver)\b", re.I)


def cookr_availability_followup(
    question: str, history: Sequence[Message], *, company_name: str | None,
) -> str | None:
    """Reattach a bare role selection to the immediately preceding availability ask.

    Only exact user role choices and a complete generic prior availability request
    are eligible. Assistant history is used solely to recognize a preceding choice
    question, never to establish facts or permission. Other topics/sites remain
    with the general resolver.
    """
    if not company_name or company_name.strip().casefold() != "cookr" or len(history) < 2:
        return None
    prior, clarification = history[-2:]
    if prior.role != "user" or clarification.role != "assistant":
        return None
    request = " ".join(prior.content.split())
    if not _GENERIC_AVAILABILITY.fullmatch(request):
        return None
    choice = " ".join(question.split()).rstrip(".!?")
    if _CHEF_CHOICE.fullmatch(choice):
        role, option = "home chef", _CHEF_OPTION
    elif _RIDER_CHOICE.fullmatch(choice):
        role, option = "delivery partner", _RIDER_OPTION
    else:
        return None
    prompt = " ".join(clarification.content.split())
    if (not re.match(r"^(?:are you asking|which role|do you mean)\b", prompt, re.I)
            or not prompt.endswith("?") or prompt.count("?") != 1
            or not re.search(r"\bor\b", prompt, re.I) or not option.search(prompt)
            or len(prompt) > 300):
        return None
    return f"{request.rstrip('?.!')} as a {role}?"
