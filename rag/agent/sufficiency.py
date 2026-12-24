"""High-confidence source capability checks for the static-reference workflow.

These rules do not decide semantic entailment or inspect document content.
A snapshot cannot confirm live state. Only narrow, single live-status asks
are stopped; compound, historical and document-specific questions remain
eligible for evidence assessment. No customer/corpus-specific vocabulary.
"""

import re

_CURRENT = re.compile(r"\b(?:today|right now|currently|still|now|at the moment|at present|as of now)\b", re.I)
_MULTI_OR_REFERENCE = re.compile(
    r"\b(?:and|or|also|compare|versus|both|each|if|unless|whether|when|why|how|"
    r"what|which|tell me|give me|show me|include|according to|stated|listed|published|document|pdf|reference|"
    r"brochure|catalog(?:ue)?|advertis\w*|historical|yesterday|last week|last year)\b",
    re.I,
)
_STOCK = re.compile(r"(?:is|are) .+?\b(?:in stock|out of stock)\b[^?;]*\?", re.I)
_APPLICATIONS = re.compile(
    r"(?:is|are) .+?\baccepting (?:job )?applications (?:for|to)\b[^?;]*\?", re.I,
)

# Narrow, cross-domain, time-specific personal slot checks. A generic policy
# or description of possible slots must still be retrieved and assessed.
_SLOT = re.compile(
    r"(?:is|are) .+?\b(?:appointment|booking|delivery|pickup|collection|reservation|service) slots? "
    r"available (?:for|at|on) (?:my|our) .+?\?", re.I,
)
_SLOT_TIME = re.compile(
    r"\b(?:today|tomorrow|tonight|next (?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|week)"
    r"|right now|currently|at the moment)\b", re.I,
)
_SLOT_POLICY = re.compile(r"\b(?:policy|rules?|generally|usually|every|always|normally|can|could|would|should)\b", re.I)

LIVE_SLOT = "I can't confirm availability for your requested slot from this static reference."
LIVE_STOCK = "I can't confirm current stock from the reference because it is not a live inventory source."
LIVE_APPLICATIONS = (
    "I can't confirm whether applications are currently open from the reference because it is not a live hiring source."
)
_MESSAGES = {
    "personal_live_slot_unavailable": LIVE_SLOT,
    "live_stock_unavailable": LIVE_STOCK,
    "live_application_status_unavailable": LIVE_APPLICATIONS,
}


def static_evidence_limit(question: str) -> str | None:
    """Recognize only explicit, single-clause, time-sensitive status requests."""
    text = " ".join(question.split())
    # A clock time may contain a colon; do not remove any other punctuation
    # when detecting compound requests.
    clock_normalized = re.sub(r"\b[0-9]{1,2}:[0-9]{2}\b", "TIME", question)
    if (text.count("?") == 1 and _SLOT_TIME.search(text) and _SLOT.fullmatch(text)
            and not _MULTI_OR_REFERENCE.search(text) and not _SLOT_POLICY.search(text)
            and not any(char in clock_normalized for char in (";", ":", "\n", ","))):
        return "personal_live_slot_unavailable"
    if (text.count("?") != 1 or not _CURRENT.search(text) or _MULTI_OR_REFERENCE.search(text)
            or any(char in question for char in (";", ":", "\n"))):
        return None
    if _STOCK.fullmatch(text):
        return "live_stock_unavailable"
    if _APPLICATIONS.fullmatch(text):
        return "live_application_status_unavailable"
    return None


def static_limit_message(reason: str) -> str | None:
    """Return only a fixed, server-owned response for a recognized limit."""
    return _MESSAGES.get(reason)
