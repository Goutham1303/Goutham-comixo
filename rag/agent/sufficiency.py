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

LIVE_STOCK = "I can't confirm current stock from the reference because it is not a live inventory source."
LIVE_APPLICATIONS = (
    "I can't confirm whether applications are currently open from the reference because it is not a live hiring source."
)
_MESSAGES = {
    "live_stock_unavailable": LIVE_STOCK,
    "live_application_status_unavailable": LIVE_APPLICATIONS,
}


def static_evidence_limit(question: str) -> str | None:
    """Recognize only explicit, single-clause, time-sensitive status requests."""
    text = " ".join(question.split())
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
