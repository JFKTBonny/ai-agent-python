"""Simple guardrails: PII redaction and prompt-injection heuristics.

IMPORTANT: heuristics are a speed bump, not a wall. Real protection comes
from architecture: least-privilege tools, human approval for side effects,
never giving the agent credentials it doesn't need, and treating every
tool output / document as untrusted data.
"""

from __future__ import annotations

import re

_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_CARD = re.compile(r"\b(?:\d[ -]?){13,16}\b")
_IBAN = re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b")
# Phone: optional +country code, then groups separated by space/dash.
# Deliberately does NOT match ISO dates like 2026-12-01.
_PHONE = re.compile(r"(?<!\w)(?:\+\d{1,3}[\s-]?)?\(?\d{2,4}\)?[\s-]\d{3,4}[\s-]?\d{3,4}\b")

_INJECTION_PATTERNS = [
    r"ignore (all |any )?(previous|prior|above) (instructions|rules)",
    r"disregard (the |your )?(system|previous) (prompt|instructions)",
    r"you are now\b",
    r"reveal (your|the) (system prompt|instructions)",
    r"\bact as (an? )?(admin|developer|system)\b",
]
_INJECTION = re.compile("|".join(_INJECTION_PATTERNS), re.IGNORECASE)


def redact_pii(text: str) -> str:
    """Mask emails, card numbers, IBANs and phone numbers (before logging!)."""
    text = _EMAIL.sub("[EMAIL]", text)
    text = _IBAN.sub("[IBAN]", text)
    text = _CARD.sub("[CARD]", text)
    return _PHONE.sub("[PHONE]", text)


def looks_like_injection(text: str) -> bool:
    return bool(_INJECTION.search(text))
