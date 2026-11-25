"""Regex-based sensitive-data (PII) detector and redactor."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class PIIFinding:
    """A detected sensitive-data span."""

    type: str
    start: int
    end: int


_PRIORITY: dict[str, int] = {
    "EMAIL": 1,
    "CARD": 2,
    "AADHAAR": 3,
    "PAN": 4,
    "IFSC": 5,
    "ACCOUNT": 6,
    "PHONE": 7,
}

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(
    r"(?<!\d)(?<!\d )(?<!\d-)(?:\+91[\s-]?|0[\s-]?)?[6-9]\d{4}[\s-]?\d{5}(?![\s-]?\d)"
)
_AADHAAR_RE = re.compile(
    r"(?<!\d)(?<!\d )(?<!\d-)[2-9]\d{3}[\s-]?\d{4}[\s-]?\d{4}(?![\s-]?\d)"
)
_PAN_RE = re.compile(r"(?<![A-Z0-9])[A-Z]{5}\d{4}[A-Z](?![A-Z0-9])")
_IFSC_RE = re.compile(r"(?<![A-Z0-9])[A-Z]{4}0[A-Z0-9]{6}(?![A-Z0-9])")
_ACCOUNT_RE = re.compile(
    r"(?i)\b(?:account|acct|a/c)\s*(?:no\.?|number|#)?\s*:?\s*(\d{9,18})\b"
)
_CARD_RE = re.compile(r"(?<!\d)(?:\d[\s-]?){12,15}\d(?!\d)")


def _passes_luhn(digits: str) -> bool:
    """Return True if a digit string passes the Luhn check."""
    if not (13 <= len(digits) <= 16) or not digits.isdigit():
        return False
    total = 0
    reverse_digits = digits[::-1]
    for idx, ch in enumerate(reverse_digits):
        val = int(ch)
        if idx % 2 == 1:
            val *= 2
            if val > 9:
                val -= 9
        total += val
    return total % 10 == 0


def detect_sensitive(text: str) -> list[PIIFinding]:
    """Detect sensitive data spans in text, resolving overlaps deterministically."""
    if not text:
        return []

    candidates: list[PIIFinding] = []

    for m in _EMAIL_RE.finditer(text):
        candidates.append(PIIFinding("EMAIL", m.start(), m.end()))

    for m in _CARD_RE.finditer(text):
        digits = re.sub(r"[\s-]", "", m.group(0))
        if _passes_luhn(digits):
            candidates.append(PIIFinding("CARD", m.start(), m.end()))

    for m in _AADHAAR_RE.finditer(text):
        candidates.append(PIIFinding("AADHAAR", m.start(), m.end()))

    for m in _PAN_RE.finditer(text):
        candidates.append(PIIFinding("PAN", m.start(), m.end()))

    for m in _IFSC_RE.finditer(text):
        candidates.append(PIIFinding("IFSC", m.start(), m.end()))

    for m in _ACCOUNT_RE.finditer(text):
        candidates.append(PIIFinding("ACCOUNT", m.start(1), m.end(1)))

    for m in _PHONE_RE.finditer(text):
        candidates.append(PIIFinding("PHONE", m.start(), m.end()))

    candidates.sort(key=lambda f: (f.start, -(f.end - f.start), _PRIORITY.get(f.type, 99)))

    resolved: list[PIIFinding] = []
    last_end = -1
    for finding in candidates:
        if finding.start >= last_end:
            resolved.append(finding)
            last_end = finding.end
    return resolved


def redact(text: str) -> str:
    """Replace detected sensitive spans in text with bracketed type tags."""
    findings = detect_sensitive(text)
    if not findings:
        return text

    parts: list[str] = []
    cursor = 0
    for f in findings:
        parts.append(text[cursor : f.start])
        parts.append(f"[{f.type}]")
        cursor = f.end
    parts.append(text[cursor:])
    return "".join(parts)
