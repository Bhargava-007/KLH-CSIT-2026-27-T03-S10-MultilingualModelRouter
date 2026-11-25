"""Deterministic language detection wrapper around langdetect."""

from __future__ import annotations

from langdetect import DetectorFactory, LangDetectException, detect

DetectorFactory.seed = 0

_MIN_MEANINGFUL_CHARS = 4


def detect_language(text: str) -> str:
    """Detect the ISO language code for text, returning 'unknown' on short/invalid input."""
    if not isinstance(text, str):
        return "unknown"
    cleaned = text.strip()
    if len(cleaned) < _MIN_MEANINGFUL_CHARS:
        return "unknown"
    if not any(ch.isalpha() for ch in cleaned):
        return "unknown"
    try:
        code = detect(cleaned)
    except LangDetectException:
        return "unknown"
    return code if isinstance(code, str) and code else "unknown"
