"""Deterministic language detection wrapper around langdetect."""

from __future__ import annotations

from langdetect import DetectorFactory, LangDetectException, detect_langs

DetectorFactory.seed = 0

_MIN_MEANINGFUL_CHARS = 4
ENGLISH_MIN_CONFIDENCE = 0.70
OTHER_MIN_CONFIDENCE = 0.90


def detect_language(text: str) -> str:
    """Detect the ISO language code for text, returning 'unknown' on low confidence or short input."""
    if not isinstance(text, str):
        return "unknown"
    cleaned = text.strip()
    if len(cleaned) < _MIN_MEANINGFUL_CHARS:
        return "unknown"
    if not any(ch.isalpha() for ch in cleaned):
        return "unknown"
    try:
        candidates = detect_langs(cleaned)
    except LangDetectException:
        return "unknown"
    if not candidates:
        return "unknown"
    top = candidates[0]
    if not isinstance(top.lang, str) or not top.lang:
        return "unknown"
    threshold = ENGLISH_MIN_CONFIDENCE if top.lang == "en" else OTHER_MIN_CONFIDENCE
    if top.prob < threshold:
        return "unknown"
    return top.lang
