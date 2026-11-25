"""Deterministic query complexity estimator."""

from __future__ import annotations

import re

_KEYWORDS = (
    "error",
    "integrate",
    "integration",
    "api",
    "refund dispute",
    "dispute",
    "legal",
    "invoice",
    "configure",
    "configuration",
    "webhook",
    "timeout",
    "authentication",
    "troubleshoot",
    "escalate",
    "escalation",
    "compliance",
    "architecture",
    "database",
    "latency",
)

_SENTENCE_SPLIT_RE = re.compile(r"[.!?।]+")
_CODE_OR_NUM_RE = re.compile(r"(?:`[^`]+`|\b[a-z]+_[a-z0-9_]+\b|\b\d{2,}\b|https?://|\{|\})")


def complexity_score(text: str) -> float:
    """Compute a deterministic query complexity score in [0.0, 1.0].

    Formula (weighted sum clamped to [0.0, 1.0]):
    - length_component (0.35): min(len(cleaned) / 400.0, 1.0) * 0.35
    - structure_component (0.20): min((sentence_count + question_marks - 1) / 4.0, 1.0) * 0.20
    - keyword_component (0.30): min(matched_keywords / 3.0, 1.0) * 0.30
    - token_component (0.15): min(code_or_number_matches / 3.0, 1.0) * 0.15
    """
    if not text or not text.strip():
        return 0.0

    cleaned = text.strip()
    lowered = cleaned.lower()

    length_component = min(len(cleaned) / 400.0, 1.0) * 0.35

    sentences = [s for s in _SENTENCE_SPLIT_RE.split(cleaned) if s.strip()]
    question_marks = cleaned.count("?")
    structure_units = max(len(sentences) + question_marks - 1, 0)
    structure_component = min(structure_units / 4.0, 1.0) * 0.20

    keyword_hits = sum(1 for kw in _KEYWORDS if kw in lowered)
    keyword_component = min(keyword_hits / 3.0, 1.0) * 0.30

    token_hits = len(_CODE_OR_NUM_RE.findall(cleaned))
    token_component = min(token_hits / 3.0, 1.0) * 0.15

    total = length_component + structure_component + keyword_component + token_component
    return round(min(max(total, 0.0), 1.0), 4)
