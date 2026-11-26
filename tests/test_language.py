"""Tests for language detection."""

from __future__ import annotations

import pytest

from mmr.analysis.language import detect_language


def test_detect_english() -> None:
    """Detect English sentence."""
    assert detect_language("Hello, could you please help me reset my account password today?") == "en"


def test_detect_ambiguous_helpdesk_sentence_never_afrikaans() -> None:
    """Original M2 English sentence must resolve to 'en' or 'unknown', never 'af'."""
    result = detect_language("How do I reset my helpdesk password?")
    assert result in {"en", "unknown"}


def test_detect_hindi() -> None:
    """Detect Hindi sentence."""
    assert detect_language("मेरा पासवर्ड रीसेट करने में मदद करें।") == "hi"


def test_detect_empty_and_short() -> None:
    """Return unknown for empty, whitespace, numeric, or very short text."""
    assert detect_language("") == "unknown"
    assert detect_language("   ") == "unknown"
    assert detect_language("hi") == "unknown"
    assert detect_language("123456") == "unknown"


@pytest.mark.parametrize(
    "text,expected",
    [
        ("How do I reset my password?", "en"),
        ("My order has not arrived", "en"),
        ("I want a refund", "en"),
        ("Where is my invoice?", "en"),
        ("Cancel my subscription", "en"),
        ("App crashes on login", "en"),
        ("How to change my email address", "en"),
        ("Payment failed twice", "en"),
        ("Update my shipping address", "en"),
        ("I forgot my username", "en"),
        ("How do I reset my helpdesk password?", "unknown"),
        ("मेरा पासवर्ड रीसेट करने में मदद करें।", "hi"),
    ],
)
def test_detect_language_confidence_thresholds(text: str, expected: str) -> None:
    """Verify separate confidence thresholds for English vs other languages."""
    assert detect_language(text) == expected
