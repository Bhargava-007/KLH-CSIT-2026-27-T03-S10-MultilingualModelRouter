"""Tests for language detection."""

from __future__ import annotations

from mmr.analysis.language import detect_language


def test_detect_english() -> None:
    """Detect English sentence."""
    assert detect_language("Hello, could you please help me reset my account password today?") == "en"


def test_detect_hindi() -> None:
    """Detect Hindi sentence."""
    assert detect_language("मेरा पासवर्ड रीसेट करने में मदद करें।") == "hi"


def test_detect_empty_and_short() -> None:
    """Return unknown for empty, whitespace, numeric, or very short text."""
    assert detect_language("") == "unknown"
    assert detect_language("   ") == "unknown"
    assert detect_language("hi") == "unknown"
    assert detect_language("123456") == "unknown"
