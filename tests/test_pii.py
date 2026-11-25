"""Tests for sensitive-data detection and redaction."""

from __future__ import annotations

from mmr.analysis.pii import detect_sensitive, redact


def test_email_detection_positive_and_negative() -> None:
    """Detect email addresses and ignore plain @ mentions."""
    findings = detect_sensitive("Contact me at user.name@example.org for updates.")
    assert [(f.type, "user.name@example.org") for f in findings] == [("EMAIL", "user.name@example.org")]
    assert redact("Contact me at user.name@example.org.") == "Contact me at [EMAIL]."
    assert detect_sensitive("Ping @support for help") == []


def test_indian_phone_detection_positive_and_negative() -> None:
    """Detect Indian mobile formats and ignore short or non-mobile numbers."""
    for sample in ("98765 43210", "+91-9876543210", "+91 98765-43210", "09876543210"):
        findings = detect_sensitive(f"My number is {sample}")
        assert [f.type for f in findings] == ["PHONE"]
    assert detect_sensitive("Call extension 12345 or 5123456789") == []


def test_aadhaar_detection_positive_and_negative() -> None:
    """Detect 12-digit Aadhaar-like numbers starting 2-9 and ignore starting 0/1."""
    findings = detect_sensitive("ID is 2345 6789 0123")
    assert [f.type for f in findings] == ["AADHAAR"]
    assert redact("ID is 2345-6789-0123") == "ID is [AADHAAR]"
    assert detect_sensitive("Ref 1234 5678 9012") == []


def test_pan_detection_positive_and_negative() -> None:
    """Detect PAN format AAAAA9999A and ignore invalid patterns."""
    assert [f.type for f in detect_sensitive("PAN: ABCDE1234F")] == ["PAN"]
    assert detect_sensitive("Code ABC1234F") == []


def test_ifsc_detection_positive_and_negative() -> None:
    """Detect IFSC format AAAA0XXXXXX and ignore invalid codes."""
    assert [f.type for f in detect_sensitive("IFSC SBIN0001234")] == ["IFSC"]
    assert detect_sensitive("Code SBIN1001234") == []


def test_account_number_requires_context_word() -> None:
    """Detect 9-18 digit account numbers only with context words."""
    findings = detect_sensitive("Please update account 123456789012")
    assert [f.type for f in findings] == ["ACCOUNT"]
    assert redact("Check a/c no: 1234567890") == "Check a/c no: [ACCOUNT]"
    assert detect_sensitive("Ticket 1234567890 is open") == []


def test_card_luhn_positive_and_negative() -> None:
    """Detect 16-digit Luhn-valid card number and reject non-Luhn numbers."""
    # 4111 1111 1111 1111 passes Luhn; 4111 1111 1111 1112 fails Luhn
    assert [f.type for f in detect_sensitive("Card 4111 1111 1111 1111")] == ["CARD"]
    assert detect_sensitive("Card 4111 1111 1111 1112") == []


def test_ordinary_digits_not_flagged() -> None:
    """Order numbers and years must not be flagged as PII."""
    assert detect_sensitive("Order ORD-2026-445566 placed in 2026") == []
    assert redact("Order ORD-2026-445566 placed in 2026") == "Order ORD-2026-445566 placed in 2026"
