"""Tests for query complexity estimator."""

from __future__ import annotations

from mmr.analysis.complexity import complexity_score


def test_complexity_bounds_and_determinism() -> None:
    """Scores stay within [0.0, 1.0] and are deterministic."""
    assert complexity_score("") == 0.0
    assert complexity_score("   ") == 0.0
    sample = "How do I configure the webhook API to handle 502 timeout errors?"
    s1 = complexity_score(sample)
    s2 = complexity_score(sample)
    assert s1 == s2
    assert 0.0 <= s1 <= 1.0


def test_complexity_monotonic_sanity() -> None:
    """Short greeting scores lower than a long multi-part technical question."""
    short_greeting = complexity_score("Hi there")
    simple_question = complexity_score("How do I reset my password?")
    complex_question = complexity_score(
        "We are seeing a 502 timeout error when integrating the billing API for a "
        "refund dispute on invoice_id 40412. How should we configure retry_backoff "
        "and webhook authentication? Also, what are the legal escalation steps?"
    )
    assert short_greeting < simple_question < complex_question
    assert complex_question >= 0.5
