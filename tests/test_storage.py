"""Tests for SQLite storage, PII redaction, quota counting, stats, and settings."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from mmr.config import load_config
from mmr.storage import Storage


def test_storage_never_stores_raw_pii(tmp_path: Path) -> None:
    """Verify raw PII in query or answer is redacted before database insertion."""
    db_path = tmp_path / "sub" / "mmr.db"
    store = Storage(db_path)

    req_id = store.log_request(
        mode="mock",
        query="My phone is 98765 43210 and email is test.user@example.org",
        answer="Confirmed update for 98765 43210 and test.user@example.org. " + ("x" * 350),
        language="en",
        complexity=0.2,
        pii_types=["PHONE", "EMAIL"],
        privacy_warning=True,
        chosen_model="nvidia/nemotron-3.5-lightning:free",
        answering_model="nvidia/nemotron-3.5-lightning:free",
        tier="small",
        reason="Sensitive data detected.",
        prompt_tokens=20,
        completion_tokens=40,
        reasoning_tokens=0,
        total_tokens=60,
        usage_estimated=True,
        latency_ms=75,
        simulated_cost_usd=0.0000058,
        reported_cost=None,
        fallback_used=False,
        status="ok",
    )
    assert req_id == 1

    with sqlite3.connect(str(db_path)) as conn:
        raw_rows = conn.execute("SELECT query_redacted, answer_preview FROM requests").fetchall()
    assert len(raw_rows) == 1
    q_stored, a_stored = raw_rows[0]
    assert "98765" not in q_stored
    assert "test.user@example.org" not in q_stored
    assert "[PHONE]" in q_stored
    assert "[EMAIL]" in q_stored
    assert "98765" not in a_stored
    assert "test.user@example.org" not in a_stored
    assert len(a_stored) <= 300


def test_storage_attempts_quota_settings_and_stats(tmp_path: Path) -> None:
    """Verify attempt counting (including failures), settings persistence, and stats."""
    cfg = load_config()
    small = cfg.models_for_tier("small")[0]
    large = cfg.models_for_tier("large")[0]
    privacy_ids = {m.id for m in cfg.privacy_designated_models()}

    store = Storage(tmp_path / "mmr.db")
    r1 = store.log_request(
        mode="live",
        query="Hi",
        answer="Hello",
        language="en",
        complexity=0.1,
        pii_types=[],
        privacy_warning=False,
        chosen_model=small.id,
        answering_model=small.id,
        tier="small",
        reason="Simple query.",
        prompt_tokens=10,
        completion_tokens=20,
        reasoning_tokens=0,
        total_tokens=30,
        usage_estimated=False,
        latency_ms=100,
        simulated_cost_usd=0.0000029,
        reported_cost=0.0,
        fallback_used=False,
        status="ok",
    )
    store.log_attempt(
        request_id=r1, model_id=small.id, status="error", error_kind="rate_limit", latency_ms=50, live=True
    )
    store.log_attempt(
        request_id=r1, model_id=small.id, status="ok", error_kind=None, latency_ms=100, live=True
    )
    store.log_attempt(
        request_id=r1, model_id=small.id, status="ok", error_kind=None, latency_ms=60, live=False
    )

    assert store.live_attempts_today() == 2

    store.set_settings({"complexity_threshold": 0.65, "max_latency_ms": 4500})
    assert store.get_settings() == {"complexity_threshold": 0.65, "max_latency_ms": 4500}

    recent = store.recent_requests(limit=10, offset=0)
    assert len(recent) == 1
    assert recent[0]["id"] == r1

    stats = store.get_stats(small, large, privacy_ids)
    assert stats["total_requests"] == 1
    assert stats["failed_requests"] == 0
    assert stats["total_tokens"] == 30
    assert stats["estimated_all_large_cost_usd"] > stats["estimated_all_small_cost_usd"]


def test_stats_excludes_failed_requests(tmp_path: Path) -> None:
    """Verify failed requests are excluded from aggregates and counted in failed_requests."""
    cfg = load_config()
    small = cfg.models_for_tier("small")[0]
    large = cfg.models_for_tier("large")[0]
    privacy_ids = {m.id for m in cfg.privacy_designated_models()}

    store = Storage(tmp_path / "stats_filter.db")
    store.log_request(
        mode="mock",
        query="Hello",
        answer="Hi there",
        language="en",
        complexity=0.1,
        pii_types=[],
        privacy_warning=False,
        chosen_model=small.id,
        answering_model=small.id,
        tier="small",
        reason="Simple query.",
        prompt_tokens=10,
        completion_tokens=20,
        reasoning_tokens=0,
        total_tokens=30,
        usage_estimated=True,
        latency_ms=100,
        simulated_cost_usd=0.0000029,
        reported_cost=None,
        fallback_used=False,
        status="ok",
    )
    store.log_request(
        mode="mock",
        query="Broken query",
        answer="",
        language="en",
        complexity=0.8,
        pii_types=[],
        privacy_warning=False,
        chosen_model=large.id,
        answering_model=None,
        tier="large",
        reason="Complex query.",
        prompt_tokens=0,
        completion_tokens=0,
        reasoning_tokens=0,
        total_tokens=0,
        usage_estimated=True,
        latency_ms=500,
        simulated_cost_usd=0.0,
        reported_cost=None,
        fallback_used=True,
        status="error",
        error="All model attempts failed",
    )

    stats = store.get_stats(small, large, privacy_ids)
    assert stats["total_requests"] == 1
    assert stats["failed_requests"] == 1
    assert stats["average_latency_ms"] == 100.0
    assert stats["total_tokens"] == 30
    assert stats["fallback_rate"] == 0.0
    assert stats["per_model_counts"] == {small.id: 1}
