"""Tests for the routing pipeline, fallback behavior, and live-mode quota guard."""

from __future__ import annotations

from pathlib import Path

import pytest

from mmr.adapters.mock import MockAdapter
from mmr.config import AppConfig, load_config
from mmr.router import QuotaError, RoutingError, route_query
from mmr.storage import Storage


def _cfg(tmp_path: Path, mode: str = "mock", daily_limit: int = 50, reserve: int = 3) -> AppConfig:
    data = load_config().model_dump()
    data["mode"] = mode
    data["database"]["path"] = str(tmp_path / "router.db")
    data["quota"]["daily_limit"] = daily_limit
    data["quota"]["reserve"] = reserve
    return AppConfig.model_validate(data)


def test_route_simple_complex_and_sensitive(tmp_path: Path) -> None:
    """Route simple, complex, and sensitive queries to expected tiers."""
    cfg = _cfg(tmp_path)
    store = Storage(cfg.database.path)
    adapter = MockAdapter()

    simple = route_query("Hi, how do I reset my password?", config=cfg, storage=store, adapter=adapter)
    assert simple.tier == "small"
    assert simple.privacy_warning is False
    assert simple.fallback_used is False

    complex_q = (
        "We are seeing a 502 timeout error when integrating the billing API for a "
        "refund dispute on invoice_id 40412. How should we configure retry_backoff "
        "and webhook authentication? Also, what are the legal escalation steps?"
    )
    complex_res = route_query(complex_q, config=cfg, storage=store, adapter=adapter)
    assert complex_res.tier == "large"
    assert complex_res.privacy_warning is False

    sensitive = route_query(
        "My phone is 98765 43210, please help with API error 502 and invoice_id 40412.",
        config=cfg,
        storage=store,
        adapter=adapter,
    )
    assert sensitive.tier == "small"
    assert sensitive.privacy_warning is True
    assert "PHONE" in sensitive.pii_types


def test_fallback_success_and_logging(tmp_path: Path) -> None:
    """Fallback to secondary tier succeeds and logs all attempts."""
    cfg = _cfg(tmp_path)
    store = Storage(cfg.database.path)
    small_id = cfg.models_for_tier("small")[0].id
    large_id = cfg.models_for_tier("large")[0].id

    adapter = MockAdapter(injected_failures={small_id: ["rate_limit"]})
    res = route_query("How do I reset my password?", config=cfg, storage=store, adapter=adapter)
    assert res.model == large_id
    assert res.fallback_used is True
    assert len(res.attempts) == 2
    assert res.attempts[0]["status"] == "error"
    assert res.attempts[0]["error_kind"] == "rate_limit"
    assert res.attempts[1]["status"] == "ok"


def test_sensitive_query_never_falls_back_to_large_model(tmp_path: Path) -> None:
    """Sensitive query fails rather than calling a non-designated model."""
    cfg = _cfg(tmp_path)
    store = Storage(cfg.database.path)
    small_id = cfg.models_for_tier("small")[0].id
    large_id = cfg.models_for_tier("large")[0].id

    adapter = MockAdapter(injected_failures={small_id: ["server", "timeout"]})
    with pytest.raises(RoutingError) as exc_info:
        route_query("Call me on 98765 43210", config=cfg, storage=store, adapter=adapter)

    attempted_models = {a["model_id"] for a in exc_info.value.attempts}
    assert attempted_models == {small_id}
    assert large_id not in attempted_models


def test_auth_error_stops_immediately(tmp_path: Path) -> None:
    """Auth errors must not retry or fall back."""
    cfg = _cfg(tmp_path)
    store = Storage(cfg.database.path)
    small_id = cfg.models_for_tier("small")[0].id

    adapter = MockAdapter(injected_failures={small_id: ["auth"]})
    with pytest.raises(RoutingError) as exc_info:
        route_query("Hi", config=cfg, storage=store, adapter=adapter)
    assert len(exc_info.value.attempts) == 1
    assert exc_info.value.attempts[0]["error_kind"] == "auth"


def test_quota_guard_in_live_mode(tmp_path: Path) -> None:
    """Live mode enforces daily_limit - reserve using logged live attempts."""
    cfg = _cfg(tmp_path, mode="live", daily_limit=5, reserve=2)
    store = Storage(cfg.database.path)
    fake_live_adapter = MockAdapter()

    for _ in range(3):
        res = route_query("Hi", config=cfg, storage=store, adapter=fake_live_adapter)
        assert res.mode == "live"

    with pytest.raises(QuotaError) as exc_info:
        route_query("Hi", config=cfg, storage=store, adapter=fake_live_adapter)
    assert exc_info.value.used == 3
    assert exc_info.value.limit == 5
    assert exc_info.value.reserve == 2
