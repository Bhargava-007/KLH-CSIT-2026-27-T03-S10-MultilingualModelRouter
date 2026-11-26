"""Tests for the FastAPI endpoints."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from mmr.main import app
from mmr.router import QuotaError, RoutingError


@pytest.fixture
def api_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """Provide a TestClient configured with a temporary database in mock mode."""
    monkeypatch.setenv("MMR_MODE", "mock")
    monkeypatch.setenv("MMR_DB_PATH", str(tmp_path / "api_test.db"))
    return TestClient(app)


def test_health_and_openapi_paths(api_client: TestClient) -> None:
    """Verify /health and all required OpenAPI paths exist."""
    res = api_client.get("/health")
    assert res.status_code == 200
    assert res.json() == {"status": "ok"}

    openapi = api_client.get("/openapi.json").json()
    paths = set(openapi["paths"].keys())
    expected = {
        "/health",
        "/route",
        "/logs",
        "/stats",
        "/config",
        "/config/thresholds",
        "/quota",
        "/models/live",
        "/eval/summary",
    }
    assert expected.issubset(paths)


def test_route_logs_stats_and_thresholds(api_client: TestClient) -> None:
    """Verify /route, /logs, /stats, /config, and PUT /config/thresholds."""
    r1 = api_client.post("/route", json={"query": "How do I reset my password?"})
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["tier"] == "small"
    assert d1["mode"] == "mock"
    assert d1["privacy_warning"] is False

    r2 = api_client.post(
        "/route",
        json={"query": "My phone is 98765 43210, please update my account."},
    )
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["privacy_warning"] is True
    assert "PHONE" in d2["pii_types"]

    logs = api_client.get("/logs?limit=10&offset=0")
    assert logs.status_code == 200
    items = logs.json()["items"]
    assert len(items) == 2
    assert "98765" not in items[0]["query_redacted"]

    stats = api_client.get("/stats")
    assert stats.status_code == 200
    sdata = stats.json()
    assert sdata["total_requests"] == 2
    assert sdata["failed_requests"] == 0
    assert "estimated_all_small_cost_usd" in sdata
    assert "estimated_all_large_cost_usd" in sdata

    cfg = api_client.get("/config")
    assert cfg.status_code == 200
    assert cfg.json()["mode"] == "mock"

    upd = api_client.put("/config/thresholds", json={"complexity_threshold": 0.75})
    assert upd.status_code == 200
    assert upd.json()["thresholds"]["complexity_threshold"] == 0.75

    bad_upd = api_client.put("/config/thresholds", json={"complexity_threshold": 1.5})
    assert bad_upd.status_code == 422


def test_route_validation_and_error_mapping(
    api_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify 422 validation, 429 QuotaError, and 502 RoutingError mapping."""
    assert api_client.post("/route", json={"query": "   "}).status_code == 422
    assert api_client.post("/route", json={"query": "a" * 2001}).status_code == 422

    def raise_quota(*args, **kwargs):
        raise QuotaError(used=47, limit=50, reserve=3)

    monkeypatch.setattr("mmr.main.route_query", raise_quota)
    res_429 = api_client.post("/route", json={"query": "Hello"})
    assert res_429.status_code == 429

    def raise_routing(*args, **kwargs):
        raise RoutingError("All failed", attempts=[{"model_id": "m1", "status": "error"}])

    monkeypatch.setattr("mmr.main.route_query", raise_routing)
    res_502 = api_client.post("/route", json={"query": "Hello"})
    assert res_502.status_code == 502
    assert len(res_502.json()["attempts"]) == 1


def test_quota_models_live_and_eval_summary(
    api_client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify /quota, /models/live in mock mode, and /eval/summary."""
    (tmp_path / "results").mkdir()
    monkeypatch.setattr("mmr.main.REPO_ROOT", tmp_path)

    q = api_client.get("/quota")
    assert q.status_code == 200
    assert q.json()["limit"] == 50

    assert api_client.get("/quota?remote=true").status_code == 400
    assert api_client.get("/models/live").status_code == 400

    ev = api_client.get("/eval/summary")
    assert ev.status_code == 200
    assert ev.json()["available"] is False


def test_eval_summary_returns_available_true_when_present(
    api_client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify /eval/summary returns available True when a valid summary JSON exists."""
    res_dir = tmp_path / "results"
    res_dir.mkdir()
    (res_dir / "eval_summary.json").write_text(
        '{"mode": "live", "strategies": [{"strategy": "router"}]}',
        encoding="utf-8",
    )
    monkeypatch.setattr("mmr.main.REPO_ROOT", tmp_path)

    ev = api_client.get("/eval/summary")
    assert ev.status_code == 200
    body = ev.json()
    assert body["available"] is True
    assert body["source_file"] == "eval_summary.json"
    assert len(body["strategies"]) == 1


def test_lifespan_warms_up_language_detector(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify FastAPI lifespan calls detect_language once on startup."""
    calls: list[str] = []

    def spy_detect(text: str) -> str:
        calls.append(text)
        return "en"

    monkeypatch.setattr("mmr.main.detect_language", spy_detect)
    with TestClient(app) as client:
        res = client.get("/health")
        assert res.status_code == 200
    assert len(calls) == 1
