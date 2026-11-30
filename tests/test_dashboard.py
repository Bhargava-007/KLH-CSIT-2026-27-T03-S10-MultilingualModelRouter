"""Smoke tests for the Streamlit dashboard pages using AppTest and a stubbed API client."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from streamlit.testing.v1 import AppTest

import mmr.dashboard.app as dashboard_app


class _StubApiClient:
    """In-memory stub replacing DashboardApiClient for offline AppTest runs."""

    def __init__(self) -> None:
        self.thresholds: dict[str, Any] = {
            "max_cost_per_query_usd": 0.01,
            "max_latency_ms": 5000,
            "complexity_threshold": 0.5,
            "expected_completion_tokens": 300,
            "keep_sensitive_on_private_tier": True,
        }

    def get_config(self) -> dict[str, Any]:
        return {
            "mode": "mock",
            "thresholds": self.thresholds,
            "models": [
                {
                    "id": "nvidia/nemotron-3.5-lightning:free",
                    "tier": "small",
                    "privacy_designated": True,
                    "expected_latency_ms": 1500,
                    "reference_price_per_mtok": {"input": 0.03, "output": 0.13},
                },
                {
                    "id": "nvidia/nemotron-3-ultra-550b-a55b:free",
                    "tier": "large",
                    "privacy_designated": False,
                    "expected_latency_ms": 4000,
                    "reference_price_per_mtok": {"input": 2.0, "output": 6.0},
                },
            ],
        }

    def route_query(self, query: str) -> dict[str, Any]:
        return {
            "request_id": 1,
            "answer": f"Simulated answer for: {query}",
            "model": "nvidia/nemotron-3.5-lightning:free",
            "tier": "small",
            "language": "en",
            "pii_types": [],
            "privacy_warning": False,
            "complexity": 0.2,
            "reason": "Routed to the small model because complexity is below threshold.",
            "usage": {"prompt_tokens": 5, "completion_tokens": 12, "total_tokens": 17},
            "latency_ms": 65,
            "simulated_cost_usd": 0.000002,
            "fallback_used": False,
            "attempts": [],
            "mode": "mock",
        }

    def get_stats(self) -> dict[str, Any]:
        return {
            "total_requests": 1,
            "failed_requests": 1,
            "per_model_counts": {"nvidia/nemotron-3.5-lightning:free": 1},
            "avg_latency_ms_by_model": {"nvidia/nemotron-3.5-lightning:free": 65.0},
            "total_tokens": 17,
            "average_latency_ms": 65.0,
            "total_simulated_cost_usd": 0.000002,
            "sensitive_privacy_share": 0.0,
            "fallback_rate": 0.0,
            "estimated_all_small_cost_usd": 0.000002,
            "estimated_all_large_cost_usd": 0.000082,
        }

    def get_eval_summary(self) -> dict[str, Any]:
        return {"available": False, "strategies": []}

    def get_logs(self, limit: int = 50, offset: int = 0) -> dict[str, Any]:
        return {
            "items": [
                {
                    "id": 1,
                    "created_at": "2026-11-25T10:00:00+00:00",
                    "mode": "mock",
                    "query_redacted": "How do I reset my password?",
                    "language": "en",
                    "complexity": 0.2,
                    "tier": "small",
                    "answering_model": "nvidia/nemotron-3.5-lightning:free",
                    "total_tokens": 17,
                    "latency_ms": 65,
                    "simulated_cost_usd": 0.000002,
                    "privacy_warning": False,
                    "fallback_used": False,
                }
            ],
            "limit": limit,
            "offset": offset,
        }

    def update_thresholds(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.thresholds.update(payload)
        return {"thresholds": self.thresholds}

    def get_quota(self, remote: bool = False) -> dict[str, Any]:
        return {"mode": "mock", "used": 0, "limit": 50, "reserve": 3, "remaining": 47}


def _app_runner() -> None:
    from mmr.dashboard.app import run_app
    from tests.test_dashboard import _StubApiClient

    run_app(client=_StubApiClient())


def test_dashboard_imports_cleanly() -> None:
    """Dashboard module exposes run_app cleanly."""
    assert callable(dashboard_app.run_app)


def test_dashboard_pages_render_without_exceptions() -> None:
    """Smoke test all four dashboard pages using AppTest with a stubbed API client."""
    at = AppTest.from_function(_app_runner)
    at.run(timeout=45)
    assert not at.exception
    assert any("Mock mode" in cap.value for cap in at.caption)

    for page_name in ("Analytics", "Request log", "Settings", "Chat"):
        at.sidebar.radio[0].set_value(page_name)
        at.run(timeout=45)
        assert not at.exception
        if page_name == "Analytics":
            assert any("1 failed request(s) excluded" in cap.value for cap in at.caption)
        elif page_name == "Request log":
            df = at.dataframe[0].value
            assert df["Privacy flag"].tolist() == ["No"]
            assert df["Fallback"].tolist() == ["No"]
            assert df["Time (UTC)"].tolist() == ["2026-11-25 10:00:00"]

    at.text_area[0].set_value("How do I reset my password?")
    at.button[0].click()
    at.run(timeout=45)
    assert not at.exception
    details_df = at.dataframe[0].value
    assert details_df.loc[details_df["Measure"] == "Complexity", "Value"].iloc[0] == "0.20"


def test_dashboard_runs_without_pythonpath_in_subprocess() -> None:
    """Verify Streamlit AppTest executes app.py from repo root without PYTHONPATH."""
    repo_root = Path(__file__).resolve().parent.parent
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env["MMR_API_URL"] = "http://127.0.0.1:9"

    code = (
        "from streamlit.testing.v1 import AppTest; "
        "at = AppTest.from_file('src/mmr/dashboard/app.py'); "
        "at.run(timeout=45); "
        "excs = [e.value for e in at.exception]; "
        "assert not excs, excs"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"


def test_dashboard_api_client_route_uses_long_timeout(monkeypatch: Any) -> None:
    """Verify route_query uses ROUTE_TIMEOUT_SECONDS while other calls keep DEFAULT_TIMEOUT_SECONDS."""
    import httpx
    from mmr.dashboard.api_client import (
        DEFAULT_TIMEOUT_SECONDS,
        ROUTE_TIMEOUT_SECONDS,
        DashboardApiClient,
    )

    seen_timeouts: list[float] = []

    class _FakeResponse:
        status_code = 200

        def json(self) -> dict[str, Any]:
            return {"ok": True}

    class _FakeClient:
        def __init__(self, *, timeout: float) -> None:
            seen_timeouts.append(timeout)

        def __enter__(self) -> _FakeClient:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def request(self, *args: object, **kwargs: object) -> _FakeResponse:
            return _FakeResponse()

    monkeypatch.setattr(httpx, "Client", _FakeClient)
    client = DashboardApiClient(base_url="http://127.0.0.1:8000")
    client.get_config()
    client.route_query("hello")
    assert seen_timeouts == [DEFAULT_TIMEOUT_SECONDS, ROUTE_TIMEOUT_SECONDS]
    assert ROUTE_TIMEOUT_SECONDS == 120.0
