"""HTTP client used by the Streamlit dashboard to talk to the router API."""

from __future__ import annotations

import os
from typing import Any

import httpx

DEFAULT_TIMEOUT_SECONDS = 15.0
ROUTE_TIMEOUT_SECONDS = 120.0


class DashboardApiError(Exception):
    """Raised when the router API returns an error or cannot be reached."""


def get_api_base_url() -> str:
    """Return the configured router API base URL."""
    return os.environ.get("MMR_API_URL", "http://127.0.0.1:8000").rstrip("/")


class DashboardApiClient:
    """Thin HTTP client wrapping router API endpoints via httpx."""

    def __init__(self, base_url: str | None = None, timeout: float = DEFAULT_TIMEOUT_SECONDS) -> None:
        self.base_url = (base_url or get_api_base_url()).rstrip("/")
        self.timeout = timeout

    def _request(
        self,
        method: str,
        path: str,
        *,
        json_body: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        try:
            with httpx.Client(timeout=self.timeout if timeout is None else timeout) as client:
                response = client.request(method, url, json=json_body, params=params)
        except httpx.RequestError as exc:
            raise DashboardApiError(
                f"Could not reach the router API at {self.base_url}. "
                f"Start the API server first ({type(exc).__name__})."
            ) from exc

        try:
            payload = response.json()
        except ValueError as exc:
            raise DashboardApiError(
                f"Router API returned a non-JSON response (HTTP {response.status_code})."
            ) from exc

        if response.status_code >= 400:
            detail = payload.get("detail") if isinstance(payload, dict) else None
            raise DashboardApiError(detail or f"Request failed with HTTP {response.status_code}.")

        if not isinstance(payload, dict):
            raise DashboardApiError("Unexpected response format from router API.")
        return payload

    def get_config(self) -> dict[str, Any]:
        """Fetch current mode, thresholds, and model registry."""
        return self._request("GET", "/config")

    def route_query(self, query: str) -> dict[str, Any]:
        """Submit a helpdesk query to POST /route."""
        return self._request("POST", "/route", json_body={"query": query}, timeout=ROUTE_TIMEOUT_SECONDS)

    def get_stats(self) -> dict[str, Any]:
        """Fetch aggregate statistics from GET /stats."""
        return self._request("GET", "/stats")

    def get_eval_summary(self) -> dict[str, Any]:
        """Fetch evaluation summary from GET /eval/summary."""
        return self._request("GET", "/eval/summary")

    def get_logs(self, limit: int = 50, offset: int = 0) -> dict[str, Any]:
        """Fetch recent redacted request logs from GET /logs."""
        return self._request("GET", "/logs", params={"limit": limit, "offset": offset})

    def update_thresholds(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Update runtime thresholds via PUT /config/thresholds."""
        return self._request("PUT", "/config/thresholds", json_body=payload)

    def get_quota(self, remote: bool = False) -> dict[str, Any]:
        """Fetch daily quota status from GET /quota."""
        params = {"remote": "true"} if remote else None
        return self._request("GET", "/quota", params=params)
