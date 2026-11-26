"""FastAPI application entrypoint and HTTP endpoints for the Multilingual Helpdesk Model Router."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from mmr.adapters.base import AdapterError
from mmr.adapters.openrouter import OpenRouterAdapter
from mmr.analysis.language import detect_language
from mmr.config import REPO_ROOT, AppConfig, load_config, read_openrouter_api_key
from mmr.router import QuotaError, RoutingError, apply_runtime_settings, route_query
from mmr.storage import Storage


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Warm up the language detector once on startup."""
    try:
        detect_language("Warm up language detector.")
    except Exception:
        pass
    yield


app = FastAPI(title="Multilingual Helpdesk Model Router", lifespan=lifespan)


class RouteRequest(BaseModel):
    """Request payload for POST /route."""

    query: str = Field(min_length=1, max_length=2000)

    @field_validator("query")
    @classmethod
    def validate_non_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("query must not be blank")
        return value


class ThresholdUpdateRequest(BaseModel):
    """Validated runtime threshold overrides for PUT /config/thresholds."""

    max_cost_per_query_usd: float | None = Field(default=None, gt=0)
    max_latency_ms: int | None = Field(default=None, gt=0)
    complexity_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    expected_completion_tokens: int | None = Field(default=None, gt=0)
    keep_sensitive_on_private_tier: bool | None = None


def _get_config_and_storage() -> tuple[AppConfig, Storage]:
    cfg = load_config()
    store = Storage(cfg.database.path)
    return cfg, store


@app.get("/health")
def health() -> dict[str, str]:
    """Return service health status."""
    return {"status": "ok"}


@app.post("/route")
def route_endpoint(payload: RouteRequest) -> Any:
    """Analyze, route, execute, and log a helpdesk query."""
    cfg, store = _get_config_and_storage()
    try:
        result = route_query(payload.query, config=cfg, storage=store)
    except QuotaError as exc:
        return JSONResponse(status_code=429, content={"detail": str(exc)})
    except RoutingError as exc:
        return JSONResponse(
            status_code=502,
            content={"detail": str(exc), "attempts": exc.attempts},
        )
    except AdapterError as exc:
        code = 401 if exc.kind == "auth" else 429 if exc.kind == "rate_limit" else 502
        return JSONResponse(status_code=code, content={"detail": exc.message})
    return asdict(result)


@app.get("/logs")
def logs_endpoint(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> dict[str, Any]:
    """Return recent redacted request logs."""
    _, store = _get_config_and_storage()
    return {
        "items": store.recent_requests(limit=limit, offset=offset),
        "limit": limit,
        "offset": offset,
    }


@app.get("/stats")
def stats_endpoint() -> dict[str, Any]:
    """Return aggregate routing, latency, and simulated cost statistics."""
    cfg, store = _get_config_and_storage()
    small = cfg.models_for_tier("small")[0]
    large = cfg.models_for_tier("large")[0]
    privacy_ids = {m.id for m in cfg.privacy_designated_models()}
    return store.get_stats(small, large, privacy_ids)


@app.get("/config")
def config_endpoint() -> dict[str, Any]:
    """Return current mode, effective thresholds, and model registry without secrets."""
    cfg, store = _get_config_and_storage()
    effective = apply_runtime_settings(cfg, store.get_settings())
    return {
        "mode": effective.mode,
        "thresholds": {
            "max_cost_per_query_usd": effective.routing.max_cost_per_query_usd,
            "max_latency_ms": effective.routing.max_latency_ms,
            "complexity_threshold": effective.routing.complexity_threshold,
            "expected_completion_tokens": effective.routing.expected_completion_tokens,
            "keep_sensitive_on_private_tier": effective.privacy.keep_sensitive_on_private_tier,
        },
        "models": [m.model_dump() for m in effective.models],
    }


@app.put("/config/thresholds")
def update_thresholds_endpoint(payload: ThresholdUpdateRequest) -> dict[str, Any]:
    """Persist runtime threshold overrides in SQLite without modifying config.yaml."""
    cfg, store = _get_config_and_storage()
    updates = payload.model_dump(exclude_none=True)
    if updates:
        store.set_settings(updates)
    effective = apply_runtime_settings(cfg, store.get_settings())
    return {
        "thresholds": {
            "max_cost_per_query_usd": effective.routing.max_cost_per_query_usd,
            "max_latency_ms": effective.routing.max_latency_ms,
            "complexity_threshold": effective.routing.complexity_threshold,
            "expected_completion_tokens": effective.routing.expected_completion_tokens,
            "keep_sensitive_on_private_tier": effective.privacy.keep_sensitive_on_private_tier,
        }
    }


@app.get("/quota")
def quota_endpoint(remote: bool = Query(default=False)) -> Any:
    """Return local UTC daily live-attempt quota status and optional remote key info."""
    cfg, store = _get_config_and_storage()
    used = store.live_attempts_today()
    limit = cfg.quota.daily_limit
    reserve = cfg.quota.reserve
    remaining = max(0, limit - reserve - used)
    data: dict[str, Any] = {
        "mode": cfg.mode,
        "used": used,
        "limit": limit,
        "reserve": reserve,
        "remaining": remaining,
    }
    if remote:
        if cfg.mode != "live":
            return JSONResponse(
                status_code=400,
                content={"detail": "Remote quota lookup is only available in live mode."},
            )
        api_key = read_openrouter_api_key()
        if not api_key:
            return JSONResponse(
                status_code=400,
                content={"detail": "OPENROUTER_API_KEY is not configured."},
            )
        try:
            adapter = OpenRouterAdapter(api_key=api_key)
            data["remote"] = adapter.fetch_key_info()
        except AdapterError as exc:
            return JSONResponse(status_code=502, content={"detail": exc.message})
    return data


@app.get("/models/live")
def live_models_endpoint() -> Any:
    """Fetch available models from OpenRouter (live mode only)."""
    cfg, _ = _get_config_and_storage()
    if cfg.mode != "live":
        return JSONResponse(
            status_code=400,
            content={"detail": "Live model listing is only available in live mode."},
        )
    api_key = read_openrouter_api_key()
    if not api_key:
        return JSONResponse(
            status_code=400,
            content={"detail": "OPENROUTER_API_KEY is not configured."},
        )
    try:
        adapter = OpenRouterAdapter(api_key=api_key)
        return {"models": adapter.list_models()}
    except AdapterError as exc:
        return JSONResponse(status_code=502, content={"detail": exc.message})


@app.get("/eval/summary")
def eval_summary_endpoint() -> dict[str, Any]:
    """Return the latest evaluation summary from results/ if present."""
    results_dir = REPO_ROOT / "results"
    if not results_dir.exists():
        return {"available": False, "strategies": []}
    json_files = sorted(results_dir.glob("*summary*.json"))
    if not json_files:
        json_files = sorted(results_dir.glob("*.json"))
    if not json_files:
        return {"available": False, "strategies": []}
    latest = json_files[-1]
    try:
        content = json.loads(latest.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"available": False, "strategies": []}
    if isinstance(content, dict):
        content.setdefault("available", True)
        content.setdefault("source_file", latest.name)
        return content
    return {"available": True, "source_file": latest.name, "strategies": content}
