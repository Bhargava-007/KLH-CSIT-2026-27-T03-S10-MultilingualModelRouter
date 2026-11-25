"""End-to-end routing pipeline with quota guard, fallback execution, and logging."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from mmr.adapters.base import AdapterError, ModelAdapter
from mmr.adapters.mock import MockAdapter
from mmr.adapters.openrouter import OpenRouterAdapter
from mmr.analysis.complexity import complexity_score
from mmr.analysis.language import detect_language
from mmr.analysis.pii import detect_sensitive
from mmr.config import AppConfig, load_config, read_openrouter_api_key
from mmr.policy import compute_simulated_cost_usd, decide_route
from mmr.storage import Storage

_RETRYABLE_ERROR_KINDS = frozenset(
    {"rate_limit", "timeout", "server", "network", "bad_response"}
)


class QuotaError(Exception):
    """Raised when live-mode daily quota reserve would be exceeded."""

    def __init__(self, used: int, limit: int, reserve: int) -> None:
        self.used = used
        self.limit = limit
        self.reserve = reserve
        super().__init__(
            f"Daily live quota reached: {used} of {limit} requests used "
            f"(reserve of {reserve} requests must remain)."
        )


class RoutingError(Exception):
    """Raised when all eligible model attempts fail."""

    def __init__(self, message: str, attempts: list[dict[str, Any]]) -> None:
        self.attempts = attempts
        super().__init__(message)


@dataclass(frozen=True)
class RouteResult:
    """Complete result returned by the routing pipeline."""

    request_id: int
    answer: str
    model: str
    tier: str
    chosen_model: str
    language: str
    pii_types: list[str]
    privacy_warning: bool
    complexity: float
    reason: str
    usage: dict[str, Any]
    latency_ms: int
    simulated_cost_usd: float
    fallback_used: bool
    attempts: list[dict[str, Any]]
    mode: str


def apply_runtime_settings(config: AppConfig, settings: dict[str, Any]) -> AppConfig:
    """Merge persisted threshold overrides into a copy of AppConfig."""
    if not settings:
        return config
    data = config.model_dump()
    for key in (
        "max_cost_per_query_usd",
        "max_latency_ms",
        "complexity_threshold",
        "expected_completion_tokens",
    ):
        if key in settings:
            data["routing"][key] = settings[key]
    if "keep_sensitive_on_private_tier" in settings:
        data["privacy"]["keep_sensitive_on_private_tier"] = settings[
            "keep_sensitive_on_private_tier"
        ]
    return AppConfig.model_validate(data)


def _build_adapter(config: AppConfig) -> ModelAdapter:
    if config.mode == "mock":
        tier_map = {m.id: m.tier for m in config.models}
        return MockAdapter(tier_by_model=tier_map)
    api_key = read_openrouter_api_key()
    if not api_key:
        raise AdapterError(
            "auth",
            "OPENROUTER_API_KEY is required in live mode. Set it in .env or the environment.",
        )
    return OpenRouterAdapter(
        api_key=api_key,
        max_tokens=config.routing.expected_completion_tokens,
    )


def route_query(
    query: str,
    *,
    config: AppConfig | None = None,
    storage: Storage | None = None,
    adapter: ModelAdapter | None = None,
) -> RouteResult:
    """Execute the full routing pipeline for a single helpdesk query."""
    total_start = time.perf_counter()
    base_cfg = config or load_config()
    store = storage or Storage(base_cfg.database.path)
    effective_cfg = apply_runtime_settings(base_cfg, store.get_settings())

    language = detect_language(query)
    findings = detect_sensitive(query)
    pii_types = list(dict.fromkeys(f.type for f in findings))
    complexity = complexity_score(query)
    decision = decide_route(query, language, findings, complexity, effective_cfg)

    is_live = effective_cfg.mode == "live"
    if is_live:
        used_today = store.live_attempts_today()
        if used_today + 1 > effective_cfg.quota.daily_limit - effective_cfg.quota.reserve:
            raise QuotaError(
                used=used_today,
                limit=effective_cfg.quota.daily_limit,
                reserve=effective_cfg.quota.reserve,
            )

    active_adapter = adapter or _build_adapter(effective_cfg)
    candidates = (
        list(decision.fallback_order)
        if effective_cfg.fallback.enabled
        else [decision.model_id]
    )

    attempt_records: list[dict[str, Any]] = []
    completion = None
    answering_model_id: str | None = None

    for idx, model_id in enumerate(candidates):
        attempt_start = time.perf_counter()
        try:
            completion = active_adapter.complete(
                model_id,
                query,
                float(effective_cfg.fallback.timeout_seconds),
            )
            attempt_ms = max(1, int((time.perf_counter() - attempt_start) * 1000))
            attempt_records.append(
                {
                    "attempt": idx + 1,
                    "model_id": model_id,
                    "status": "ok",
                    "error_kind": None,
                    "latency_ms": attempt_ms,
                }
            )
            answering_model_id = model_id
            break
        except AdapterError as exc:
            attempt_ms = max(1, int((time.perf_counter() - attempt_start) * 1000))
            attempt_records.append(
                {
                    "attempt": idx + 1,
                    "model_id": model_id,
                    "status": "error",
                    "error_kind": exc.kind,
                    "latency_ms": attempt_ms,
                }
            )
            if exc.kind == "auth" or exc.kind not in _RETRYABLE_ERROR_KINDS:
                break

    total_latency_ms = max(1, int((time.perf_counter() - total_start) * 1000))

    if completion is None or answering_model_id is None:
        req_id = store.log_request(
            mode=effective_cfg.mode,
            query=query,
            answer="",
            language=language,
            complexity=complexity,
            pii_types=pii_types,
            privacy_warning=decision.privacy_warning,
            chosen_model=decision.model_id,
            answering_model=None,
            tier=decision.tier,
            reason=decision.reason,
            prompt_tokens=0,
            completion_tokens=0,
            reasoning_tokens=0,
            total_tokens=0,
            usage_estimated=True,
            latency_ms=total_latency_ms,
            simulated_cost_usd=0.0,
            reported_cost=None,
            fallback_used=len(attempt_records) > 1,
            status="error",
            error="All model attempts failed",
        )
        for rec in attempt_records:
            store.log_attempt(
                request_id=req_id,
                model_id=rec["model_id"],
                status=rec["status"],
                error_kind=rec["error_kind"],
                latency_ms=rec["latency_ms"],
                live=is_live,
            )
        raise RoutingError(
            "All eligible model attempts failed.",
            attempts=attempt_records,
        )

    answering_cfg = effective_cfg.get_model(answering_model_id)
    simulated_cost = compute_simulated_cost_usd(
        completion.prompt_tokens,
        completion.completion_tokens,
        answering_cfg,
    )
    fallback_used = len(attempt_records) > 1

    req_id = store.log_request(
        mode=effective_cfg.mode,
        query=query,
        answer=completion.text,
        language=language,
        complexity=complexity,
        pii_types=pii_types,
        privacy_warning=decision.privacy_warning,
        chosen_model=decision.model_id,
        answering_model=answering_model_id,
        tier=answering_cfg.tier,
        reason=decision.reason,
        prompt_tokens=completion.prompt_tokens,
        completion_tokens=completion.completion_tokens,
        reasoning_tokens=completion.reasoning_tokens,
        total_tokens=completion.total_tokens,
        usage_estimated=completion.usage_estimated,
        latency_ms=total_latency_ms,
        simulated_cost_usd=simulated_cost,
        reported_cost=completion.reported_cost,
        fallback_used=fallback_used,
        status="ok",
    )
    for rec in attempt_records:
        store.log_attempt(
            request_id=req_id,
            model_id=rec["model_id"],
            status=rec["status"],
            error_kind=rec["error_kind"],
            latency_ms=rec["latency_ms"],
            live=is_live,
        )

    return RouteResult(
        request_id=req_id,
        answer=completion.text,
        model=answering_model_id,
        tier=answering_cfg.tier,
        chosen_model=decision.model_id,
        language=language,
        pii_types=pii_types,
        privacy_warning=decision.privacy_warning,
        complexity=complexity,
        reason=decision.reason,
        usage={
            "prompt_tokens": completion.prompt_tokens,
            "completion_tokens": completion.completion_tokens,
            "reasoning_tokens": completion.reasoning_tokens,
            "total_tokens": completion.total_tokens,
            "usage_estimated": completion.usage_estimated,
            "reported_cost": completion.reported_cost,
        },
        latency_ms=total_latency_ms,
        simulated_cost_usd=simulated_cost,
        fallback_used=fallback_used,
        attempts=attempt_records,
        mode=effective_cfg.mode,
    )
