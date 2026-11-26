"""Offline/live evaluation harness comparing router, always-small, and always-large."""

from __future__ import annotations

import csv
import json
import sqlite3
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mmr.adapters.base import AdapterError, Completion, ModelAdapter
from mmr.adapters.mock import MockAdapter
from mmr.adapters.openrouter import OpenRouterAdapter
from mmr.analysis.complexity import complexity_score
from mmr.analysis.language import detect_language
from mmr.analysis.pii import detect_sensitive
from mmr.config import REPO_ROOT, AppConfig, load_config, read_openrouter_api_key
from mmr.policy import compute_simulated_cost_usd, decide_route
from mmr.storage import Storage

STRATEGIES = ("router", "always-small", "always-large")

_CACHE_SCHEMA = """
CREATE TABLE IF NOT EXISTS eval_cache (
    query_id TEXT NOT NULL,
    model_id TEXT NOT NULL,
    answer TEXT NOT NULL,
    prompt_tokens INTEGER NOT NULL,
    completion_tokens INTEGER NOT NULL,
    reasoning_tokens INTEGER NOT NULL,
    total_tokens INTEGER NOT NULL,
    latency_ms INTEGER NOT NULL,
    usage_estimated INTEGER NOT NULL,
    PRIMARY KEY (query_id, model_id)
);
"""


@dataclass(frozen=True)
class EvalQuery:
    """Single evaluation query loaded from CSV."""

    id: str
    text: str
    category: str


@dataclass(frozen=True)
class EvalOutcome:
    """Summary returned by run_evaluation."""

    rows: list[dict[str, Any]]
    summary: list[dict[str, Any]]
    completed_queries: int
    total_queries: int
    remaining_queries: int
    stopped_by_quota: bool
    new_adapter_calls: int
    output_dir: Path
    estimated_comparison: dict[str, Any] | None = None


class EvalCache:
    """SQLite cache keyed by (query_id, model_id) so interrupted runs resume."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(str(self.db_path)) as conn:
            conn.executescript(_CACHE_SCHEMA)

    def get(self, query_id: str, model_id: str) -> dict[str, Any] | None:
        with sqlite3.connect(str(self.db_path)) as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute(
                "SELECT * FROM eval_cache WHERE query_id = ? AND model_id = ?",
                (query_id, model_id),
            ).fetchone()
        return dict(row) if row else None

    def put(
        self,
        *,
        query_id: str,
        model_id: str,
        completion: Completion,
        latency_ms: int,
    ) -> None:
        with sqlite3.connect(str(self.db_path)) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO eval_cache (
                    query_id, model_id, answer, prompt_tokens, completion_tokens,
                    reasoning_tokens, total_tokens, latency_ms, usage_estimated
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    query_id,
                    model_id,
                    completion.text,
                    int(completion.prompt_tokens),
                    int(completion.completion_tokens),
                    int(completion.reasoning_tokens),
                    int(completion.total_tokens),
                    int(latency_ms),
                    int(bool(completion.usage_estimated)),
                ),
            )


def load_eval_queries(csv_path: Path | str) -> list[EvalQuery]:
    """Load evaluation queries from CSV."""
    path = Path(csv_path)
    queries: list[EvalQuery] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            queries.append(
                EvalQuery(
                    id=row["id"].strip(),
                    text=row["text"].strip(),
                    category=row["category"].strip(),
                )
            )
    return queries


def _is_within_results(output_dir: Path) -> bool:
    results_dir = (REPO_ROOT / "results").resolve()
    target = output_dir.resolve()
    return target == results_dir or results_dir in target.parents


def _build_eval_adapter(config: AppConfig) -> ModelAdapter:
    if config.mode == "mock":
        return MockAdapter(tier_by_model={m.id: m.tier for m in config.models})
    api_key = read_openrouter_api_key()
    if not api_key:
        raise AdapterError("auth", "OPENROUTER_API_KEY is required for live evaluation.")
    return OpenRouterAdapter(
        api_key=api_key,
        max_tokens=config.routing.expected_completion_tokens,
    )


def run_evaluation(
    *,
    queries_path: Path | str | None = None,
    output_dir: Path | str | None = None,
    cache_db_path: Path | str | None = None,
    config: AppConfig | None = None,
    storage: Storage | None = None,
    adapter: ModelAdapter | None = None,
    judge: bool = False,
    judge_fn: Callable[[EvalQuery, dict[str, Any]], float] | None = None,
    strategies: tuple[str, ...] | list[str] | None = None,
) -> EvalOutcome:
    """Run selected evaluation strategies across the evaluation set."""
    selected = tuple(dict.fromkeys(strategies)) if strategies is not None else STRATEGIES
    if not selected or any(s not in STRATEGIES for s in selected):
        raise ValueError(f"strategies must be a non-empty subset of {STRATEGIES}")
    cfg = config or load_config()
    q_path = Path(queries_path) if queries_path else (REPO_ROOT / "data" / "eval_queries.csv")
    c_path = Path(cache_db_path) if cache_db_path else (REPO_ROOT / "data" / "eval_cache.db")

    if output_dir is None:
        out_dir = (
            REPO_ROOT / "results"
            if cfg.mode == "live"
            else Path(tempfile.gettempdir()) / "mmr_mock_runs"
        )
    else:
        out_dir = Path(output_dir)

    if cfg.mode == "mock" and _is_within_results(out_dir):
        raise ValueError(
            "Mock mode evaluation refuses to write into results/. "
            "Use a temporary directory in mock mode."
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    queries = load_eval_queries(q_path)
    cache = EvalCache(c_path)
    store = storage or Storage(cfg.database.path)
    active_adapter = adapter or _build_eval_adapter(cfg)

    small_model = cfg.models_for_tier("small")[0]
    large_model = cfg.models_for_tier("large")[0]
    privacy_ids = {m.id for m in cfg.privacy_designated_models()}

    rows: list[dict[str, Any]] = []
    new_calls = 0
    stopped_by_quota = False
    completed_queries = 0

    for q in queries:
        lang = detect_language(q.text)
        findings = detect_sensitive(q.text)
        comp = complexity_score(q.text)
        decision = decide_route(q.text, lang, findings, comp, cfg)

        strategy_models = {
            "router": decision.model_id,
            "always-small": small_model.id,
            "always-large": large_model.id,
        }

        query_rows: list[dict[str, Any]] = []
        for strategy in selected:
            model_id = strategy_models[strategy]
            cached = cache.get(q.id, model_id)
            row_model_id, status, fallback_used = model_id, "ok", False
            if cached is None:
                cands = list(decision.fallback_order) if (strategy == "router" and cfg.fallback.enabled) else [model_id]
                attempts: list[dict[str, Any]] = []
                completion: Completion | None = None
                ans_id: str | None = None
                lat_ms, last_err = 0, ""
                for cand in cands:
                    if cfg.mode == "live" and store.live_attempts_today() + len(attempts) + 1 > cfg.quota.daily_limit - cfg.quota.reserve:
                        stopped_by_quota = True
                        break
                    t0 = time.perf_counter()
                    try:
                        res = active_adapter.complete(cand, q.text, float(cfg.fallback.timeout_seconds))
                        ms = max(1, int((time.perf_counter() - t0) * 1000))
                        lat_ms += ms
                        new_calls += 1
                        if not res.text.strip():
                            attempts.append({"model_id": cand, "status": "error", "error_kind": "bad_response", "latency_ms": ms})
                            last_err = "Model returned empty content"
                            continue
                        completion, ans_id = res, cand
                        attempts.append({"model_id": cand, "status": "ok", "error_kind": None, "latency_ms": ms})
                        break
                    except AdapterError as exc:
                        ms = max(1, int((time.perf_counter() - t0) * 1000))
                        lat_ms += ms
                        new_calls += 1
                        attempts.append({"model_id": cand, "status": "error", "error_kind": exc.kind, "latency_ms": ms})
                        last_err = exc.message
                        if exc.kind in ("auth", "rate_limit"):
                            if cfg.mode == "live":
                                req_id = store.log_request(
                                    mode="live", query=q.text, answer="", language=lang, complexity=comp,
                                    pii_types=[f.type for f in findings], privacy_warning=decision.privacy_warning,
                                    chosen_model=model_id, answering_model=None, tier=cfg.get_model(model_id).tier,
                                    reason=f"Evaluation ({strategy})", prompt_tokens=0, completion_tokens=0,
                                    reasoning_tokens=0, total_tokens=0, usage_estimated=True, latency_ms=lat_ms,
                                    simulated_cost_usd=0.0, reported_cost=None, fallback_used=len(attempts) > 1,
                                    status="error", error=exc.message,
                                )
                                for rec in attempts:
                                    store.log_attempt(request_id=req_id, live=True, **rec)
                            raise
                if stopped_by_quota:
                    break
                fallback_used = len(attempts) > 1
                if completion is not None and ans_id is not None:
                    row_model_id = ans_id
                    if cfg.mode == "live":
                        req_id = store.log_request(
                            mode="live", query=q.text, answer=completion.text, language=lang, complexity=comp,
                            pii_types=[f.type for f in findings], privacy_warning=decision.privacy_warning,
                            chosen_model=model_id, answering_model=ans_id, tier=cfg.get_model(ans_id).tier,
                            reason=f"Evaluation ({strategy})", prompt_tokens=completion.prompt_tokens,
                            completion_tokens=completion.completion_tokens, reasoning_tokens=completion.reasoning_tokens,
                            total_tokens=completion.total_tokens, usage_estimated=completion.usage_estimated,
                            latency_ms=lat_ms,
                            simulated_cost_usd=compute_simulated_cost_usd(completion.prompt_tokens, completion.completion_tokens, cfg.get_model(ans_id)),
                            reported_cost=completion.reported_cost, fallback_used=fallback_used, status="ok",
                        )
                        for rec in attempts:
                            store.log_attempt(request_id=req_id, live=True, **rec)
                    cache.put(query_id=q.id, model_id=ans_id, completion=completion, latency_ms=lat_ms)
                    cached = cache.get(q.id, ans_id)
                else:
                    status = "error"
                    if cfg.mode == "live":
                        req_id = store.log_request(
                            mode="live", query=q.text, answer="", language=lang, complexity=comp,
                            pii_types=[f.type for f in findings], privacy_warning=decision.privacy_warning,
                            chosen_model=model_id, answering_model=None, tier=cfg.get_model(model_id).tier,
                            reason=f"Evaluation ({strategy})", prompt_tokens=0, completion_tokens=0,
                            reasoning_tokens=0, total_tokens=0, usage_estimated=True, latency_ms=lat_ms,
                            simulated_cost_usd=0.0, reported_cost=None, fallback_used=fallback_used,
                            status="error", error=last_err,
                        )
                        for rec in attempts:
                            store.log_attempt(request_id=req_id, live=True, **rec)

            model_cfg = cfg.get_model(row_model_id)
            if cached is not None:
                sim_cost = compute_simulated_cost_usd(int(cached["prompt_tokens"]), int(cached["completion_tokens"]), model_cfg)
                p_tok, c_tok, t_tok, r_lat, ans_text = (
                    int(cached["prompt_tokens"]), int(cached["completion_tokens"]),
                    int(cached["total_tokens"]), int(cached["latency_ms"]), cached["answer"],
                )
            else:
                sim_cost, p_tok, c_tok, t_tok, r_lat, ans_text = 0.0, 0, 0, 0, lat_ms, ""
            row: dict[str, Any] = {
                "query_id": q.id,
                "strategy": strategy,
                "category": q.category,
                "language": lang,
                "chosen_model": model_id,
                "answering_model": row_model_id if status == "ok" else "",
                "tier": model_cfg.tier,
                "fallback_used": fallback_used,
                "status": status,
                "prompt_tokens": p_tok,
                "completion_tokens": c_tok,
                "total_tokens": t_tok,
                "latency_ms": r_lat,
                "simulated_cost_usd": sim_cost,
                "privacy_warning": bool(findings),
                "answer": ans_text,
            }
            if judge and judge_fn is not None:
                row["quality_score"] = float(judge_fn(q, row))
            query_rows.append(row)

        if stopped_by_quota:
            break

        rows.extend(query_rows)
        completed_queries += 1

    summary = _build_summary(
        rows, privacy_ids, strategies=selected, include_quality=bool(judge and judge_fn is not None)
    )
    est_comp = (
        _build_estimated_comparison(rows, small_model, large_model)
        if ("router" in selected and ("always-small" not in selected or "always-large" not in selected))
        else None
    )
    _write_outputs(out_dir, rows, summary, cfg.mode, estimated_comparison=est_comp)

    remaining = len(queries) - completed_queries
    return EvalOutcome(
        rows=rows,
        summary=summary,
        completed_queries=completed_queries,
        total_queries=len(queries),
        remaining_queries=remaining,
        stopped_by_quota=stopped_by_quota,
        new_adapter_calls=new_calls,
        output_dir=out_dir,
        estimated_comparison=est_comp,
    )


def _build_estimated_comparison(
    rows: list[dict[str, Any]],
    small_model: Any,
    large_model: Any,
) -> dict[str, Any]:
    router_rows = [r for r in rows if r["strategy"] == "router"]
    n = len(router_rows)
    small_total = sum(
        compute_simulated_cost_usd(r["prompt_tokens"], r["completion_tokens"], small_model)
        for r in router_rows
    )
    large_total = sum(
        compute_simulated_cost_usd(r["prompt_tokens"], r["completion_tokens"], large_model)
        for r in router_rows
    )
    return {
        "label": "Estimated comparison (simulated)",
        "note": (
            "Computed from router rows' logged prompt and completion tokens repriced with "
            "each model's reference prices; token counts come from the model the router chose. "
            "No latency or quality values."
        ),
        "strategies": [
            {
                "strategy": "always-small (simulated estimate)",
                "estimated_total_simulated_cost_usd": round(small_total, 8),
                "estimated_average_simulated_cost_usd": round(small_total / n, 8) if n else 0.0,
            },
            {
                "strategy": "always-large (simulated estimate)",
                "estimated_total_simulated_cost_usd": round(large_total, 8),
                "estimated_average_simulated_cost_usd": round(large_total / n, 8) if n else 0.0,
            },
        ],
    }


def _build_summary(
    rows: list[dict[str, Any]],
    privacy_ids: set[str],
    *,
    strategies: tuple[str, ...] = STRATEGIES,
    include_quality: bool,
) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    for strategy in strategies:
        s_rows = [r for r in rows if r["strategy"] == strategy]
        count = len(s_rows)
        sensitive_rows = [r for r in s_rows if r["privacy_warning"]]
        priv_hits = sum(1 for r in sensitive_rows if r["chosen_model"] in privacy_ids)
        entry: dict[str, Any] = {
            "strategy": strategy,
            "queries_evaluated": count,
            "completed_count": sum(1 for r in s_rows if r.get("status", "ok") == "ok"),
            "failed_count": sum(1 for r in s_rows if r.get("status", "ok") != "ok"),
            "fallback_count": sum(1 for r in s_rows if r.get("fallback_used")),
            "average_latency_ms": round(sum(r["latency_ms"] for r in s_rows) / count, 2) if count else 0.0,
            "average_simulated_cost_usd": round(sum(r["simulated_cost_usd"] for r in s_rows) / count, 8) if count else 0.0,
            "total_prompt_tokens": sum(r["prompt_tokens"] for r in s_rows),
            "total_completion_tokens": sum(r["completion_tokens"] for r in s_rows),
            "total_tokens": sum(r["total_tokens"] for r in s_rows),
            "sensitive_privacy_share": round(priv_hits / len(sensitive_rows), 4) if sensitive_rows else 0.0,
        }
        if include_quality and count:
            scores = [r["quality_score"] for r in s_rows if "quality_score" in r]
            if scores:
                entry["average_quality_score"] = round(sum(scores) / len(scores), 4)
        summaries.append(entry)
    return summaries


def _write_outputs(
    out_dir: Path,
    rows: list[dict[str, Any]],
    summary: list[dict[str, Any]],
    mode: str,
    *,
    estimated_comparison: dict[str, Any] | None = None,
) -> None:
    payload: dict[str, Any] = {"mode": mode, "strategies": summary}
    if estimated_comparison is not None:
        payload["estimated_comparison_simulated"] = estimated_comparison
    summary_json = out_dir / "eval_summary.json"
    summary_json.write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )

    summary_csv = out_dir / "eval_summary.csv"
    if summary:
        with summary_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
            writer.writeheader()
            writer.writerows(summary)

    rows_csv = out_dir / "eval_rows.csv"
    if rows:
        with rows_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
