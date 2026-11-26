"""SQLite persistence for requests, model attempts, and runtime threshold settings."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from mmr.analysis.pii import redact
from mmr.config import ModelConfig
from mmr.policy import compute_simulated_cost_usd

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS requests (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    mode TEXT NOT NULL,
    query_redacted TEXT NOT NULL,
    answer_preview TEXT NOT NULL DEFAULT '',
    language TEXT NOT NULL,
    complexity REAL NOT NULL,
    pii_types TEXT NOT NULL,
    privacy_warning INTEGER NOT NULL,
    chosen_model TEXT NOT NULL,
    answering_model TEXT,
    tier TEXT NOT NULL,
    reason TEXT NOT NULL,
    prompt_tokens INTEGER NOT NULL,
    completion_tokens INTEGER NOT NULL,
    reasoning_tokens INTEGER NOT NULL,
    total_tokens INTEGER NOT NULL,
    usage_estimated INTEGER NOT NULL,
    latency_ms INTEGER NOT NULL,
    simulated_cost_usd REAL NOT NULL,
    reported_cost REAL,
    fallback_used INTEGER NOT NULL,
    status TEXT NOT NULL,
    error TEXT
);

CREATE TABLE IF NOT EXISTS attempts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    request_id INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    model_id TEXT NOT NULL,
    status TEXT NOT NULL,
    error_kind TEXT,
    latency_ms INTEGER NOT NULL,
    live INTEGER NOT NULL,
    FOREIGN KEY(request_id) REFERENCES requests(id)
);

CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _utc_today_prefix() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


class Storage:
    """SQLite storage manager for router logs and runtime settings."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(_SCHEMA_SQL)

    def log_request(
        self,
        *,
        mode: str,
        query: str,
        answer: str,
        language: str,
        complexity: float,
        pii_types: list[str],
        privacy_warning: bool,
        chosen_model: str,
        answering_model: str | None,
        tier: str,
        reason: str,
        prompt_tokens: int,
        completion_tokens: int,
        reasoning_tokens: int,
        total_tokens: int,
        usage_estimated: bool,
        latency_ms: int,
        simulated_cost_usd: float,
        reported_cost: float | None,
        fallback_used: bool,
        status: str,
        error: str | None = None,
    ) -> int:
        """Insert a redacted request record and return its row id."""
        safe_query = redact(query)
        safe_preview = redact(answer)[:300]
        created_at = _utc_now_iso()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO requests (
                    created_at, mode, query_redacted, answer_preview, language, complexity,
                    pii_types, privacy_warning, chosen_model, answering_model, tier, reason,
                    prompt_tokens, completion_tokens, reasoning_tokens, total_tokens,
                    usage_estimated, latency_ms, simulated_cost_usd, reported_cost,
                    fallback_used, status, error
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    created_at,
                    mode,
                    safe_query,
                    safe_preview,
                    language,
                    float(complexity),
                    json.dumps(pii_types),
                    int(bool(privacy_warning)),
                    chosen_model,
                    answering_model,
                    tier,
                    reason,
                    int(prompt_tokens),
                    int(completion_tokens),
                    int(reasoning_tokens),
                    int(total_tokens),
                    int(bool(usage_estimated)),
                    int(latency_ms),
                    float(simulated_cost_usd),
                    float(reported_cost) if reported_cost is not None else None,
                    int(bool(fallback_used)),
                    status,
                    error,
                ),
            )
            return int(cur.lastrowid)

    def log_attempt(
        self,
        *,
        request_id: int,
        model_id: str,
        status: str,
        error_kind: str | None,
        latency_ms: int,
        live: bool,
    ) -> int:
        """Insert a model attempt record and return its row id."""
        created_at = _utc_now_iso()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO attempts (
                    request_id, created_at, model_id, status, error_kind, latency_ms, live
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    int(request_id),
                    created_at,
                    model_id,
                    status,
                    error_kind,
                    int(latency_ms),
                    int(bool(live)),
                ),
            )
            return int(cur.lastrowid)

    def recent_requests(self, limit: int = 50, offset: int = 0) -> list[dict[str, Any]]:
        """Return recent logged requests ordered newest-first."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM requests
                ORDER BY id DESC
                LIMIT ? OFFSET ?
                """,
                (int(limit), int(offset)),
            ).fetchall()
        results: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["pii_types"] = json.loads(item["pii_types"])
            item["privacy_warning"] = bool(item["privacy_warning"])
            item["usage_estimated"] = bool(item["usage_estimated"])
            item["fallback_used"] = bool(item["fallback_used"])
            results.append(item)
        return results

    def live_attempts_today(self, utc_date: str | None = None) -> int:
        """Count all live-mode attempts (including failed attempts) for a UTC date."""
        day_prefix = utc_date or _utc_today_prefix()
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT COUNT(*) AS cnt FROM attempts
                WHERE live = 1 AND created_at LIKE ?
                """,
                (f"{day_prefix}%",),
            ).fetchone()
        return int(row["cnt"]) if row else 0

    def get_settings(self) -> dict[str, Any]:
        """Return persisted runtime threshold overrides."""
        with self._connect() as conn:
            rows = conn.execute("SELECT key, value FROM settings").fetchall()
        return {row["key"]: json.loads(row["value"]) for row in rows}

    def set_settings(self, updates: dict[str, Any]) -> dict[str, Any]:
        """Persist runtime threshold overrides and return the merged settings."""
        now = _utc_now_iso()
        with self._connect() as conn:
            for key, value in updates.items():
                conn.execute(
                    """
                    INSERT INTO settings (key, value, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(key) DO UPDATE SET
                        value = excluded.value,
                        updated_at = excluded.updated_at
                    """,
                    (key, json.dumps(value), now),
                )
        return self.get_settings()

    def get_stats(
        self,
        small_model: ModelConfig,
        large_model: ModelConfig,
        privacy_model_ids: set[str],
    ) -> dict[str, Any]:
        """Compute aggregate routing, token, latency, and simulated cost statistics over ok requests."""
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM requests WHERE status = 'ok'").fetchall()
            failed_row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM requests WHERE status != 'ok'"
            ).fetchone()

        failed_requests = int(failed_row["cnt"]) if failed_row else 0
        total_requests = len(rows)
        per_model_counts: dict[str, int] = {}
        latency_by_model: dict[str, list[int]] = {}
        total_prompt = 0
        total_completion = 0
        total_reasoning = 0
        total_tokens = 0
        total_latency = 0
        total_sim_cost = 0.0
        sensitive_count = 0
        sensitive_to_privacy = 0
        fallback_count = 0
        est_all_small = 0.0
        est_all_large = 0.0

        for r in rows:
            model_key = r["answering_model"] or r["chosen_model"]
            per_model_counts[model_key] = per_model_counts.get(model_key, 0) + 1
            latency_by_model.setdefault(model_key, []).append(int(r["latency_ms"]))

            p_tok = int(r["prompt_tokens"])
            c_tok = int(r["completion_tokens"])
            r_tok = int(r["reasoning_tokens"])
            total_prompt += p_tok
            total_completion += c_tok
            total_reasoning += r_tok
            total_tokens += int(r["total_tokens"])
            total_latency += int(r["latency_ms"])
            total_sim_cost += float(r["simulated_cost_usd"])

            pii_list = json.loads(r["pii_types"])
            if pii_list:
                sensitive_count += 1
                if model_key in privacy_model_ids:
                    sensitive_to_privacy += 1

            if r["fallback_used"]:
                fallback_count += 1

            est_all_small += compute_simulated_cost_usd(p_tok, c_tok, small_model)
            est_all_large += compute_simulated_cost_usd(p_tok, c_tok, large_model)

        avg_latency = round(total_latency / total_requests, 2) if total_requests else 0.0
        avg_latency_by_model = {
            m: round(sum(vals) / len(vals), 2) for m, vals in latency_by_model.items()
        }
        sensitive_share = (
            round(sensitive_to_privacy / sensitive_count, 4) if sensitive_count else 0.0
        )
        fallback_rate = round(fallback_count / total_requests, 4) if total_requests else 0.0

        return {
            "total_requests": total_requests,
            "failed_requests": failed_requests,
            "per_model_counts": per_model_counts,
            "avg_latency_ms_by_model": avg_latency_by_model,
            "total_prompt_tokens": total_prompt,
            "total_completion_tokens": total_completion,
            "total_reasoning_tokens": total_reasoning,
            "total_tokens": total_tokens,
            "average_latency_ms": avg_latency,
            "total_simulated_cost_usd": round(total_sim_cost, 8),
            "sensitive_requests": sensitive_count,
            "sensitive_privacy_share": sensitive_share,
            "fallback_rate": fallback_rate,
            "estimated_all_small_cost_usd": round(est_all_small, 8),
            "estimated_all_large_cost_usd": round(est_all_large, 8),
        }
