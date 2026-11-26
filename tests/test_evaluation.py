"""Tests for the evaluation harness, caching, quota stop/resume, and mock safety."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mmr.adapters.mock import MockAdapter
from mmr.config import REPO_ROOT, AppConfig, load_config
from mmr.evaluation import run_evaluation
from mmr.storage import Storage


def _write_4_query_csv(path: Path) -> Path:
    path.write_text(
        "\n".join(
            [
                "id,text,category",
                "Q1,How do I reset my password?,simple",
                "Q2,मेरा पासवर्ड रीसेट करने में मदद करें।,simple",
                "Q3,We have a 502 timeout error in the billing API for a refund dispute on invoice_id 40412. How do we configure retry_backoff?,complex",
                "Q4,My phone is 98765 43210 please update my account.,sensitive",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def _cfg(tmp_path: Path, mode: str = "mock", daily_limit: int = 50, reserve: int = 3) -> AppConfig:
    data = load_config().model_dump()
    data["mode"] = mode
    data["database"]["path"] = str(tmp_path / "eval_store.db")
    data["quota"]["daily_limit"] = daily_limit
    data["quota"]["reserve"] = reserve
    return AppConfig.model_validate(data)


def test_eval_end_to_end_and_cache_reuse(tmp_path: Path) -> None:
    """Run 4 queries end-to-end and verify second run makes zero new adapter calls."""
    csv_path = _write_4_query_csv(tmp_path / "queries.csv")
    cache_db = tmp_path / "cache.db"
    out_dir = tmp_path / "out"
    cfg = _cfg(tmp_path, mode="mock")

    out1 = run_evaluation(
        queries_path=csv_path,
        output_dir=out_dir,
        cache_db_path=cache_db,
        config=cfg,
        adapter=MockAdapter(),
    )
    assert out1.completed_queries == 4
    assert out1.remaining_queries == 0
    assert out1.new_adapter_calls == 8  # 4 queries * 2 unique models (router reuses cache)
    assert (out_dir / "eval_summary.json").exists()
    assert (out_dir / "eval_summary.csv").exists()
    assert (out_dir / "eval_rows.csv").exists()

    summary_data = json.loads((out_dir / "eval_summary.json").read_text(encoding="utf-8"))
    assert len(summary_data["strategies"]) == 3
    for row in out1.rows:
        assert "quality_score" not in row

    out2 = run_evaluation(
        queries_path=csv_path,
        output_dir=out_dir,
        cache_db_path=cache_db,
        config=cfg,
        adapter=MockAdapter(),
    )
    assert out2.completed_queries == 4
    assert out2.new_adapter_calls == 0


def test_eval_quota_stop_and_resume(tmp_path: Path) -> None:
    """Stop cleanly on quota guard and resume with higher quota."""
    csv_path = _write_4_query_csv(tmp_path / "queries.csv")
    cache_db = tmp_path / "cache.db"
    out_dir = tmp_path / "out_live"
    cfg1 = _cfg(tmp_path, mode="live", daily_limit=5, reserve=1)  # 4 live calls allowed (2 queries)
    store = Storage(cfg1.database.path)

    out1 = run_evaluation(
        queries_path=csv_path,
        output_dir=out_dir,
        cache_db_path=cache_db,
        config=cfg1,
        storage=store,
        adapter=MockAdapter(),
    )
    assert out1.stopped_by_quota is True
    assert out1.completed_queries == 2
    assert out1.remaining_queries == 2
    assert out1.new_adapter_calls == 4

    cfg2 = _cfg(tmp_path, mode="live", daily_limit=20, reserve=1)
    out2 = run_evaluation(
        queries_path=csv_path,
        output_dir=out_dir,
        cache_db_path=cache_db,
        config=cfg2,
        storage=store,
        adapter=MockAdapter(),
    )
    assert out2.stopped_by_quota is False
    assert out2.completed_queries == 4
    assert out2.remaining_queries == 0
    assert out2.new_adapter_calls == 4


def test_eval_mock_mode_refuses_results_dir(tmp_path: Path) -> None:
    """Mock mode must refuse to write into results/."""
    csv_path = _write_4_query_csv(tmp_path / "queries.csv")
    cfg = _cfg(tmp_path, mode="mock")
    with pytest.raises(ValueError, match="results/"):
        run_evaluation(
            queries_path=csv_path,
            output_dir=REPO_ROOT / "results",
            cache_db_path=tmp_path / "cache.db",
            config=cfg,
            adapter=MockAdapter(),
        )


def test_eval_router_only_and_estimated_comparison(tmp_path: Path) -> None:
    """Router-only run emits only router rows plus simulated estimated comparison."""
    csv_path = _write_4_query_csv(tmp_path / "queries.csv")
    out_dir = tmp_path / "router_only"
    cfg = _cfg(tmp_path, mode="mock")

    out = run_evaluation(
        queries_path=csv_path,
        output_dir=out_dir,
        cache_db_path=tmp_path / "cache_ro.db",
        config=cfg,
        adapter=MockAdapter(),
        strategies=("router",),
    )
    assert {r["strategy"] for r in out.rows} == {"router"}
    assert [s["strategy"] for s in out.summary] == ["router"]
    assert out.estimated_comparison is not None
    assert "simulated" in out.estimated_comparison["label"].lower()

    summary_json = json.loads((out_dir / "eval_summary.json").read_text(encoding="utf-8"))
    assert "estimated_comparison_simulated" in summary_json
    assert [s["strategy"] for s in summary_json["strategies"]] == ["router"]

    default_out = run_evaluation(
        queries_path=csv_path,
        output_dir=tmp_path / "all_three",
        cache_db_path=tmp_path / "cache_all.db",
        config=cfg,
        adapter=MockAdapter(),
    )
    assert [s["strategy"] for s in default_out.summary] == ["router", "always-small", "always-large"]


def test_eval_records_empty_model_answer_and_completes(tmp_path: Path) -> None:
    """Empty or missing model content is recorded as a failed attempt without aborting."""
    from mmr.adapters.base import AdapterError, Completion

    class EmptyFirstAdapter(MockAdapter):
        def complete(self, model_id: str, query: str, timeout_seconds: float) -> Completion:
            if "98765" in query:
                return Completion(text="", prompt_tokens=10, completion_tokens=10, total_tokens=20)
            if "reset my password" in query and "lightning" in model_id:
                raise AdapterError("bad_response", "OpenRouter response missing message content")
            return super().complete(model_id, query, timeout_seconds)

    csv_path = _write_4_query_csv(tmp_path / "queries.csv")
    out_dir = tmp_path / "empty_out"
    cfg = _cfg(tmp_path, mode="mock")

    out = run_evaluation(
        queries_path=csv_path,
        output_dir=out_dir,
        cache_db_path=tmp_path / "cache_empty.db",
        config=cfg,
        adapter=EmptyFirstAdapter(),
        strategies=("router",),
    )
    assert out.completed_queries == 4
    by_id = {r["query_id"]: r for r in out.rows}
    assert by_id["Q1"]["status"] == "ok" and by_id["Q1"]["fallback_used"] is True
    assert by_id["Q4"]["status"] == "error" and by_id["Q4"]["fallback_used"] is True
    assert out.summary[0]["completed_count"] == 3
    assert out.summary[0]["failed_count"] == 1
    assert out.summary[0]["fallback_count"] == 2
