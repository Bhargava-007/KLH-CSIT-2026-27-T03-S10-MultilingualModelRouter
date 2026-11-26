"""CLI entrypoint for running the evaluation harness (`python -m mmr.evaluate`)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from mmr.evaluation import run_evaluation


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments and run evaluation."""
    parser = argparse.ArgumentParser(description="Run multilingual router evaluation.")
    parser.add_argument("--queries", type=Path, default=None, help="Path to evaluation CSV.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Directory for output files.")
    parser.add_argument("--cache-db", type=Path, default=None, help="Path to evaluation cache SQLite DB.")
    parser.add_argument("--judge", action="store_true", help="Enable optional quality scoring.")
    parser.add_argument(
        "--strategies",
        type=str,
        default=None,
        help="Comma-separated strategies to run (router,always-small,always-large).",
    )
    args = parser.parse_args(argv)

    strategies = (
        [s.strip() for s in args.strategies.split(",") if s.strip()]
        if args.strategies
        else None
    )
    outcome = run_evaluation(
        queries_path=args.queries,
        output_dir=args.output_dir,
        cache_db_path=args.cache_db,
        judge=args.judge,
        strategies=strategies,
    )
    print(
        f"Evaluated {outcome.completed_queries}/{outcome.total_queries} queries "
        f"({outcome.new_adapter_calls} new adapter calls). Output: {outcome.output_dir}"
    )
    if outcome.stopped_by_quota:
        print(f"Stopped by quota guard. Queries remaining: {outcome.remaining_queries}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
