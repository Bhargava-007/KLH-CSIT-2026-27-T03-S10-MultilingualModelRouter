"""Page renderers for the Streamlit dashboard."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import streamlit as st

from mmr.dashboard.api_client import DashboardApiClient, DashboardApiError


def render_mode_banner(mode: str) -> None:
    """Render the persistent mode notice at the top of every page."""
    if mode == "live":
        with st.container(border=True):
            st.markdown(
                "**Live mode.** Free-tier providers may retain prompts, "
                "so avoid entering real personal data."
            )
    else:
        st.caption("Mock mode. Responses, tokens and costs are simulated.")


def render_chat_page(client: DashboardApiClient) -> None:
    """Render the Chat page with query input, answer, and routing details."""
    with st.container(width=720):
        st.header("Chat")
        st.write("Enter a helpdesk query.")

        with st.form("chat_query_form", clear_on_submit=False):
            query = st.text_area(
                "Helpdesk query",
                placeholder="Enter a helpdesk question in any language...",
                height=110,
                max_chars=2000,
            )
            submitted = st.form_submit_button("Send query", type="primary")

        if submitted:
            if not query.strip():
                st.error("Enter a non-empty query before sending.")
            else:
                try:
                    result = client.route_query(query)
                    st.session_state["last_route_result"] = result
                except DashboardApiError as exc:
                    st.error(str(exc))

        result: dict[str, Any] | None = st.session_state.get("last_route_result")
        if result is None:
            st.caption("No query sent yet.")
            return

        st.divider()
        if result.get("privacy_warning"):
            with st.container(border=True):
                st.markdown(
                    f"**Personal data detected.** Handled by {result.get('model')}. "
                    "Free-tier providers may retain prompts."
                )

        st.subheader("Answer")
        st.write(result.get("answer", ""))

        st.divider()
        st.subheader("Routing details")
        usage = result.get("usage") or {}
        pii_types = result.get("pii_types") or []
        detail_rows = [
            {"Measure": "Model", "Value": str(result.get("model", ""))},
            {"Measure": "Tier", "Value": str(result.get("tier", ""))},
            {"Measure": "Language", "Value": str(result.get("language", ""))},
            {"Measure": "Complexity", "Value": f"{float(result.get('complexity', 0.0)):.2f}"},
            {
                "Measure": "Fallback used",
                "Value": "Yes" if result.get("fallback_used") else "No",
            },
            {
                "Measure": "Tokens",
                "Value": (
                    f"{usage.get('total_tokens', 0)} "
                    f"(prompt {usage.get('prompt_tokens', 0)}, "
                    f"completion {usage.get('completion_tokens', 0)})"
                ),
            },
            {"Measure": "Latency", "Value": f"{result.get('latency_ms', 0)} ms"},
            {
                "Measure": "Simulated cost",
                "Value": f"${float(result.get('simulated_cost_usd', 0.0)):.6f} USD",
            },
            {
                "Measure": "Sensitive data types",
                "Value": ", ".join(pii_types) if pii_types else "None",
            },
            {"Measure": "Reason", "Value": str(result.get("reason", ""))},
        ]
        st.dataframe(detail_rows, width="stretch", hide_index=True)


def render_analytics_page(client: DashboardApiClient) -> None:
    """Render the Analytics page with routing distribution, model breakdown, and cost estimates."""
    st.header("Analytics")

    try:
        stats = client.get_stats()
        eval_summary = client.get_eval_summary()
        cfg = client.get_config()
    except DashboardApiError as exc:
        st.error(str(exc))
        return

    tier_map: dict[str, str] = {
        str(m["id"]): str(m["tier"])
        for m in (cfg.get("models") or [])
        if m.get("id") and m.get("tier")
    }

    total = int(stats.get("total_requests", 0))
    failed = int(stats.get("failed_requests", 0))
    if total == 0:
        st.caption("No requests logged yet. Send a query on the Chat page to populate analytics.")
        if failed > 0:
            st.caption(f"{failed} failed request(s) excluded from these figures.")
    else:
        summary_rows = [
            {"Measure": "Total requests", "Value": str(total)},
            {"Measure": "Average latency", "Value": f"{stats.get('average_latency_ms', 0)} ms"},
            {
                "Measure": "Total simulated cost",
                "Value": f"${float(stats.get('total_simulated_cost_usd', 0.0)):.6f} USD",
            },
            {"Measure": "Total tokens", "Value": str(int(stats.get("total_tokens", 0)))},
            {
                "Measure": "Fallback rate",
                "Value": f"{float(stats.get('fallback_rate', 0.0)) * 100:.1f}%",
            },
            {
                "Measure": "Sensitive queries kept on the privacy-designated model",
                "Value": f"{float(stats.get('sensitive_privacy_share', 0.0)) * 100:.1f}%",
            },
        ]
        st.dataframe(summary_rows, width="stretch", hide_index=True)
        if failed > 0:
            st.caption(f"{failed} failed request(s) excluded from these figures.")

        per_model = stats.get("per_model_counts") or {}
        latency_by_model = stats.get("avg_latency_ms_by_model") or {}
        tier_counts: dict[str, int] = {}
        breakdown_rows: list[dict[str, Any]] = []
        for model_id, count in per_model.items():
            label = tier_map.get(model_id, model_id)
            tier_counts[label] = tier_counts.get(label, 0) + int(count)
            breakdown_rows.append(
                {
                    "Tier": label,
                    "Model": model_id,
                    "Requests": int(count),
                    "Average latency (ms)": latency_by_model.get(model_id, 0),
                }
            )

        if len(tier_counts) > 1:
            st.divider()
            st.subheader("Routing distribution by tier")
            st.bar_chart(tier_counts)

        if breakdown_rows:
            st.divider()
            st.subheader("Model breakdown")
            st.dataframe(breakdown_rows, width="stretch", hide_index=True)

        st.divider()
        st.subheader("Estimated simulated cost comparison")
        st.caption("Estimated from logged token counts and configured reference prices.")
        comparison_rows = [
            {
                "Strategy": "Actual router (simulated)",
                "Estimated simulated cost (USD)": (
                    f"${float(stats.get('total_simulated_cost_usd', 0.0)):.6f}"
                ),
            },
            {
                "Strategy": "Always small (estimated)",
                "Estimated simulated cost (USD)": (
                    f"${float(stats.get('estimated_all_small_cost_usd', 0.0)):.6f}"
                ),
            },
            {
                "Strategy": "Always large (estimated)",
                "Estimated simulated cost (USD)": (
                    f"${float(stats.get('estimated_all_large_cost_usd', 0.0)):.6f}"
                ),
            },
        ]
        st.dataframe(comparison_rows, width="stretch", hide_index=True)

    if eval_summary.get("available") and eval_summary.get("strategies"):
        st.divider()
        st.subheader("Evaluation summary")
        st.caption(f"Source: {eval_summary.get('source_file', 'results/')}")
        st.dataframe(eval_summary["strategies"], width="stretch", hide_index=True)


def _format_utc_timestamp(raw: Any) -> str:
    """Format an ISO-8601 timestamp as 'YYYY-MM-DD HH:MM:SS'."""
    text = str(raw or "")
    if not text:
        return ""
    try:
        return datetime.fromisoformat(text).strftime("%Y-%m-%d %H:%M:%S")
    except ValueError:
        return text[:19].replace("T", " ")


def render_logs_page(client: DashboardApiClient) -> None:
    """Render the Request log page from GET /logs."""
    st.header("Request log")
    st.button("Refresh")

    try:
        data = client.get_logs(limit=50, offset=0)
    except DashboardApiError as exc:
        st.error(str(exc))
        return

    items = data.get("items") or []
    if not items:
        st.caption("No requests recorded yet. Send a query on the Chat page to create a log entry.")
        return

    table_rows = [
        {
            "ID": row.get("id"),
            "Time (UTC)": _format_utc_timestamp(row.get("created_at")),
            "Mode": row.get("mode"),
            "Query (redacted)": row.get("query_redacted"),
            "Language": row.get("language"),
            "Complexity": row.get("complexity"),
            "Tier": row.get("tier"),
            "Model": row.get("answering_model") or row.get("chosen_model"),
            "Tokens": row.get("total_tokens"),
            "Latency (ms)": row.get("latency_ms"),
            "Simulated cost (USD)": row.get("simulated_cost_usd"),
            "Privacy flag": "Yes" if row.get("privacy_warning") else "No",
            "Fallback": "Yes" if row.get("fallback_used") else "No",
        }
        for row in items
    ]
    st.dataframe(table_rows, width="stretch", hide_index=True)


def render_settings_page(client: DashboardApiClient) -> None:
    """Render the Settings page for thresholds, models, and quota status."""
    with st.container(width=720):
        st.header("Settings")

        try:
            cfg = client.get_config()
            quota = client.get_quota()
        except DashboardApiError as exc:
            st.error(str(exc))
            return

        thresholds = cfg.get("thresholds") or {}

        st.subheader("Routing thresholds")
        with st.form("thresholds_form"):
            max_cost = st.number_input(
                "Max simulated cost per query (USD)",
                min_value=0.0001,
                max_value=1.0,
                value=float(thresholds.get("max_cost_per_query_usd", 0.01)),
                step=0.001,
                format="%.4f",
            )
            max_latency = st.number_input(
                "Max expected latency (ms)",
                min_value=100,
                max_value=60000,
                value=int(thresholds.get("max_latency_ms", 5000)),
                step=250,
            )
            complexity_thresh = st.slider(
                "Complexity threshold",
                min_value=0.0,
                max_value=1.0,
                value=float(thresholds.get("complexity_threshold", 0.5)),
                step=0.05,
            )
            keep_sensitive = st.checkbox(
                "Route sensitive queries to privacy-designated model",
                value=bool(thresholds.get("keep_sensitive_on_private_tier", True)),
            )
            saved = st.form_submit_button("Save thresholds", type="primary")

        if saved:
            try:
                client.update_thresholds(
                    {
                        "max_cost_per_query_usd": float(max_cost),
                        "max_latency_ms": int(max_latency),
                        "complexity_threshold": float(complexity_thresh),
                        "keep_sensitive_on_private_tier": bool(keep_sensitive),
                    }
                )
                st.write("Thresholds updated in SQLite settings.")
            except DashboardApiError as exc:
                st.error(str(exc))

        st.divider()
        st.subheader("Configured models")
        models = cfg.get("models") or []
        if models:
            model_rows = [
                {
                    "Model ID": m.get("id"),
                    "Tier": m.get("tier"),
                    "Privacy designated": "Yes" if m.get("privacy_designated") else "No",
                    "Expected latency (ms)": m.get("expected_latency_ms"),
                    "Input price (USD / 1M, simulated)": (
                        f"{float((m.get('reference_price_per_mtok') or {}).get('input', 0.0)):.2f}"
                    ),
                    "Output price (USD / 1M, simulated)": (
                        f"{float((m.get('reference_price_per_mtok') or {}).get('output', 0.0)):.2f}"
                    ),
                }
                for m in models
            ]
            st.dataframe(model_rows, width="stretch", hide_index=True)

        st.divider()
        st.subheader("Daily quota status")
        used = int(quota.get("used", 0))
        limit = int(quota.get("limit", 0))
        reserve = int(quota.get("reserve", 0))
        remaining = int(quota.get("remaining", 0))
        st.write(
            f"{used} of {limit} live requests used today, {reserve} held in reserve, "
            f"{remaining} remaining."
        )
