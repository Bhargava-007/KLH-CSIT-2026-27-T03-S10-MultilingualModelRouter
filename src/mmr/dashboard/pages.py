"""Page renderers for the Streamlit dashboard."""

from __future__ import annotations

from typing import Any

import streamlit as st

from mmr.dashboard.api_client import DashboardApiClient, DashboardApiError


def render_mode_banner(mode: str) -> None:
    """Render the persistent mode notice at the top of every page."""
    if mode == "live":
        st.warning(
            "Live mode. Free-tier providers may retain prompts, so avoid entering real personal data."
        )
    else:
        st.info("Mock mode. Responses, tokens and costs are simulated.")


def render_chat_page(client: DashboardApiClient) -> None:
    """Render the Chat page with query input, answer, and routing details."""
    st.header("Chat")
    st.write("Submit a helpdesk query to inspect the model selection, explanation, and simulated cost.")

    with st.form("chat_query_form", clear_on_submit=False):
        query = st.text_area(
            "Helpdesk query",
            placeholder="Enter a helpdesk question in any language...",
            height=110,
            max_chars=2000,
        )
        submitted = st.form_submit_button("Send query")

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
        st.caption("No query sent in this session yet. Enter a query above and select Send query.")
        return

    st.divider()
    if result.get("privacy_warning"):
        st.warning(
            f"This query contained personal data and was handled by {result.get('model')}. "
            "Free-tier providers may retain prompts."
        )

    st.subheader("Answer")
    st.write(result.get("answer", ""))

    st.divider()
    st.subheader("Routing details")
    usage = result.get("usage") or {}
    col1, col2 = st.columns(2)
    with col1:
        st.write(f"**Model and tier:** {result.get('model')} ({result.get('tier')})")
        st.write(f"**Language:** {result.get('language')}")
        st.write(f"**Complexity:** {result.get('complexity')}")
        st.write(f"**Fallback used:** {'Yes' if result.get('fallback_used') else 'No'}")
    with col2:
        st.write(
            f"**Tokens:** {usage.get('total_tokens', 0)} "
            f"(prompt {usage.get('prompt_tokens', 0)}, completion {usage.get('completion_tokens', 0)})"
        )
        st.write(f"**Latency:** {result.get('latency_ms', 0)} ms")
        st.write(f"**Simulated cost:** ${float(result.get('simulated_cost_usd', 0.0)):.6f} USD")
        pii_types = result.get("pii_types") or []
        st.write(f"**Sensitive data types:** {', '.join(pii_types) if pii_types else 'None'}")

    st.write(f"**Reason:** {result.get('reason', '')}")


def render_analytics_page(client: DashboardApiClient) -> None:
    """Render the Analytics page with routing distribution, latency, and cost estimates."""
    st.header("Analytics")

    try:
        stats = client.get_stats()
        eval_summary = client.get_eval_summary()
    except DashboardApiError as exc:
        st.error(str(exc))
        return

    total = int(stats.get("total_requests", 0))
    if total == 0:
        st.info("No requests logged yet. Send a query on the Chat page to populate analytics.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total requests", total)
        c2.metric("Average latency", f"{stats.get('average_latency_ms', 0)} ms")
        c3.metric(
            "Total simulated cost",
            f"${float(stats.get('total_simulated_cost_usd', 0.0)):.6f}",
        )
        c4.metric(
            "Fallback rate",
            f"{float(stats.get('fallback_rate', 0.0)) * 100:.1f}%",
        )

        c5, c6 = st.columns(2)
        c5.metric("Total tokens", int(stats.get("total_tokens", 0)))
        c6.metric(
            "Sensitive queries to designated model",
            f"{float(stats.get('sensitive_privacy_share', 0.0)) * 100:.1f}%",
        )

        st.divider()
        per_model = stats.get("per_model_counts") or {}
        if per_model:
            st.subheader("Routing distribution by model")
            st.bar_chart(per_model)

        latency_by_model = stats.get("avg_latency_ms_by_model") or {}
        if latency_by_model:
            st.subheader("Average latency by model (ms)")
            st.bar_chart(latency_by_model)

        st.divider()
        st.subheader("Estimated simulated cost comparison")
        st.caption("Estimated from logged token counts and configured reference prices.")
        comparison_rows = [
            {
                "Strategy": "Actual router (simulated)",
                "Estimated simulated cost (USD)": float(
                    stats.get("total_simulated_cost_usd", 0.0)
                ),
            },
            {
                "Strategy": "Always small (estimated)",
                "Estimated simulated cost (USD)": float(
                    stats.get("estimated_all_small_cost_usd", 0.0)
                ),
            },
            {
                "Strategy": "Always large (estimated)",
                "Estimated simulated cost (USD)": float(
                    stats.get("estimated_all_large_cost_usd", 0.0)
                ),
            },
        ]
        st.dataframe(comparison_rows, use_container_width=True, hide_index=True)

    if eval_summary.get("available") and eval_summary.get("strategies"):
        st.divider()
        st.subheader("Evaluation summary")
        st.caption(f"Source: {eval_summary.get('source_file', 'results/')}")
        st.dataframe(eval_summary["strategies"], use_container_width=True, hide_index=True)


def render_logs_page(client: DashboardApiClient) -> None:
    """Render the Request log page from GET /logs."""
    col_title, col_btn = st.columns([4, 1])
    with col_title:
        st.header("Request log")
    with col_btn:
        st.button("Refresh")

    try:
        data = client.get_logs(limit=50, offset=0)
    except DashboardApiError as exc:
        st.error(str(exc))
        return

    items = data.get("items") or []
    if not items:
        st.info("No requests recorded yet. Send a query on the Chat page to create a log entry.")
        return

    table_rows = [
        {
            "ID": row.get("id"),
            "Time (UTC)": row.get("created_at"),
            "Mode": row.get("mode"),
            "Query (redacted)": row.get("query_redacted"),
            "Language": row.get("language"),
            "Complexity": row.get("complexity"),
            "Tier": row.get("tier"),
            "Model": row.get("answering_model") or row.get("chosen_model"),
            "Tokens": row.get("total_tokens"),
            "Latency (ms)": row.get("latency_ms"),
            "Simulated cost (USD)": row.get("simulated_cost_usd"),
            "Privacy flag": row.get("privacy_warning"),
            "Fallback": row.get("fallback_used"),
        }
        for row in items
    ]
    st.dataframe(table_rows, use_container_width=True, hide_index=True)


def render_settings_page(client: DashboardApiClient) -> None:
    """Render the Settings page for thresholds, models, and quota status."""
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
        saved = st.form_submit_button("Save thresholds")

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
            st.success("Thresholds updated in SQLite settings.")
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
                "Privacy designated": m.get("privacy_designated"),
                "Expected latency (ms)": m.get("expected_latency_ms"),
                "Input price (USD / 1M, simulated)": (m.get("reference_price_per_mtok") or {}).get("input"),
                "Output price (USD / 1M, simulated)": (m.get("reference_price_per_mtok") or {}).get("output"),
            }
            for m in models
        ]
        st.dataframe(model_rows, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Daily quota status")
    q1, q2, q3, q4 = st.columns(4)
    q1.metric("Live attempts today", int(quota.get("used", 0)))
    q2.metric("Daily limit", int(quota.get("limit", 0)))
    q3.metric("Reserve", int(quota.get("reserve", 0)))
    q4.metric("Remaining", int(quota.get("remaining", 0)))
