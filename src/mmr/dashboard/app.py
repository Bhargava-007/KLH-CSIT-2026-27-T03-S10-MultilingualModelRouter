"""Streamlit dashboard entrypoint for the Multilingual Helpdesk Model Router."""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure src/ is on sys.path when launched directly via `streamlit run`.
_SRC_DIR = str(Path(__file__).resolve().parents[2])
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import streamlit as st

from mmr.dashboard.api_client import DashboardApiClient, DashboardApiError
from mmr.dashboard.pages import (
    render_analytics_page,
    render_chat_page,
    render_logs_page,
    render_mode_banner,
    render_settings_page,
)

PAGES = ("Chat", "Analytics", "Request log", "Settings")


def run_app(client: DashboardApiClient | None = None) -> None:
    """Render the Streamlit dashboard."""
    st.set_page_config(
        page_title="Multilingual Helpdesk Model Router",
        layout="wide",
    )

    api_client = client or DashboardApiClient()

    mode = "mock"
    try:
        cfg = api_client.get_config()
        mode = str(cfg.get("mode", "mock"))
    except DashboardApiError as exc:
        st.error(str(exc))

    render_mode_banner(mode)

    st.sidebar.write("Helpdesk model router")
    page = st.sidebar.radio("Navigation", PAGES, label_visibility="collapsed")

    if page == "Chat":
        render_chat_page(api_client)
    elif page == "Analytics":
        render_analytics_page(api_client)
    elif page == "Request log":
        render_logs_page(api_client)
    elif page == "Settings":
        render_settings_page(api_client)


if __name__ == "__main__":
    run_app()
