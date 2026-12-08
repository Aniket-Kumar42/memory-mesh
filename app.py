"""Streamlit entry point for MemoryMesh."""

from __future__ import annotations

import streamlit as st

from frontend.api_client import MemoryMeshClient
from frontend.views import (
    apply_clean_styles,
    render_conflicts_audit_tab,
    render_graph_tab,
    render_ingest_tab,
    render_query_tab,
    render_sidebar,
)

st.set_page_config(
    page_title="MemoryMesh",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_clean_styles()

st.title("MemoryMesh")
st.caption("Conflict-aware long-term AI memory with temporal validity, provenance, and dependency tracking.")

client = MemoryMeshClient()
health = render_sidebar(client)

if health is None:
    st.info("Start the FastAPI backend to connect the workspace.")
    st.stop()

tab_ingest, tab_query, tab_graph, tab_audit = st.tabs(
    ["Ingest & Demo", "Query & Time Travel", "Memory Graph", "Conflicts & Audit"]
)

with tab_ingest:
    render_ingest_tab(client)

with tab_query:
    render_query_tab(client)

with tab_graph:
    render_graph_tab(client)

with tab_audit:
    render_conflicts_audit_tab(client)
