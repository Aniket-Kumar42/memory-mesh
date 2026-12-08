"""Streamlit workbench views for MemoryMesh."""

from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from frontend.api_client import MemoryMeshClient
from frontend.graph_view import render_memory_graph_html
from utils.config import SOURCE_RELIABILITY_DEFAULTS

ACTION_BADGE_COLORS = {
    "INSERT": "#1e8e3e",
    "REPLACE": "#1a73e8",
    "MODIFY": "#0b8043",
    "COEXIST": "#5f6368",
    "REJECT": "#d93025",
}


def apply_clean_styles() -> None:
    st.markdown(
        """
        <style>
        .block-container { padding-top: 1.5rem; padding-bottom: 2rem; max-width: 1200px; }
        .mm-card {
            border: 1px solid #e0e3e7;
            border-radius: 8px;
            padding: 0.9rem 1.1rem;
            background: #ffffff;
            margin-bottom: 0.75rem;
        }
        .mm-badge {
            display: inline-block;
            padding: 2px 8px;
            border-radius: 4px;
            font-size: 0.78rem;
            font-weight: 600;
            color: #ffffff;
            letter-spacing: 0.02em;
        }
        .mm-muted { color: #5f6368; font-size: 0.86rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar(client: MemoryMeshClient) -> dict | None:
    with st.sidebar:
        st.subheader("System Status")
        health = None
        try:
            health = client.health()
            db_info = health.get("database", {})
            if db_info.get("connected"):
                st.success(f"MySQL connected ({db_info.get('target')})")
            else:
                st.error(f"MySQL disconnected: {db_info.get('detail')}")

            st.caption(f"Reasoning: `{health.get('reasoning_mode')}`")
            st.caption(f"Embeddings: `{health.get('embedding_backend')}`")
            counts = health.get("counts", {})
            col1, col2 = st.columns(2)
            col1.metric("Memories", counts.get("memories", 0))
            col2.metric("Edges", counts.get("edges", 0))
        except Exception as exc:
            st.error("FastAPI backend not reachable")
            st.caption(str(exc))
            st.code("uvicorn backend.main:app --reload --port 8000", language="bash")

        st.divider()
        st.subheader("Conflict Demo")
        st.caption(
            "Loads a scripted sequence covering Python 3.10 -> 3.12 migration, "
            "dependency staleness, environment coexistence, refinement, and rumor rejection."
        )
        col_a, col_b = st.columns(2)
        if col_a.button("Run Demo", use_container_width=True, disabled=health is None):
            try:
                res = client.run_demo(reset_first=True)
                st.session_state["last_demo_results"] = res.get("results", [])
                st.rerun()
            except Exception as exc:
                st.error(str(exc))
        if col_b.button("Clear All", use_container_width=True, disabled=health is None):
            try:
                client.reset_demo()
                st.session_state.pop("last_demo_results", None)
                st.session_state.pop("last_ingest_result", None)
                st.rerun()
            except Exception as exc:
                st.error(str(exc))
    return health


def render_ingest_tab(client: MemoryMeshClient) -> None:
    st.markdown("#### Ingest New Information")

    presets = {
        "Custom input": ("", "manual_input", "user_note", "production"),
        "Initial fact: Server A uses Python 3.10": (
            "Server A uses Python 3.10.",
            "infra-inventory",
            "deployment_log",
            "production",
        ),
        "Dependent fact: Billing Service needs Python 3.10": (
            "Billing Service depends on Python 3.10 on Server A.",
            "service-manifest",
            "documentation",
            "production",
        ),
        "Migration: Server A migrated to Python 3.12": (
            "Server A migrated to Python 3.12.",
            "deploy-pipeline-482",
            "system_telemetry",
            "production",
        ),
        "Context-scoped: Staging uses Python 3.11": (
            "Server A uses Python 3.11 in staging.",
            "staging-ci",
            "deployment_log",
            "staging",
        ),
        "Low-trust conflict: Rumor claims Python 3.10": (
            "Server A still uses Python 3.10.",
            "chat-rumor",
            "unverified_rumor",
            "production",
        ),
    }

    selected_preset = st.selectbox("Quick test scenario", list(presets.keys()))
    p_stmt, p_src, p_type, p_env = presets[selected_preset]

    with st.form("ingest_form", clear_on_submit=False):
        statement = st.text_area(
            "Statement",
            value=p_stmt,
            placeholder="e.g. Server A migrated to Python 3.12.",
            height=80,
        )
        c1, c2, c3, c4 = st.columns([1.2, 1.2, 1.0, 1.0])
        source_id = c1.text_input("Source ID", value=p_src)
        source_types = list(SOURCE_RELIABILITY_DEFAULTS.keys())
        source_type = c2.selectbox(
            "Source Type",
            source_types,
            index=source_types.index(p_type) if p_type in source_types else 0,
        )
        envs = ["global", "production", "staging", "development", "testing"]
        context_env = c3.selectbox(
            "Environment",
            envs,
            index=envs.index(p_env) if p_env in envs else 0,
        )
        confidence = c4.slider("Confidence", 0.1, 1.0, 0.90, 0.05)

        adv1, adv2 = st.columns(2)
        default_rel = SOURCE_RELIABILITY_DEFAULTS.get(source_type, 0.70)
        reliability = adv1.slider("Source Reliability", 0.1, 1.0, float(default_rel), 0.05)
        use_custom_time = adv2.checkbox("Specify custom effective timestamp (UTC)")
        valid_from_iso = None
        if use_custom_time:
            d_col, t_col = st.columns(2)
            d_val = d_col.date_input("Effective date", value=datetime.now(timezone.utc).date())
            t_val = t_col.time_input("Effective time", value=datetime.now(timezone.utc).time().replace(microsecond=0))
            valid_from_iso = datetime.combine(d_val, t_val).isoformat()

        submitted = st.form_submit_button("Evaluate & Store", type="primary")
        if submitted:
            if not statement.strip():
                st.warning("Enter a statement first.")
            else:
                try:
                    res = client.ingest(
                        {
                            "statement": statement.strip(),
                            "source_id": source_id.strip() or "manual_input",
                            "source_type": source_type,
                            "reliability_score": reliability,
                            "confidence": confidence,
                            "context_env": context_env,
                            "valid_from": valid_from_iso,
                        }
                    )
                    st.session_state["last_ingest_result"] = res
                except Exception as exc:
                    st.error(str(exc))

    last = st.session_state.get("last_ingest_result")
    if last:
        _render_decision_card(last)

    demo_results = st.session_state.get("last_demo_results")
    if demo_results:
        st.markdown("#### Demo Execution Trace")
        rows = []
        for idx, item in enumerate(demo_results, start=1):
            mem = item["memory"]
            rows.append(
                {
                    "Step": idx,
                    "Statement": mem["statement"],
                    "Env": mem["context_env"],
                    "Decision": item["action"],
                    "Edge": item.get("edge_type") or "-",
                    "Status": mem["status"],
                    "Affected Dependents": len(item.get("affected_dependents", [])),
                    "Reason": item["reason"],
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def _render_decision_card(res: dict) -> None:
    action = res["action"]
    color = ACTION_BADGE_COLORS.get(action, "#5f6368")
    mem = res["memory"]
    st.markdown(
        f"""
        <div class="mm-card">
            <span class="mm-badge" style="background:{color};">{action}</span>
            <span class="mm-muted" style="margin-left:8px;">
                Edge: <b>{res.get('edge_type') or 'none'}</b> &middot;
                Memory #{mem['id']} ({mem['status']} / {mem['temporal_status']}) &middot;
                Mode: {res.get('evaluation_mode')}
            </span>
            <p style="margin:0.5rem 0 0.25rem 0;"><b>{mem['statement']}</b></p>
            <p class="mm-muted" style="margin:0;">{res['reason']}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    deps = res.get("affected_dependents", [])
    if deps:
        st.warning(
            "Dependent memories flagged for review: "
            + "; ".join(f"#{d['memory_id']} ({d['statement']})" for d in deps)
        )


def render_query_tab(client: MemoryMeshClient) -> None:
    st.markdown("#### Context-Aware & Temporal Retrieval")
    q_col1, q_col2, q_col3 = st.columns([2.2, 1.0, 1.0])
    query_text = q_col1.text_input("Query", value="What Python version does Server A use?")
    env_filter = q_col2.selectbox("Context Environment", ["all", "production", "staging", "development", "global"])
    include_hist = q_col3.checkbox("Include historical", value=False)

    tt_col1, tt_col2, tt_col3 = st.columns([1.1, 1.0, 1.0])
    enable_tt = tt_col1.checkbox("Point-in-time query (Time Travel)", value=False)
    as_of_iso = None
    if enable_tt:
        d_val = tt_col2.date_input("As of date", value=datetime.now(timezone.utc).date(), key="tt_date")
        t_val = tt_col3.time_input("As of time", value=datetime.now(timezone.utc).time().replace(microsecond=0), key="tt_time")
        as_of_iso = datetime.combine(d_val, t_val).isoformat()

    if st.button("Search Memories", type="primary"):
        try:
            resp = client.query(
                {
                    "query": query_text,
                    "context_env": None if env_filter == "all" else env_filter,
                    "as_of": as_of_iso,
                    "include_historical": include_hist,
                    "top_k": 10,
                }
            )
            results = resp.get("results", [])
            if not results:
                st.info("No matching memories for this query and filter.")
            for match in results:
                mem = match["memory"]
                badge_color = "#1e8e3e" if match["valid_at_query_time"] else "#80868b"
                validity_label = "VALID AT QUERY TIME" if match["valid_at_query_time"] else "HISTORICAL / INACTIVE"
                sources = ", ".join(
                    f"{p['source_id']} ({p['source_type']})" for p in mem.get("provenance_records", [])
                )
                st.markdown(
                    f"""
                    <div class="mm-card">
                        <span class="mm-badge" style="background:{badge_color};">{validity_label}</span>
                        <span class="mm-muted" style="margin-left:8px;">
                            #{mem['id']} &middot; Score {match['score']:.2f} &middot;
                            Env: <b>{mem['context_env']}</b> &middot;
                            Status: <b>{mem['status']}</b> &middot;
                            Confidence: {mem['confidence']:.2f}
                        </span>
                        <p style="margin:0.45rem 0 0.2rem 0;"><b>{mem['statement']}</b></p>
                        <p class="mm-muted" style="margin:0;">
                            Valid: {mem['valid_from'][:19]} &rarr; {(mem['valid_to'] or 'present')[:19]} |
                            Provenance: {sources or 'n/a'}
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if mem.get("stale_reason"):
                    st.caption(f"Dependency alert: {mem['stale_reason']}")
        except Exception as exc:
            st.error(str(exc))


def render_graph_tab(client: MemoryMeshClient) -> None:
    st.markdown("#### Interactive Memory Graph")
    f1, f2, f3 = st.columns([1.2, 1.2, 2.0])
    status_filter = f1.selectbox(
        "Filter by status",
        ["all", "active", "superseded", "modified", "disputed", "needs_review", "rejected"],
    )
    env_filter = f2.selectbox(
        "Filter by environment",
        ["all", "production", "staging", "development", "testing", "global"],
        key="graph_env_filter",
    )
    f3.caption(
        "Node border colors: Green = active, Gray = superseded, Blue = modified, "
        "Red = disputed, Amber = needs_review."
    )

    try:
        graph = client.get_graph()
        nodes = graph.get("nodes", [])
        edges = graph.get("edges", [])
        if not nodes:
            st.info("No memories in the graph yet. Add a memory or click 'Run Demo' in the sidebar.")
            return

        html_content = render_memory_graph_html(
            nodes,
            edges,
            status_filter=status_filter,
            env_filter=env_filter,
        )
        components.html(html_content, height=540, scrolling=False)

        with st.expander("Raw Nodes & Edges Table"):
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "ID": n["id"],
                            "Statement": n["statement"],
                            "Env": n["context_env"],
                            "Status": n["status"],
                            "Temporal": n["temporal_status"],
                            "Confidence": n["confidence"],
                            "Valid From": n["valid_from"][:19],
                            "Valid To": (n["valid_to"] or "-")[:19],
                        }
                        for n in nodes
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )
    except Exception as exc:
        st.error(str(exc))


def render_conflicts_audit_tab(client: MemoryMeshClient) -> None:
    st.markdown("#### Flagged Conflicts & Stale Dependencies")
    try:
        conflicts = client.get_conflicts()
        flagged = conflicts.get("flagged_nodes", [])
        if not flagged:
            st.success("No disputed, rejected, or stale dependent memories.")
        else:
            for node in flagged:
                with st.expander(f"#{node['id']} [{node['status']}] {node['statement']}", expanded=True):
                    st.caption(
                        f"Environment: {node['context_env']} | Confidence: {node['confidence']:.2f} | "
                        f"Valid from: {node['valid_from'][:19]}"
                    )
                    if node.get("stale_reason"):
                        st.warning(node["stale_reason"])
                    c1, c2, c3 = st.columns([1.2, 2.2, 1.0])
                    target_status = c1.selectbox(
                        "Set status",
                        ["active", "superseded", "rejected"],
                        key=f"res_status_{node['id']}",
                    )
                    note = c2.text_input(
                        "Resolution note",
                        value="Verified after upstream review",
                        key=f"res_note_{node['id']}",
                    )
                    if c3.button("Apply", key=f"res_btn_{node['id']}"):
                        client.resolve_memory(node["id"], target_status, note)
                        st.rerun()

        st.divider()
        st.markdown("#### Resolution Audit Trail")
        audit_logs = client.get_audit(limit=50)
        if not audit_logs:
            st.info("Audit log is empty.")
        else:
            df = pd.DataFrame(
                [
                    {
                        "Time": a["created_at"][:19],
                        "Action": a["action"],
                        "Incoming Statement": a["incoming_statement"],
                        "Candidate #": a["candidate_memory_id"] or "-",
                        "Result #": a["resulting_memory_id"] or "-",
                        "Dependents Flagged": len(a.get("affected_dependents", [])),
                        "Reason": a["reason"],
                    }
                    for a in audit_logs
                ]
            )
            st.dataframe(df, use_container_width=True, hide_index=True)
    except Exception as exc:
        st.error(str(exc))
