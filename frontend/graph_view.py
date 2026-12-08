"""Interactive PyVis memory graph builder."""

from __future__ import annotations

import html
import textwrap

from pyvis.network import Network

STATUS_COLORS: dict[str, dict[str, str]] = {
    "active": {"background": "#e6f4ea", "border": "#1e8e3e"},
    "superseded": {"background": "#f1f3f4", "border": "#80868b"},
    "modified": {"background": "#e8f0fe", "border": "#1a73e8"},
    "disputed": {"background": "#fce8e6", "border": "#d93025"},
    "needs_review": {"background": "#fef7e0", "border": "#f29900"},
    "rejected": {"background": "#f8f9fa", "border": "#b0b5ba"},
}

EDGE_COLORS: dict[str, str] = {
    "SUPERSEDES": "#1a73e8",
    "MODIFIES": "#0b8043",
    "CONTRADICTS": "#d93025",
    "COEXISTS_WITH": "#5f6368",
    "DEPENDS_ON": "#f29900",
    "CORROBORATES": "#188038",
}


def render_memory_graph_html(
    nodes: list[dict],
    edges: list[dict],
    *,
    status_filter: str = "all",
    env_filter: str = "all",
    height_px: int = 520,
) -> str:
    net = Network(
        height=f"{height_px}px",
        width="100%",
        directed=True,
        bgcolor="#ffffff",
        font_color="#202124",
    )
    net.set_options(
        """
        {
          "layout": {
            "improvedLayout": true
          },
          "physics": {
            "barnesHut": {
              "gravitationalConstant": -4500,
              "springLength": 150,
              "springConstant": 0.04,
              "damping": 0.35
            },
            "stabilization": {
              "iterations": 120
            }
          },
          "interaction": {
            "hover": true,
            "navigationButtons": true
          },
          "edges": {
            "smooth": {
              "type": "curvedCW",
              "roundness": 0.15
            },
            "font": {
              "size": 11,
              "align": "middle"
            }
          }
        }
        """
    )

    visible_ids: set[int] = set()
    for node in nodes:
        if status_filter != "all" and node["status"] != status_filter:
            continue
        if env_filter != "all" and node["context_env"] != env_filter:
            continue
        visible_ids.add(node["id"])

        palette = STATUS_COLORS.get(node["status"], STATUS_COLORS["active"])
        short_label = textwrap.shorten(node["statement"], width=34, placeholder="...")
        label = f"#{node['id']} [{node['status']}]\n{short_label}"

        prov_lines = [
            f"{p['source_id']} ({p['source_type']}, rel={p['reliability_score']:.2f})"
            for p in node.get("provenance_records", [])
        ]
        tooltip = (
            f"<b>#{node['id']} — {html.escape(node['statement'])}</b><br>"
            f"Status: {node['status']} ({node['temporal_status']})<br>"
            f"Context: {node['context_env']} / {node['context_domain']}<br>"
            f"Confidence: {node['confidence']:.2f}<br>"
            f"Valid: {node['valid_from'][:19]} &rarr; {(node['valid_to'] or 'present')[:19]}<br>"
            f"Sources: {html.escape('; '.join(prov_lines) or 'n/a')}"
        )
        if node.get("stale_reason"):
            tooltip += f"<br><b>Alert:</b> {html.escape(node['stale_reason'])}"

        net.add_node(
            node["id"],
            label=label,
            title=tooltip,
            shape="box",
            color={
                "background": palette["background"],
                "border": palette["border"],
                "highlight": {"background": palette["background"], "border": "#202124"},
            },
            borderWidth=2,
            margin=8,
            font={"size": 12, "face": "Inter, -apple-system, sans-serif"},
        )

    for edge in edges:
        if edge["source_memory_id"] not in visible_ids or edge["target_memory_id"] not in visible_ids:
            continue
        rel = edge["relation_type"]
        color = EDGE_COLORS.get(rel, "#5f6368")
        net.add_edge(
            edge["source_memory_id"],
            edge["target_memory_id"],
            label=rel,
            title=edge.get("reason") or rel,
            color=color,
            width=2 if rel in {"SUPERSEDES", "CONTRADICTS", "DEPENDS_ON"} else 1.4,
            dashes=(rel in {"CONTRADICTS", "DEPENDS_ON"}),
            arrows="to",
        )

    return net.generate_html()
