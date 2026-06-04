"""Equation/dependency graph visualisation.

Adapted from Sim2DBN/src/visualization.py (graph + heatmap functions).
Produces interactive vis.js HTML and static matplotlib PNGs.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

import networkx as nx
import numpy as np
import pandas as pd

from equation_graph_rca.structure.graph_builder import NODE_COLORS

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Interactive HTML via vis.js
# ---------------------------------------------------------------------------

def plot_graph_interactive(
    G: nx.DiGraph,
    title: str,
    output_path: Path,
    highlight_params: list[str] | None = None,
) -> Path:
    """Render an interactive vis.js network graph to HTML.

    Args:
        G: DiGraph from the structure stage.
        title: Page title.
        output_path: Where to write the .html file.
        highlight_params: Parameter names to highlight with a border.

    Returns:
        Path to the written HTML file.
    """
    nodes_data = []
    edges_data = []
    highlight = set(highlight_params or [])

    for node, attrs in G.nodes(data=True):
        node_type = attrs.get("node_type", "algebraic")
        color = NODE_COLORS.get(node_type, "#cccccc")
        entry: dict = {
            "id": node,
            "label": node,
            "color": {"background": color, "border": "#333"},
            "title": f"{node}\ntype: {node_type}",
            "shape": "dot",
            "size": 12 if node_type == "parameter" else 8,
        }
        if node in highlight:
            entry["color"]["border"] = "#FF0000"
            entry["borderWidth"] = 3
        nodes_data.append(entry)

    for src, dst in G.edges():
        edges_data.append({"from": src, "to": dst, "arrows": "to"})

    html = _render_vis_template(title, json.dumps(nodes_data), json.dumps(edges_data))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")
    logger.info("Graph HTML saved: %s (%d nodes, %d edges)", output_path, len(nodes_data), len(edges_data))
    return output_path


def plot_influence_heatmap(
    table: pd.DataFrame,
    title: str,
    output_path: Path,
    sensor_subset: list[str] | None = None,
) -> Path:
    """Save a seaborn heatmap of the influence table.

    Args:
        table: DataFrame shape (n_params, n_vars); values 0/1.
        title: Figure title.
        output_path: Where to save the PNG.
        sensor_subset: If given, only show these columns.

    Returns:
        Path to the saved PNG.
    """
    import matplotlib.pyplot as plt
    import seaborn as sns

    df = table.copy()
    if sensor_subset:
        cols = [c for c in sensor_subset if c in df.columns]
        df = df[cols]

    fig, ax = plt.subplots(figsize=(min(24, max(8, len(df.columns) * 0.3)), max(6, len(df) * 0.25)))
    sns.heatmap(
        df.astype(float), ax=ax, cmap="Blues", vmin=0, vmax=1,
        linewidths=0.5, linecolor="lightgray",
        xticklabels=True, yticklabels=True,
        cbar_kws={"label": "reachable"},
    )
    ax.set_title(title, fontsize=12)
    ax.set_xlabel("Sensor / Observable Variable")
    ax.set_ylabel("Parameter")
    plt.xticks(rotation=90, fontsize=6)
    plt.yticks(rotation=0, fontsize=6)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    logger.info("Influence heatmap saved: %s", output_path)
    return output_path


# ---------------------------------------------------------------------------
# Minimal vis.js HTML template
# ---------------------------------------------------------------------------

_VIS_TEMPLATE = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>{title}</title>
<script>
// Inline minimal vis-network stub for offline rendering
// Replace with a CDN link for production use
</script>
<style>
  body {{ margin: 0; font-family: sans-serif; }}
  #network {{ width: 100%; height: 90vh; border: 1px solid #ccc; }}
  h2 {{ margin: 8px; }}
</style>
</head>
<body>
<h2>{title}</h2>
<p>Node count: {node_count} &nbsp;|&nbsp; Edge count: {edge_count}</p>
<div id="network"></div>
<script src="https://unpkg.com/vis-network/standalone/umd/vis-network.min.js"></script>
<script>
var nodes = new vis.DataSet({nodes_json});
var edges = new vis.DataSet({edges_json});
var container = document.getElementById("network");
var data = {{ nodes: nodes, edges: edges }};
var options = {{
  layout: {{ improvedLayout: true }},
  physics: {{ stabilization: {{ iterations: 200 }} }},
  edges: {{ smooth: {{ type: "continuous" }} }},
}};
new vis.Network(container, data, options);
</script>
</body>
</html>
"""

def _render_vis_template(title: str, nodes_json: str, edges_json: str) -> str:
    """Render the vis.js HTML template with auto-computed node/edge counts."""
    node_count = len(json.loads(nodes_json))
    edge_count = len(json.loads(edges_json))
    return _VIS_TEMPLATE.format(
        title=title,
        nodes_json=nodes_json,
        edges_json=edges_json,
        node_count=node_count,
        edge_count=edge_count,
    )
