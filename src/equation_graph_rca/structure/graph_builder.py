"""Build influence graphs and tables from OMC equation-adjacency data.

Reused from Sim2DBN/src/graph_builder.py with updated import paths.

The bipartite equation-variable graph is collapsed into a directed
variable-variable influence graph following two rules:
  1. parameter → non-parameter (one-way causal)
  2. non-parameter ↔ non-parameter (bidirectional algebraic coupling)

Transitive reachability then gives the full set of observable variables
that each parameter can affect through any chain of equations.
"""
from __future__ import annotations

import networkx as nx
import pandas as pd

from equation_graph_rca.structure.omc_interface import OMCData, OMCVariable

# ---------------------------------------------------------------------------
# Node colour scheme (shared with visualization)
# ---------------------------------------------------------------------------

NODE_COLORS: dict[str, str] = {
    "parameter":            "#E74C3C",   # red
    "calculated_parameter": "#E67E22",   # orange
    "state":                "#2980B9",   # blue
    "algebraic":            "#85C1E9",   # light blue
    "discrete":             "#F39C12",   # amber
    "constant":             "#27AE60",   # green
    "equation":             "#95A5A6",   # grey
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _classify_omc_variable(
    v: OMCVariable,
    state_var_names: "frozenset[str]" = frozenset(),
) -> str:
    """Map OMC variable metadata to a node_type string."""
    if v.variability == "parameter":
        return "parameter"
    if v.variability == "constant":
        return "constant"
    if v.variability == "discrete":
        return "discrete"
    if v.name in state_var_names:
        return "state"
    return "algebraic"


def _is_parameter_node(node_type: str) -> bool:
    return node_type in ("parameter", "calculated_parameter", "constant")


# ---------------------------------------------------------------------------
# OMC bipartite graph
# ---------------------------------------------------------------------------

def build_omc_bipartite_graph(omc_data: OMCData) -> nx.Graph:
    """Build a bipartite undirected graph from OMC equation-variable adjacency.

    Variable nodes have bipartite=0; equation nodes have bipartite=1.

    Args:
        omc_data: Parsed OMC data from get_omc_data().

    Returns:
        Undirected bipartite Graph.
    """
    B: nx.Graph = nx.Graph()

    all_var_names = {v.name for v in omc_data.variables}
    state_var_names = frozenset(
        v.name for v in omc_data.variables
        if f"der({v.name})" in all_var_names
    )

    for v in omc_data.variables:
        node_type = _classify_omc_variable(v, state_var_names=state_var_names)
        B.add_node(v.name, bipartite=0, node_type=node_type)

    for eq_id, var_names in omc_data.adjacency.equation_to_vars.items():
        eq_node = f"eq_{eq_id}"
        B.add_node(eq_node, bipartite=1, node_type="equation")
        for vn in var_names:
            if not B.has_node(vn):
                B.add_node(vn, bipartite=0, node_type="algebraic")
            B.add_edge(vn, eq_node)

    return B


# ---------------------------------------------------------------------------
# Bipartite → variable-variable collapse
# ---------------------------------------------------------------------------

def collapse_bipartite_to_variable_graph(
    B: nx.Graph,
    omc_data: OMCData,
) -> nx.DiGraph:
    """Collapse a bipartite equation-variable graph into a variable-variable DiGraph.

    Rules:
    - parameter → non-parameter (one-way causal)
    - non-parameter ↔ non-parameter (bidirectional algebraic coupling)

    Args:
        B: Bipartite graph from build_omc_bipartite_graph().
        omc_data: OMC data providing variable metadata.

    Returns:
        Directed variable-to-variable graph.
    """
    G: nx.DiGraph = nx.DiGraph()

    for node, attrs in B.nodes(data=True):
        if attrs.get("bipartite") == 0:
            G.add_node(node, **{k: v for k, v in attrs.items() if k != "bipartite"})

    for eq_node, eq_attrs in B.nodes(data=True):
        if eq_attrs.get("bipartite") != 1:
            continue

        neighbors = list(B.neighbors(eq_node))
        params = [n for n in neighbors if _is_parameter_node(B.nodes[n].get("node_type", ""))]
        non_params = [n for n in neighbors if not _is_parameter_node(B.nodes[n].get("node_type", ""))]

        for p in params:
            for np_var in non_params:
                G.add_edge(p, np_var)

        for i, v1 in enumerate(non_params):
            for v2 in non_params[i + 1:]:
                G.add_edge(v1, v2)
                G.add_edge(v2, v1)

    return G


# ---------------------------------------------------------------------------
# Influence tables
# ---------------------------------------------------------------------------

def build_omc_influence_table(
    G: nx.DiGraph,
    omc_data: OMCData,
) -> pd.DataFrame:
    """Binary parameter-to-variable direct influence table.

    Value [p, v] = 1 if edge p → v exists in G.

    Args:
        G: DiGraph from collapse_bipartite_to_variable_graph().
        omc_data: OMC data providing variable metadata.

    Returns:
        DataFrame shape (n_parameters, n_non_parameter_variables).
    """
    param_nodes = [
        v.name for v in omc_data.variables
        if _classify_omc_variable(v) == "parameter" and v.name in G
    ]
    target_nodes = [
        v.name for v in omc_data.variables
        if _classify_omc_variable(v) not in ("parameter", "constant")
        and v.name in G
    ]
    data = {
        tgt: [1 if G.has_edge(src, tgt) else 0 for src in param_nodes]
        for tgt in target_nodes
    }
    return pd.DataFrame(data, index=param_nodes)


def build_omc_transitive_influence_table(
    G: nx.DiGraph,
    omc_data: OMCData,
) -> pd.DataFrame:
    """Binary parameter-to-variable transitive (multi-hop) influence table.

    Value [p, v] = 1 if v is reachable from p via any path in G.
    Captures indirect effects: pipe.diameter → pipe.m_flow → tank.level.

    Args:
        G: DiGraph from collapse_bipartite_to_variable_graph().
        omc_data: OMC data providing variable metadata.

    Returns:
        DataFrame shape (n_parameters, n_non_parameter_variables).
    """
    param_nodes = [
        v.name for v in omc_data.variables
        if _classify_omc_variable(v) == "parameter" and v.name in G
    ]
    target_nodes = [
        v.name for v in omc_data.variables
        if _classify_omc_variable(v) not in ("parameter", "constant")
        and v.name in G
    ]

    param_descendants: dict[str, set] = {
        p: nx.descendants(G, p) for p in param_nodes
    }

    data = {
        tgt: [1 if tgt in param_descendants[p] else 0 for p in param_nodes]
        for tgt in target_nodes
    }
    return pd.DataFrame(data, index=param_nodes)


# ---------------------------------------------------------------------------
# Graph reduction
# ---------------------------------------------------------------------------

def get_reduced_graph(graph: nx.DiGraph) -> nx.DiGraph:
    """Return a copy of graph with all isolated (degree-0) nodes removed."""
    isolated = [n for n in graph.nodes() if graph.degree(n) == 0]
    reduced = graph.copy()
    reduced.remove_nodes_from(isolated)
    return reduced
