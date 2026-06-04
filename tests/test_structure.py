"""Unit tests for Stage 1: structure extraction."""
from __future__ import annotations

import pytest
import numpy as np

from equation_graph_rca.structure.graph_builder import (
    build_omc_bipartite_graph,
    collapse_bipartite_to_variable_graph,
    build_omc_transitive_influence_table,
    get_reduced_graph,
)
from equation_graph_rca.structure.parameter_classifier import (
    classify_parameters, filter_candidates_by_influence,
)
from equation_graph_rca.config.settings import PriorConfig


class TestBipartiteGraph:
    def test_parameter_nodes_present(self, synthetic_omc_data):
        B = build_omc_bipartite_graph(synthetic_omc_data)
        assert "pipe1.diameter" in B.nodes
        assert B.nodes["pipe1.diameter"]["node_type"] == "parameter"

    def test_no_equation_to_parameter_edges_in_variable_graph(self, synthetic_omc_data):
        B = build_omc_bipartite_graph(synthetic_omc_data)
        G = collapse_bipartite_to_variable_graph(B, synthetic_omc_data)
        # Parameters should only have outgoing edges (they are sources)
        for param in ["pipe1.diameter", "pipe2.length", "tank1.area"]:
            if param in G:
                assert G.in_degree(param) == 0, f"Parameter {param} has incoming edge"

    def test_parameter_reaches_observable(self, synthetic_omc_data):
        B = build_omc_bipartite_graph(synthetic_omc_data)
        G = collapse_bipartite_to_variable_graph(B, synthetic_omc_data)
        # pipe1.diameter participates in eq1 with pipe1.m_flow
        assert G.has_edge("pipe1.diameter", "pipe1.m_flow") or G.has_edge("pipe1.diameter", "tank1.level")


class TestTransitiveInfluence:
    def test_transitive_includes_indirect(self, synthetic_omc_data):
        B = build_omc_bipartite_graph(synthetic_omc_data)
        G = collapse_bipartite_to_variable_graph(B, synthetic_omc_data)
        table = build_omc_transitive_influence_table(G, synthetic_omc_data)
        # pipe1.diameter should reach tank1.level (through m_flow)
        if "pipe1.diameter" in table.index and "tank1.level" in table.columns:
            assert table.loc["pipe1.diameter", "tank1.level"] == 1

    def test_table_shape(self, synthetic_omc_data):
        B = build_omc_bipartite_graph(synthetic_omc_data)
        G = collapse_bipartite_to_variable_graph(B, synthetic_omc_data)
        table = build_omc_transitive_influence_table(G, synthetic_omc_data)
        # 3 parameters × non-param observables
        assert table.shape[0] == 3
        assert table.shape[1] >= 3


class TestGetReducedGraph:
    def test_no_isolated_nodes(self, synthetic_omc_data):
        B = build_omc_bipartite_graph(synthetic_omc_data)
        G = collapse_bipartite_to_variable_graph(B, synthetic_omc_data)
        G_red = get_reduced_graph(G)
        for node in G_red.nodes:
            assert G_red.degree(node) > 0


class TestParameterClassifier:
    def test_geometry_classification(self, synthetic_omc_data):
        cfg = PriorConfig()
        result = classify_parameters(["pipe1.diameter"], synthetic_omc_data, cfg, {"pipe1.diameter": 0.1})
        cls = result["pipe1.diameter"]
        assert cls.param_class in ("geometry", "degradation")

    def test_scale_formula(self, synthetic_omc_data):
        cfg = PriorConfig(class_factors={"geometry": 0.05, "degradation": 0.30, "operating": 0.20})
        result = classify_parameters(["pipe1.diameter"], synthetic_omc_data, cfg, {"pipe1.diameter": 0.1})
        cls = result["pipe1.diameter"]
        expected_scale = 0.1 * cfg.class_factors[cls.param_class]
        assert abs(cls.scale - expected_scale) < 1e-10

    def test_fallback_to_degradation(self, synthetic_omc_data):
        cfg = PriorConfig(geometry_patterns=[], operating_patterns=[])
        result = classify_parameters(["pipe1.diameter"], synthetic_omc_data, cfg, {"pipe1.diameter": 0.1})
        assert result["pipe1.diameter"].param_class == "degradation"
