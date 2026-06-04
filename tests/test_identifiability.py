"""Unit tests for Stage 7: equivalence class detection."""
from __future__ import annotations

import numpy as np
import pytest

from equation_graph_rca.identifiability.collinearity import (
    build_collinearity_matrix, detect_equivalence_classes,
)
from equation_graph_rca.config.settings import IdentifiabilityConfig


class TestCollinearityMatrix:
    def test_identical_columns_have_cosine_one(self):
        v = np.random.default_rng(0).normal(0, 1, (100, 1))
        S = np.column_stack([v, v])
        C = build_collinearity_matrix(S, ["p0", "p1"])
        assert abs(C[0, 1] - 1.0) < 1e-6

    def test_orthogonal_columns_have_cosine_near_zero(self):
        n = 1000
        rng = np.random.default_rng(1)
        v1 = rng.normal(0, 1, n)
        v2 = rng.normal(0, 1, n)
        v2 -= v1 * (v1 @ v2) / (v1 @ v1)   # Gram-Schmidt orthogonalise
        S = np.column_stack([v1, v2])
        C = build_collinearity_matrix(S, ["p0", "p1"])
        assert abs(C[0, 1]) < 0.05

    def test_diagonal_is_one(self):
        S = np.random.default_rng(2).normal(0, 1, (50, 4))
        C = build_collinearity_matrix(S, [f"p{i}" for i in range(4)])
        np.testing.assert_allclose(np.diag(C), 1.0, atol=1e-6)


class TestEquivalenceClasses:
    def test_identical_columns_grouped(self):
        v = np.random.default_rng(0).normal(0, 1, (100, 1))
        S = np.column_stack([v, v, np.random.default_rng(1).normal(0, 1, 100)])
        cfg = IdentifiabilityConfig(collinearity_threshold=0.99)
        classes, _ = detect_equivalence_classes(S, ["p0", "p1", "p2"], cfg)
        non_trivial = [c for c in classes if len(c.members) > 1]
        assert len(non_trivial) == 1
        assert set(non_trivial[0].members) == {"p0", "p1"}

    def test_orthogonal_columns_are_singletons(self):
        n = 500
        rng = np.random.default_rng(3)
        S = np.eye(n, 3)   # perfectly orthogonal
        cfg = IdentifiabilityConfig(collinearity_threshold=0.99)
        classes, _ = detect_equivalence_classes(S, ["p0", "p1", "p2"], cfg)
        assert all(len(c.members) == 1 for c in classes)

    def test_threshold_sensitivity(self):
        v = np.random.default_rng(4).normal(0, 1, 100)
        noise = np.random.default_rng(5).normal(0, 0.1, 100)
        S = np.column_stack([v, v + noise])
        C = build_collinearity_matrix(S, ["p0", "p1"])
        true_col = C[0, 1]

        cfg_tight = IdentifiabilityConfig(collinearity_threshold=0.999)
        cfg_loose = IdentifiabilityConfig(collinearity_threshold=0.5)
        classes_tight, _ = detect_equivalence_classes(S, ["p0", "p1"], cfg_tight)
        classes_loose, _ = detect_equivalence_classes(S, ["p0", "p1"], cfg_loose)

        if true_col < 0.999:
            assert all(len(c.members) == 1 for c in classes_tight)
        assert any(len(c.members) > 1 for c in classes_loose)
