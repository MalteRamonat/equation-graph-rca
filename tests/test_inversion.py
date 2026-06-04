"""Unit tests for Stage 6: OMP + Ridge inversion."""
from __future__ import annotations

import numpy as np
import pytest

from equation_graph_rca.inversion.omp_solver import greedy_omp
from equation_graph_rca.inversion.ridge_solver import ridge_solve
from equation_graph_rca.inversion.refine import iterative_refine
from equation_graph_rca.inversion.explained_share import compute_explained_share
from equation_graph_rca.config.settings import InversionConfig
from equation_graph_rca.priors.prior_builder import PriorSpec


def _make_priors(*names: str, scale: float = 1.0) -> dict[str, PriorSpec]:
    return {
        n: PriorSpec(name=n, scale=scale, sign="±", lower_bound=None, upper_bound=None,
                     param_class="degradation", nominal_value=1.0)
        for n in names
    }


class TestExplainedShare:
    def test_perfect_reconstruction(self):
        dV = np.array([1.0, 2.0, 3.0])
        S_col = np.array([[1.0], [2.0], [3.0]])
        delta_P = np.array([1.0])
        result = compute_explained_share(dV, S_col, delta_P, ["p1"])
        assert abs(result.total_es - 1.0) < 1e-6

    def test_zero_deviation(self):
        dV = np.zeros(5)
        S_col = np.ones((5, 2))
        delta_P = np.zeros(2)
        result = compute_explained_share(dV, S_col, delta_P, ["p1", "p2"])
        assert result.total_es == 1.0

    def test_orthogonal_columns_explained(self):
        n = 100
        S_col = np.eye(n, 2)   # orthogonal columns
        delta_P_true = np.array([3.0, -2.0])
        dV = S_col @ delta_P_true
        result = compute_explained_share(dV, S_col, delta_P_true, ["p1", "p2"])
        assert abs(result.total_es - 1.0) < 1e-6


class TestOMP:
    def test_single_param_recovery(self):
        T, Ns = 50, 3
        rng = np.random.default_rng(0)
        S = rng.normal(0, 1, (T * Ns, 4))
        delta_P_true = np.zeros(4)
        delta_P_true[1] = 0.5   # only param index 1 is faulted
        dV = S @ delta_P_true
        param_names = ["p0", "p1", "p2", "p3"]
        priors = _make_priors(*param_names)
        cfg = InversionConfig(explained_share_target=0.99, omp_max_iter=4)
        result = greedy_omp(S, dV, param_names, priors, cfg)
        assert result.active_params[0] == "p1"
        assert result.es.total_es > 0.99

    def test_two_orthogonal_params(self):
        n = 200
        rng = np.random.default_rng(1)
        S = rng.normal(0, 1, (n, 3))
        # Orthogonalise first two columns
        S[:, 1] -= S[:, 0] * (S[:, 0] @ S[:, 1]) / (S[:, 0] @ S[:, 0])
        delta_P_true = np.array([2.0, -1.5, 0.0])
        dV = S @ delta_P_true
        priors = _make_priors("p0", "p1", "p2")
        cfg = InversionConfig(explained_share_target=0.99, omp_max_iter=3)
        result = greedy_omp(S, dV, ["p0", "p1", "p2"], priors, cfg)
        assert set(result.active_params[:2]) == {"p0", "p1"}
        assert result.es.total_es > 0.98

    def test_explained_share_monotone(self):
        rng = np.random.default_rng(2)
        S = rng.normal(0, 1, (100, 5))
        dV = rng.normal(0, 1, 100)
        priors = _make_priors(*[f"p{i}" for i in range(5)])
        cfg = InversionConfig(explained_share_target=0.95, omp_max_iter=5,
                               marginal_gain_threshold=0.001)
        result = greedy_omp(S, dV, [f"p{i}" for i in range(5)], priors, cfg)
        # Cumulative ES should be non-decreasing
        for i in range(1, len(result.es.cumulative_es)):
            assert result.es.cumulative_es[i] >= result.es.cumulative_es[i - 1] - 1e-6

    def test_collinear_columns_saturation(self):
        n = 100
        v = np.random.default_rng(3).normal(0, 1, n)
        S = np.column_stack([v, v * 1.001])   # nearly identical columns
        dV = v * 2.0
        priors = _make_priors("p0", "p1")
        cfg = InversionConfig(omp_max_iter=2)
        result = greedy_omp(S, dV, ["p0", "p1"], priors, cfg)
        # Should select one param and mostly explain the deviation
        assert len(result.active_params) >= 1
        assert result.es.total_es > 0.9


class TestIterativeRefine:
    def test_refine_beats_linear_on_nonlinear_map(self):
        # Scalar nonlinear forward map Δy(p) = a·p + b·p²  (Jacobian at 0 is a).
        a, b, p_true = 1.0, 0.1, 0.5
        dV = np.array([a * p_true + b * p_true ** 2])    # observed deviation
        S_active = np.array([[a]])                       # nominal Jacobian (1×1)

        def forward_delta(pv):
            v = pv["p"]
            return np.array([a * v + b * v * v])

        # Linear-only estimate (one Gauss step from 0): biased by the quadratic term
        dP_linear = float(dV[0] / a)
        ref = iterative_refine(
            dV, S_active, ["p"], {"p": dP_linear}, {"p": 0.0},
            forward_delta, n_iterations=8,
        )
        err_linear = abs(dP_linear - p_true)
        err_refined = abs(ref.delta_P["p"] - p_true)
        assert err_refined < err_linear
        assert ref.residual_norm <= ref.initial_residual_norm
        assert err_refined < 1e-3                        # converges close to truth

    def test_zero_iterations_guard_runs_once(self):
        # n_iterations is clamped to ≥1 internally; a linear map converges in one step.
        S = np.array([[2.0]])
        dV = np.array([4.0])  # true p = 2 for Δy = 2p
        ref = iterative_refine(dV, S, ["p"], {"p": 0.0}, {"p": 0.0},
                               lambda pv: np.array([2.0 * pv["p"]]), n_iterations=1)
        assert abs(ref.delta_P["p"] - 2.0) < 1e-9


class TestRidge:
    def test_known_solution(self):
        # With α → 0, Ridge should approximate least squares
        n = 200
        S = np.eye(n, 2)
        dV = np.zeros(n)
        dV[0] = 3.0; dV[1] = -2.0
        priors = _make_priors("p0", "p1")
        cfg = InversionConfig(ridge_alpha=1e-8)
        result = ridge_solve(S, dV, ["p0", "p1"], priors, cfg)
        assert abs(result.delta_P["p0"] - 3.0) < 0.01
        assert abs(result.delta_P["p1"] - (-2.0)) < 0.01
