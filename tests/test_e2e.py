"""End-to-end smoke test using a fully synthetic (no-OMC) linear system.

Verifies that all stages compose correctly on a tiny tractable problem
without requiring OpenModelica to be installed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from equation_graph_rca.config.settings import (
    InversionConfig, BootstrapConfig, IdentifiabilityConfig,
    DeviationConfig, PhaseConfig,
)
from equation_graph_rca.inversion.omp_solver import greedy_omp
from equation_graph_rca.inversion.ridge_solver import ridge_solve
from equation_graph_rca.identifiability.collinearity import detect_equivalence_classes
from equation_graph_rca.uncertainty.bootstrap import residual_bootstrap
from equation_graph_rca.uncertainty.confidence import compute_confidence
from equation_graph_rca.validation.linearity_guard import linearity_guard_test
from equation_graph_rca.validation.metrics import CaseResult, compute_aggregate_metrics, hit_at_k, reciprocal_rank
from equation_graph_rca.priors.prior_builder import PriorSpec
from equation_graph_rca.phases.event_detection import PhaseSegment
from equation_graph_rca.deviation.noise_estimator import estimate_noise_sigma


def _make_priors(*names: str, scale: float = 0.5) -> dict[str, PriorSpec]:
    return {n: PriorSpec(n, scale, "±", None, None, "degradation", 1.0) for n in names}


class TestFullSyntheticPipeline:
    """Full pipeline on a 3-sensor, 5-parameter synthetic linear system."""

    @pytest.fixture(autouse=True)
    def setup(self):
        rng = np.random.default_rng(42)
        T, P, Ns = 60, 5, 3
        # True sensitivity matrix
        S_raw = rng.normal(0, 1, (T * Ns, P))
        # Make param 2 the true fault
        self.true_param_idx = 2
        self.true_delta_P = 0.3
        true_dP = np.zeros(P)
        true_dP[self.true_param_idx] = self.true_delta_P

        self.sigma = 0.01
        noise = rng.normal(0, self.sigma, T * Ns)
        self.dV = S_raw @ true_dP + noise
        self.S = S_raw
        self.param_names = [f"param_{i}" for i in range(P)]
        self.true_param = self.param_names[self.true_param_idx]
        self.priors = _make_priors(*self.param_names)
        self.sigma_vec = np.full(Ns, self.sigma)
        self.inv_cfg = InversionConfig(explained_share_target=0.9, omp_max_iter=5)
        self.boot_cfg = BootstrapConfig(n_bootstrap=50, seed=10)

    def test_omp_selects_true_param_first(self):
        result = greedy_omp(self.S, self.dV, self.param_names, self.priors, self.inv_cfg)
        assert result.active_params[0] == self.true_param, (
            f"Expected {self.true_param}, got {result.active_params}"
        )

    def test_explained_share_above_threshold(self):
        result = greedy_omp(self.S, self.dV, self.param_names, self.priors, self.inv_cfg)
        assert result.es.total_es >= 0.85

    def test_ridge_explained_share_positive(self):
        result = ridge_solve(self.S, self.dV, self.param_names, self.priors, self.inv_cfg)
        assert result.es.total_es > 0.5

    def test_bootstrap_true_param_has_highest_freq(self):
        omp_r = greedy_omp(self.S, self.dV, self.param_names, self.priors, self.inv_cfg)
        result = residual_bootstrap(
            self.S, self.dV, self.sigma_vec, omp_r,
            self.param_names, self.priors, self.inv_cfg, self.boot_cfg,
        )
        top_param = max(result.selection_frequency, key=lambda p: result.selection_frequency[p])
        assert top_param == self.true_param

    def test_linearity_guard_passes_for_small_noise(self):
        omp_r = greedy_omp(self.S, self.dV, self.param_names, self.priors, self.inv_cfg)
        sigma_row = np.full(len(self.dV), self.sigma)
        result = linearity_guard_test(omp_r.residual, sigma_row, len(omp_r.active_params))
        # With correct σ and small noise, should pass
        assert result.passed

    def test_confidence_is_stable(self):
        omp_r = greedy_omp(self.S, self.dV, self.param_names, self.priors, self.inv_cfg)
        sigma_row = np.full(len(self.dV), self.sigma)
        lin = linearity_guard_test(omp_r.residual, sigma_row, len(omp_r.active_params))
        boot = residual_bootstrap(
            self.S, self.dV, self.sigma_vec, omp_r,
            self.param_names, self.priors, self.inv_cfg, self.boot_cfg,
        )
        confidence = compute_confidence(omp_r, boot, lin.passed, self.boot_cfg)
        assert confidence.level in ("STABLE", "AMBIGUOUS")   # should not be UNEXPLAINED

    def test_metrics_computation(self):
        omp_r = greedy_omp(self.S, self.dV, self.param_names, self.priors, self.inv_cfg)
        case = CaseResult(
            test_id="e2e_smoke",
            true_params=[self.true_param],
            ranked_params=omp_r.active_params,
            delta_P_true={self.true_param: self.true_delta_P},
            delta_P_estimated=omp_r.delta_P,
            total_es=omp_r.es.total_es,
            true_param_es=omp_r.es.total_es,
            n_faults=1,
            fault_magnitude=abs(self.true_delta_P),
        )
        assert hit_at_k(case, k=1) is True
        assert reciprocal_rank(case) == 1.0

        df = compute_aggregate_metrics([case])
        assert df.loc[df["subset"] == "all", "hit_at_1"].values[0] == 1.0
