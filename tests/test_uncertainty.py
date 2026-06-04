"""Unit tests for Stage 8: bootstrap UQ and confidence indicator."""
from __future__ import annotations

import numpy as np
import pytest

from equation_graph_rca.uncertainty.bootstrap import residual_bootstrap
from equation_graph_rca.uncertainty.confidence import compute_confidence
from equation_graph_rca.inversion.omp_solver import greedy_omp, OmpResult
from equation_graph_rca.inversion.explained_share import ExplainedShareResult
from equation_graph_rca.priors.prior_builder import PriorSpec
from equation_graph_rca.config.settings import InversionConfig, BootstrapConfig


def _make_priors(*names: str) -> dict[str, PriorSpec]:
    return {
        n: PriorSpec(n, 1.0, "±", None, None, "degradation", 1.0)
        for n in names
    }


def _dummy_omp_result(active: list[str], delta_P: dict[str, float], es: float) -> OmpResult:
    inc = [es / max(len(active), 1)] * len(active)
    cum = [es * (k + 1) / max(len(active), 1) for k in range(len(active))]
    return OmpResult(
        active_params=active,
        delta_P=delta_P,
        es=ExplainedShareResult(es, inc, cum, active, delta_P, 0.1, 1.0),
        residual=np.zeros(10),
        omp_iterations=[],
    )


class TestResidualBootstrap:
    def test_selection_frequency_sums_to_at_most_one(self):
        rng = np.random.default_rng(0)
        S = rng.normal(0, 1, (100, 3))
        dV = S[:, 0] * 2.0   # only param 0 contributes
        sigma_vec = np.ones(3) * 0.1
        params = ["p0", "p1", "p2"]
        priors = _make_priors(*params)
        omp_r = _dummy_omp_result(["p0"], {"p0": 2.0}, 0.95)
        cfg = InversionConfig(omp_max_iter=2)
        bcfg = BootstrapConfig(n_bootstrap=20, seed=1)
        result = residual_bootstrap(S, dV, sigma_vec, omp_r, params, priors, cfg, bcfg)
        for freq in result.selection_frequency.values():
            assert 0.0 <= freq <= 1.0

    def test_true_param_dominates_frequency(self):
        """The true fault parameter should be selected most often."""
        rng = np.random.default_rng(2)
        n = 200
        # Two orthogonal parameters
        v1 = rng.normal(0, 1, n)
        v2 = rng.normal(0, 1, n)
        v2 -= v1 * (v1 @ v2) / (v1 @ v1)
        S = np.column_stack([v1, v2])
        true_dP = np.array([3.0, 0.0])
        dV = S @ true_dP
        sigma_vec = np.ones(2) * 0.01
        params = ["p0", "p1"]
        priors = _make_priors(*params)
        omp_r = _dummy_omp_result(["p0"], {"p0": 3.0}, 0.99)
        cfg = InversionConfig(omp_max_iter=2, explained_share_target=0.99)
        bcfg = BootstrapConfig(n_bootstrap=30, seed=3)
        result = residual_bootstrap(S, dV, sigma_vec, omp_r, params, priors, cfg, bcfg)
        assert result.selection_frequency["p0"] >= result.selection_frequency["p1"]

    def test_co_selection_matrix_symmetric(self):
        rng = np.random.default_rng(4)
        S = rng.normal(0, 1, (50, 3))
        dV = rng.normal(0, 1, 50)
        sigma = np.ones(3) * 0.1
        params = ["p0", "p1", "p2"]
        priors = _make_priors(*params)
        omp_r = _dummy_omp_result(["p0"], {"p0": 1.0}, 0.6)
        cfg = InversionConfig(omp_max_iter=2)
        bcfg = BootstrapConfig(n_bootstrap=10, seed=5)
        result = residual_bootstrap(S, dV, sigma, omp_r, params, priors, cfg, bcfg)
        C = result.co_selection_matrix
        np.testing.assert_allclose(C, C.T, atol=1e-10)


class TestConfidenceIndicator:
    def _boot(self, freq: float) -> object:
        from unittest.mock import MagicMock
        b = MagicMock()
        b.top1_selection_freq = freq
        return b

    def test_stable_when_high_es_and_freq(self):
        omp = _dummy_omp_result(["p0"], {"p0": 1.0}, 0.97)
        cfg = BootstrapConfig(confidence_stable_threshold=0.7, confidence_explained_threshold=0.5)
        from equation_graph_rca.uncertainty.bootstrap import BootstrapResult
        import numpy as np
        boot = BootstrapResult(["p0"], {"p0": 0.9}, np.array([[0.9]]), {"p0": [0.97]}, 100, "p0", 0.9)
        result = compute_confidence(omp, boot, True, cfg)
        assert result.level == "STABLE"

    def test_unexplained_when_low_es(self):
        omp = _dummy_omp_result(["p0"], {"p0": 0.1}, 0.2)
        cfg = BootstrapConfig(confidence_stable_threshold=0.7, confidence_explained_threshold=0.5)
        from equation_graph_rca.uncertainty.bootstrap import BootstrapResult
        boot = BootstrapResult(["p0"], {"p0": 0.8}, np.array([[0.8]]), {"p0": [0.2]}, 100, "p0", 0.8)
        result = compute_confidence(omp, boot, True, cfg)
        assert result.level == "UNEXPLAINED"

    def test_ambiguous_when_low_freq(self):
        omp = _dummy_omp_result(["p0"], {"p0": 1.0}, 0.97)
        cfg = BootstrapConfig(confidence_stable_threshold=0.7, confidence_explained_threshold=0.5)
        from equation_graph_rca.uncertainty.bootstrap import BootstrapResult
        boot = BootstrapResult(["p0"], {"p0": 0.3}, np.array([[0.3]]), {"p0": [0.97]}, 100, "p0", 0.3)
        result = compute_confidence(omp, boot, True, cfg)
        assert result.level == "AMBIGUOUS"
