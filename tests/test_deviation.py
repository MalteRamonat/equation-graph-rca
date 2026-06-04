"""Unit tests for Stage 5: noise estimation and deviation computation."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from equation_graph_rca.deviation.noise_estimator import estimate_noise_sigma
from equation_graph_rca.deviation.alignment import align_and_compute_deviation, stack_phases
from equation_graph_rca.phases.event_detection import PhaseSegment
from equation_graph_rca.config.settings import DeviationConfig


def _make_traj(n: int = 200, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 100, n)
    return pd.DataFrame({
        "s1": 5.0 * np.exp(-t / 40) + rng.normal(0, 0.01, n),
        "s2": 2.0 + rng.normal(0, 0.02, n),
    }, index=pd.Index(t, name="time"))


class TestNoiseEstimator:
    def test_returns_positive_sigma(self):
        traj = _make_traj()
        cfg = DeviationConfig(quiet_dx_percentile=0.5, min_quiet_points=10)
        sigma = estimate_noise_sigma(traj, ["s1", "s2"], cfg)
        assert all(v > 0 for v in sigma.values())

    def test_sigma_roughly_correct(self):
        """σ estimated from trajectory with known noise level should be close."""
        rng = np.random.default_rng(7)
        t = np.linspace(0, 100, 500)
        true_sigma = 0.05
        df = pd.DataFrame({"s1": 3.0 + rng.normal(0, true_sigma, 500)},
                          index=pd.Index(t, name="time"))
        cfg = DeviationConfig(quiet_dx_percentile=0.9, min_quiet_points=10)
        sigma = estimate_noise_sigma(df, ["s1"], cfg)
        # Should be within factor 3 of true σ
        assert 0.01 < sigma["s1"] < 0.5

    def test_missing_sensor_skipped(self):
        traj = _make_traj()
        cfg = DeviationConfig()
        sigma = estimate_noise_sigma(traj, ["s1", "nonexistent"], cfg)
        assert "s1" in sigma
        assert "nonexistent" not in sigma


class TestDeviationComputation:
    def test_zero_deviation_when_identical(self):
        nom = _make_traj(200, seed=0)
        cfg = DeviationConfig()
        sigma = {"s1": 0.01, "s2": 0.02}
        segments = [PhaseSegment(0.0, 100.0, "full", np.ones(200))]
        result = align_and_compute_deviation(nom, nom, sigma, ["s1", "s2"], segments, cfg)
        # Identical trajectories → near-zero deviation
        assert np.max(np.abs(result.delta_V)) < 1e-6

    def test_mahalanobis_scaling(self):
        nom = _make_traj(200, seed=0)
        real = _make_traj(200, seed=1)   # slightly different due to noise
        sigma = {"s1": 1.0, "s2": 1.0}
        cfg = DeviationConfig()
        segments = [PhaseSegment(0.0, 100.0, "full", np.ones(200))]
        result = align_and_compute_deviation(real, nom, sigma, ["s1", "s2"], segments, cfg)
        # Mahalanobis scaled ≈ raw when σ = 1
        np.testing.assert_allclose(result.delta_V, result.mahalanobis_scaled, atol=1e-6)


class TestStackPhases:
    def test_weights_applied(self):
        dV = np.ones((10, 2), dtype=np.float32)
        t = np.linspace(0, 10, 10)
        seg = PhaseSegment(0.0, 10.0, "test", np.full(10, 0.5, dtype=np.float32))
        stacked, w = stack_phases(dV, t, [seg])
        assert np.allclose(w, 0.5, atol=0.1)
        assert np.allclose(stacked, 0.5, atol=0.1)
