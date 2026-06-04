"""Unit tests for absolute measurement-noise injection."""
from __future__ import annotations

import numpy as np
import pandas as pd

from equation_graph_rca.simulation.noise_injection import inject_absolute_noise


def _df(n=5000):
    return pd.DataFrame({"level": np.full(n, 5.0), "flow": np.full(n, 2.0)})


class TestInjectAbsoluteNoise:
    def test_sigma_matches_request(self):
        out = inject_absolute_noise(_df(), {"level": 0.1}, seed=1)
        assert abs(out["level"].std() - 0.1) < 0.01     # empirical σ ≈ requested
        assert abs(out["level"].mean() - 5.0) < 0.02     # unbiased

    def test_unlisted_column_untouched(self):
        out = inject_absolute_noise(_df(), {"level": 0.1}, seed=1)
        assert (out["flow"] == 2.0).all()

    def test_input_not_modified(self):
        df = _df()
        _ = inject_absolute_noise(df, {"level": 0.1}, seed=1)
        assert df["level"].std() == 0.0                  # original unchanged

    def test_reproducible_by_seed(self):
        a = inject_absolute_noise(_df(), {"level": 0.1}, seed=7)
        b = inject_absolute_noise(_df(), {"level": 0.1}, seed=7)
        c = inject_absolute_noise(_df(), {"level": 0.1}, seed=8)
        assert (a["level"].to_numpy() == b["level"].to_numpy()).all()
        assert not (a["level"].to_numpy() == c["level"].to_numpy()).all()

    def test_nonpositive_sigma_skipped(self):
        out = inject_absolute_noise(_df(), {"level": 0.0, "flow": -1.0}, seed=1)
        assert (out["level"] == 5.0).all()
        assert (out["flow"] == 2.0).all()
