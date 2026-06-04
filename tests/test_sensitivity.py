"""Unit tests for Stage 2: sensitivity screening."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from equation_graph_rca.sensitivity.screening import structural_screen, magnitude_screen


class TestStructuralScreen:
    def test_filters_unreachable_params(self):
        import pandas as pd
        table = pd.DataFrame({
            "sensor_A": [1, 0, 0],
            "sensor_B": [1, 0, 0],
        }, index=["param_1", "param_2", "param_3"])
        result = structural_screen(["param_1", "param_2", "param_3"], table, ["sensor_A"])
        assert "param_1" in result
        assert "param_2" not in result
        assert "param_3" not in result

    def test_returns_all_if_no_sensors_found(self):
        import pandas as pd
        table = pd.DataFrame({"other_col": [1, 0]}, index=["p1", "p2"])
        result = structural_screen(["p1", "p2"], table, ["missing_sensor"])
        assert result == ["p1", "p2"]


class TestMagnitudeScreen:
    def test_drops_near_zero_columns(self):
        T, P, Ns = 20, 4, 2
        S = np.ones((T, P, Ns), dtype=np.float32)
        S[:, 1, :] = 0.0   # param_1 has zero effect
        S[:, 3, :] = 1e-6  # param_3 is tiny

        S_f, kept, idx = magnitude_screen(S, ["p0", "p1", "p2", "p3"], threshold=1e-4)
        assert "p1" not in kept
        assert "p3" not in kept
        assert "p0" in kept
        assert "p2" in kept

    def test_output_shape_consistent(self):
        T, P, Ns = 10, 5, 3
        rng = np.random.default_rng(0)
        S = rng.standard_normal((T, P, Ns)).astype(np.float32)
        S[:, 2, :] = 0.0
        params = [f"p{i}" for i in range(P)]
        S_f, kept, idx = magnitude_screen(S, params, threshold=0.01)
        assert S_f.shape == (T, len(kept), Ns)
        assert len(kept) == len(idx)
