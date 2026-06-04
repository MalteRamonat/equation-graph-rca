"""Shared pytest fixtures providing synthetic test data.

All fixtures are deterministic (fixed seeds) and work without OMC installed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from equation_graph_rca.structure.omc_interface import (
    OMCData, OMCVariable, OMCEquation, AdjacencyData,
)


# ---------------------------------------------------------------------------
# Synthetic OMCData fixture
# ---------------------------------------------------------------------------

@pytest.fixture
def synthetic_omc_data() -> OMCData:
    """Minimal OMCData with 3 parameters + 5 observables + 4 equations."""
    variables = [
        OMCVariable("pipe1.diameter", "parameter", "none", "Real", "0.1", "Pipe diameter"),
        OMCVariable("pipe2.length",   "parameter", "none", "Real", "2.0", "Pipe length"),
        OMCVariable("tank1.area",     "parameter", "none", "Real", "1.0", "Tank cross area"),
        OMCVariable("tank1.level",    "continuous","none", "Real", "8.0", "Tank 1 level"),
        OMCVariable("tank2.level",    "continuous","none", "Real", "3.0", "Tank 2 level"),
        OMCVariable("pipe1.m_flow",   "continuous","none", "Real", "0.0", "Mass flow"),
        OMCVariable("pipe2.m_flow",   "continuous","none", "Real", "0.0", "Mass flow 2"),
        OMCVariable("tank1.p",        "continuous","none", "Real", "101325.0", "Pressure"),
    ]
    equations = [
        OMCEquation(1, ["pipe1.diameter", "pipe1.m_flow", "tank1.level"],
                    "pipe1.m_flow = f(pipe1.diameter, tank1.level)"),
        OMCEquation(2, ["pipe2.length", "pipe2.m_flow", "tank2.level"],
                    "pipe2.m_flow = f(pipe2.length, tank2.level)"),
        OMCEquation(3, ["tank1.level", "pipe1.m_flow"],
                    "der(tank1.level) = -pipe1.m_flow / tank1.area"),
        OMCEquation(4, ["tank2.level", "pipe2.m_flow"],
                    "der(tank2.level) = pipe2.m_flow"),
    ]
    adjacency = AdjacencyData(
        equation_to_vars={
            1: ["pipe1.diameter", "pipe1.m_flow", "tank1.level"],
            2: ["pipe2.length", "pipe2.m_flow", "tank2.level"],
            3: ["tank1.level", "pipe1.m_flow"],
            4: ["tank2.level", "pipe2.m_flow"],
        },
        var_to_equations={
            "pipe1.diameter": [1],
            "pipe1.m_flow": [1, 3],
            "tank1.level": [1, 3],
            "pipe2.length": [2],
            "pipe2.m_flow": [2, 4],
            "tank2.level": [2, 4],
        },
    )
    return OMCData(variables=variables, equations=equations, adjacency=adjacency)


# ---------------------------------------------------------------------------
# Synthetic trajectory fixture
# ---------------------------------------------------------------------------

@pytest.fixture
def synthetic_trajectory() -> pd.DataFrame:
    """200-step time series simulating tank level decay."""
    rng = np.random.default_rng(0)
    t = np.linspace(0, 200, 400)
    level1 = 8.0 * np.exp(-t / 80.0) + 3.0   # decays from 8 → 3
    level2 = 3.0 + 2.0 * (1 - np.exp(-t / 60.0))  # rises from 3 → 5
    flow1 = 0.05 * (level1 - level2)           # proportional to head difference
    flow2 = 0.03 * level1
    flow3 = 0.02 * level2

    df = pd.DataFrame({
        "tank1.level": level1,
        "tank2.level": level2,
        "tank3.level": 3.0 + 0.5 * np.sin(t / 50),
        "pipe1.m_flow": flow1,
        "pipe2.m_flow": flow2,
        "pipe3.m_flow": flow3,
    }, index=pd.Index(t, name="time"))
    return df


# ---------------------------------------------------------------------------
# Synthetic S tensor fixture
# ---------------------------------------------------------------------------

@pytest.fixture
def synthetic_S_tensor() -> tuple[np.ndarray, list[str], list[str]]:
    """Synthetic S tensor (T=50, P=4, Ns=3) with known structure."""
    rng = np.random.default_rng(42)
    T, P, Ns = 50, 4, 3
    S = rng.normal(0, 1, (T, P, Ns)).astype(np.float32)
    # Make param 0 dominant (large signal)
    S[:, 0, :] *= 5.0
    # Make params 2 and 3 collinear
    S[:, 3, :] = S[:, 2, :] * 1.001 + rng.normal(0, 0.001, (T, Ns))
    param_names = ["param_A", "param_B", "param_C", "param_D"]
    sensor_names = ["sensor_X", "sensor_Y", "sensor_Z"]
    return S, param_names, sensor_names
