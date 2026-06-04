"""Measurement noise injection utilities.

Reused from Sim2DBN/src/noise_injection.py.
All functions return a new DataFrame — the input is never modified.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def inject_noise(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    sigma_relative: float = 0.01,
    seed: int = 42,
) -> pd.DataFrame:
    """Add Gaussian noise to selected columns.

    Noise σ = sigma_relative × std(column).

    Args:
        df: Input time-series DataFrame.
        columns: Columns to perturb. None → all numeric columns.
        sigma_relative: Noise level as fraction of each column's σ.
        seed: Random seed for reproducibility.

    Returns:
        New DataFrame with noise added.
    """
    rng = np.random.default_rng(seed)
    result = df.copy()
    cols = _resolve_columns(df, columns)

    for col in cols:
        sigma = sigma_relative * float(df[col].std())
        if sigma == 0:
            sigma = sigma_relative * 1e-3
        result[col] = df[col] + rng.normal(0.0, sigma, size=len(df))

    return result


def inject_absolute_noise(
    df: pd.DataFrame,
    sigma_map: dict[str, float],
    seed: int = 42,
) -> pd.DataFrame:
    """Add Gaussian noise with a per-column **absolute** σ (same units as the signal).

    Unlike :func:`inject_noise` (which scales σ by each column's own std), this
    applies a fixed absolute σ per column — matching physical sensor precision
    (e.g. a level sensor's ±5 mm).  Columns absent from ``sigma_map`` are left
    unchanged.  This is the variant used to make the benchmark's pseudo-real data
    realistic, using ``ModelConfig.sensor_noise`` as ``sigma_map`` so the injected
    noise is consistent with the σ the method assumes downstream.

    Args:
        df: Input time-series DataFrame.
        sigma_map: Mapping column name → absolute σ.  Non-positive σ are skipped.
        seed: Random seed for reproducibility.

    Returns:
        New DataFrame with absolute Gaussian noise added (input never modified).
    """
    rng = np.random.default_rng(seed)
    result = df.copy()
    for col, sigma in sigma_map.items():
        if col in result.columns and sigma and sigma > 0:
            result[col] = df[col] + rng.normal(0.0, float(sigma), size=len(df))
    return result


def inject_multiplicative_noise(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    sigma_relative: float = 0.01,
    seed: int = 42,
) -> pd.DataFrame:
    """Multiply each value by an independent draw from N(1, sigma_relative).

    Args:
        df: Input time-series DataFrame.
        columns: Columns to perturb. None → all numeric columns.
        sigma_relative: Standard deviation of the multiplicative factor.
        seed: Random seed for reproducibility.

    Returns:
        New DataFrame with multiplicative noise applied.
    """
    rng = np.random.default_rng(seed)
    result = df.copy()
    cols = _resolve_columns(df, columns)

    for col in cols:
        factors = 1.0 + rng.normal(0.0, sigma_relative, size=len(df))
        result[col] = df[col] * factors

    return result


def _resolve_columns(df: pd.DataFrame, columns: list[str] | None) -> list[str]:
    if columns is not None:
        return [c for c in columns if c in df.columns]
    return [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
