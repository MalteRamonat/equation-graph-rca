"""Two-stage sensitivity screening.

Stage 1 (structural):  use the transitive influence table to pre-filter
  parameters that cannot reach any sensor variable.

Stage 2 (magnitude):   after computing S, drop parameters where
  max over time and sensors of |S[t, p, s]| < threshold.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def structural_screen(
    candidate_names: list[str],
    influence_table: pd.DataFrame,
    sensor_names: list[str],
) -> list[str]:
    """Keep candidates that can reach at least one sensor in the influence table.

    Args:
        candidate_names: Full candidate list (rows of influence_table).
        influence_table: Transitive influence table (params × variables).
        sensor_names: Observable sensor variable names (subset of table columns).

    Returns:
        Filtered list of candidate names.
    """
    available = [s for s in sensor_names if s in influence_table.columns]
    if not available:
        logger.warning("No sensors found in influence table; skipping structural screen")
        return candidate_names

    sensor_cols = influence_table[available]
    reachable = sensor_cols.sum(axis=1) > 0

    filtered = [
        n for n in candidate_names
        if n in reachable.index and reachable[n]
    ]
    n_dropped = len(candidate_names) - len(filtered)
    if n_dropped:
        logger.info("Structural screen: dropped %d/%d candidates", n_dropped, len(candidate_names))
    return filtered


def magnitude_screen(
    S_tensor: np.ndarray,
    param_names: list[str],
    threshold: float,
) -> tuple[np.ndarray, list[str], list[int]]:
    """Remove columns where max |S| < threshold (numerically negligible effect).

    Args:
        S_tensor: Shape (T, P, Ns).
        param_names: Length-P list of parameter names.
        threshold: Maximum |S| below which a parameter is dropped.

    Returns:
        Tuple of:
          S_filtered — np.ndarray shape (T, P_kept, Ns)
          kept_names — list[str] of kept parameter names
          kept_indices — list[int] of kept column indices (into original param_names)
    """
    max_abs = np.max(np.abs(S_tensor), axis=(0, 2))   # (P,)
    keep_mask = max_abs >= threshold
    kept_indices = list(np.where(keep_mask)[0])
    kept_names = [param_names[i] for i in kept_indices]
    S_filtered = S_tensor[:, keep_mask, :]

    n_dropped = len(param_names) - len(kept_names)
    if n_dropped:
        logger.info(
            "Magnitude screen (threshold=%.2e): dropped %d/%d params",
            threshold, n_dropped, len(param_names),
        )

    return S_filtered, kept_names, kept_indices
