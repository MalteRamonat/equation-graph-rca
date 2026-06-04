"""Explained share metrics for the inversion stage.

Variance-based explained share (ES):
  ES = 1 - ||ΔV - S·ΔP||² / ||ΔV||²

ES = 1 means the active set perfectly explains the observed deviation.
ES = 0 means the active set explains nothing.
Negative ES means the active set makes things worse (overfit or wrong sign).

Incremental (marginal) ES: how much the i-th OMP step added.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ExplainedShareResult:
    """Explained share for the full active set and per-parameter increments."""

    total_es: float                  # ES for the full active set
    incremental_es: list[float]      # ES added at each OMP step
    cumulative_es: list[float]       # cumulative ES after k steps
    active_params: list[str]
    delta_P: dict[str, float]        # estimated ΔP per active param
    residual_norm: float             # ||ΔV - S·ΔP||
    delta_V_norm: float              # ||ΔV||


def compute_explained_share(
    delta_V_flat: np.ndarray,
    S_cols: np.ndarray,
    delta_P_vec: np.ndarray,
    active_params: list[str],
    omp_residuals: list[np.ndarray] | None = None,
) -> ExplainedShareResult:
    """Compute explained share metrics for the OMP result.

    Args:
        delta_V_flat: Flattened deviation vector, shape (T*Ns,).
        S_cols: Sensitivity columns for active params, shape (T*Ns, P_active).
        delta_P_vec: Estimated ΔP for active params, shape (P_active,).
        active_params: Parameter names in the same order as delta_P_vec.
        omp_residuals: Optional list of residual vectors at each OMP step.
            If provided, incremental ES is computed from these.

    Returns:
        ExplainedShareResult with total and incremental explained shares.
    """
    dV_norm_sq = float(np.dot(delta_V_flat, delta_V_flat))
    if dV_norm_sq < 1e-24:
        # Zero deviation — trivially 100% explained
        n = len(active_params)
        return ExplainedShareResult(
            total_es=1.0,
            incremental_es=[1.0 / max(n, 1)] * n,
            cumulative_es=list(np.linspace(1.0 / max(n, 1), 1.0, n)),
            active_params=active_params,
            delta_P={p: 0.0 for p in active_params},
            residual_norm=0.0,
            delta_V_norm=0.0,
        )

    # Total ES
    reconstruction = S_cols @ delta_P_vec
    residual = delta_V_flat - reconstruction
    res_norm_sq = float(np.dot(residual, residual))
    total_es = 1.0 - res_norm_sq / dV_norm_sq

    delta_V_norm = float(np.sqrt(dV_norm_sq))
    residual_norm = float(np.sqrt(res_norm_sq))

    # Incremental ES from OMP residual history
    if omp_residuals and len(omp_residuals) == len(active_params):
        prev_res_sq = dV_norm_sq
        incremental_es: list[float] = []
        cumulative_es: list[float] = []
        for r in omp_residuals:
            r_sq = float(np.dot(r, r))
            inc = (prev_res_sq - r_sq) / dV_norm_sq
            incremental_es.append(float(max(0.0, inc)))
            cumulative_es.append(1.0 - r_sq / dV_norm_sq)
            prev_res_sq = r_sq
    else:
        # Uniform allocation (fallback)
        n = len(active_params)
        incremental_es = [total_es / max(n, 1)] * n
        cumulative_es = [total_es * (k + 1) / max(n, 1) for k in range(n)]

    delta_P_dict = {p: float(v) for p, v in zip(active_params, delta_P_vec)}

    return ExplainedShareResult(
        total_es=float(total_es),
        incremental_es=incremental_es,
        cumulative_es=cumulative_es,
        active_params=active_params,
        delta_P=delta_P_dict,
        residual_norm=residual_norm,
        delta_V_norm=delta_V_norm,
    )
