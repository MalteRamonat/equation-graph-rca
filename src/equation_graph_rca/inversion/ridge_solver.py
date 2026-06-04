"""Scale-regularised Ridge (Tikhonov) solver — Stage 6 (baseline).

Solves min_ΔP ||ΔV − S·ΔP||² + α·||D·ΔP||²
where D = diag(1/scale_p) so the regulariser is scale-invariant.

The analytical solution is:
  ΔP = (S^T S + α D^T D)^{-1} S^T ΔV

Ridge is used as a comparison baseline to OMP, not as the primary solver.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from equation_graph_rca.config.settings import InversionConfig
from equation_graph_rca.inversion.explained_share import ExplainedShareResult, compute_explained_share
from equation_graph_rca.priors.prior_builder import PriorSpec

logger = logging.getLogger(__name__)


@dataclass
class RidgeResult:
    """Ridge inversion result."""

    delta_P: dict[str, float]
    es: ExplainedShareResult
    residual: np.ndarray


def ridge_solve(
    S_stacked: np.ndarray,
    delta_V_stacked: np.ndarray,
    param_names: list[str],
    priors: dict[str, PriorSpec],
    cfg: InversionConfig,
) -> RidgeResult:
    """Scale-regularised Ridge regression.

    Args:
        S_stacked: Shape (T, Ns, P) or (n_rows, P).
        delta_V_stacked: Shape (T, Ns) or (n_rows,).
        param_names: Length-P parameter names.
        priors: Prior specs (for scale weighting).
        cfg: Inversion config (ridge_alpha).

    Returns:
        RidgeResult with estimated ΔP and explained share.
    """
    if S_stacked.ndim == 3:
        T, P, Ns = S_stacked.shape   # (T, P, Ns) ordering
        S_mat = S_stacked.transpose(0, 2, 1).reshape(T * Ns, P).astype(float)
        dV_vec = delta_V_stacked.reshape(T * Ns).astype(float)
    else:
        S_mat = S_stacked.astype(float)
        dV_vec = delta_V_stacked.astype(float)
        P = S_mat.shape[1]

    scales = np.array([priors[p].scale if p in priors else 1.0 for p in param_names], dtype=float)
    scales = np.where(scales > 1e-12, scales, 1.0)

    # D = diag(1/scale); D^T D = diag(1/scale²)
    D_sq = 1.0 / (scales ** 2)
    reg_matrix = cfg.ridge_alpha * np.diag(D_sq)

    # (S^T S + α D^T D) ΔP = S^T ΔV
    A = S_mat.T @ S_mat + reg_matrix
    b = S_mat.T @ dV_vec

    try:
        delta_P_vec = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        delta_P_vec, *_ = np.linalg.lstsq(A, b, rcond=None)

    delta_P_dict = {p: float(delta_P_vec[i]) for i, p in enumerate(param_names)}
    residual = dV_vec - S_mat @ delta_P_vec
    es = compute_explained_share(dV_vec, S_mat, delta_P_vec, param_names)

    logger.info("Ridge: ES=%.3f, residual norm=%.4f", es.total_es, es.residual_norm)

    return RidgeResult(delta_P=delta_P_dict, es=es, residual=residual)
