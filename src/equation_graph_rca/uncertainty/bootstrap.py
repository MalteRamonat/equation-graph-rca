"""Residual bootstrap for uncertainty quantification — Stage 8.

For each bootstrap replicate b = 1..B:
  1. Draw noise: ε^(b) ~ N(0, diag(σ²)), shape (T*Ns,)
  2. Generate pseudo-deviation: ΔV^(b) = S·ΔP̂ + ε^(b)
  3. Run the FULL OMP pipeline on ΔV^(b)
  4. Record selected parameters and their explained shares

Outputs:
  selection_frequency[p]     — fraction of replicates where p was selected
  co_selection_matrix[i,j]   — fraction where both p_i and p_j were selected
  es_distribution[p]         — array of explained shares across replicates

HARD DESIGN RULE: σ comes from noise_estimator.py, never from the data generator.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

from equation_graph_rca.config.settings import BootstrapConfig, InversionConfig
from equation_graph_rca.inversion.omp_solver import OmpResult, greedy_omp
from equation_graph_rca.priors.prior_builder import PriorSpec

logger = logging.getLogger(__name__)


@dataclass
class BootstrapResult:
    """Bootstrap UQ outputs."""

    param_names: list[str]
    selection_frequency: dict[str, float]
    co_selection_matrix: np.ndarray    # (P, P) symmetric fraction
    es_distributions: dict[str, list[float]]   # explained shares per param
    n_bootstrap: int
    top1_param: str
    top1_selection_freq: float


def residual_bootstrap(
    S_flat: np.ndarray,
    delta_V_flat: np.ndarray,
    sigma_vec: np.ndarray,
    omp_result: OmpResult,
    param_names: list[str],
    priors: dict[str, PriorSpec],
    inversion_cfg: InversionConfig,
    bootstrap_cfg: BootstrapConfig,
) -> BootstrapResult:
    """Run residual bootstrap on the OMP result.

    Args:
        S_flat: Shape (n_rows, P) — flattened sensitivity matrix.
        delta_V_flat: Shape (n_rows,) — original flattened deviation.
        sigma_vec: Shape (Ns,) — per-sensor noise σ, broadcast to n_rows.
        omp_result: Primary OMP result (used to generate ΔP̂).
        param_names: All P parameter names.
        priors: Prior specs for OMP.
        inversion_cfg: Inversion config for OMP.
        bootstrap_cfg: Bootstrap config (n_bootstrap, seed).

    Returns:
        BootstrapResult with selection frequencies and explained-share distributions.
    """
    rng = np.random.default_rng(bootstrap_cfg.seed)
    P = len(param_names)
    n_rows = len(delta_V_flat)
    B = bootstrap_cfg.n_bootstrap

    # Reconstruct ΔP̂ vector (zeros for inactive params)
    delta_P_hat = np.zeros(P, dtype=float)
    for j, name in enumerate(param_names):
        if name in omp_result.delta_P:
            delta_P_hat[j] = omp_result.delta_P[name]

    # Reconstructed signal
    S_reconstruction = S_flat @ delta_P_hat   # (n_rows,)

    # Build per-row σ by repeating the Ns-length vector to fill n_rows
    sigma_row = np.resize(sigma_vec, n_rows)   # repeats and truncates correctly

    # Bootstrap storage
    selection_counts = np.zeros(P, dtype=int)
    co_selection_counts = np.zeros((P, P), dtype=int)
    es_lists: dict[int, list[float]] = {j: [] for j in range(P)}
    param_to_idx = {name: j for j, name in enumerate(param_names)}

    logger.info("Bootstrap: running %d replicates (B=%d)", B, B)

    for b in range(B):
        eps = rng.normal(0.0, sigma_row)
        dV_b = S_reconstruction + eps

        result_b = greedy_omp(S_flat, dV_b, param_names, priors, inversion_cfg)

        # Record selections
        selected_indices = [param_to_idx[p] for p in result_b.active_params if p in param_to_idx]
        for j in selected_indices:
            selection_counts[j] += 1
        for j in selected_indices:
            for k in selected_indices:
                co_selection_counts[j, k] += 1

        # Record explained shares
        for p in result_b.active_params:
            if p in param_to_idx:
                j = param_to_idx[p]
                es_lists[j].append(result_b.es.total_es)

        if (b + 1) % max(1, B // 10) == 0:
            logger.debug("Bootstrap: %d/%d done", b + 1, B)

    selection_freq = {param_names[j]: selection_counts[j] / B for j in range(P)}
    co_matrix = co_selection_counts / B
    es_dists = {param_names[j]: es_lists[j] for j in range(P)}

    # Top-1 by selection frequency
    if selection_counts.max() > 0:
        top1_idx = int(np.argmax(selection_counts))
        top1_param = param_names[top1_idx]
        top1_freq = selection_freq[top1_param]
    else:
        top1_param = ""
        top1_freq = 0.0

    logger.info(
        "Bootstrap complete: top-1 param='%s' freq=%.2f", top1_param, top1_freq
    )

    return BootstrapResult(
        param_names=param_names,
        selection_frequency=selection_freq,
        co_selection_matrix=co_matrix,
        es_distributions=es_dists,
        n_bootstrap=B,
        top1_param=top1_param,
        top1_selection_freq=top1_freq,
    )
