"""Scale-weighted greedy Orthogonal Matching Pursuit — Stage 6 (primary).

OMP solves the attribution problem:  ΔV ≈ S·ΔP
where S is the sensitivity matrix (T×P) and ΔP is the unknown parameter
deviation vector.

Scale weighting (prior-informed):
  S_tilde[:,p] = S[:,p] · scale_p
Reparametrise ΔP_p = scale_p · z_p (deviation measured in prior-scale units),
so the design column in z-space is (∂V/∂p)·scale_p — i.e. the ΔV produced by a
one-prior-scale change in p.  This puts every column in uniform sensor units
before the inner-product step, so OMP selection is not biased toward parameters
with tiny nominal values (whose raw ∂V/∂p is huge).

Stopping criterion:
  - cumulative explained share ≥ explained_share_target  (default 95%)
  - marginal gain < marginal_gain_threshold               (default 1%)
  - number of selected parameters ≥ omp_max_iter          (safety cap)

Per-phase solve: OMP is run independently on each phase's (weighted) rows,
then phase results are fused by information-content-weighted averaging.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

from equation_graph_rca.config.settings import InversionConfig
from equation_graph_rca.inversion.explained_share import ExplainedShareResult, compute_explained_share
from equation_graph_rca.priors.prior_builder import PriorSpec
from equation_graph_rca.phases.event_detection import PhaseSegment

logger = logging.getLogger(__name__)


@dataclass
class OmpResult:
    """Full OMP inversion result."""

    active_params: list[str]
    delta_P: dict[str, float]       # estimated ΔP per selected param
    es: ExplainedShareResult        # explained share metrics
    residual: np.ndarray            # final residual vector (T*Ns,)
    omp_iterations: list[dict]      # per-iteration diagnostics
    per_phase: list[dict] = field(default_factory=list)


def greedy_omp(
    S_stacked: np.ndarray,
    delta_V_stacked: np.ndarray,
    param_names: list[str],
    priors: dict[str, PriorSpec],
    cfg: InversionConfig,
) -> OmpResult:
    """Greedy OMP on the stacked (T×Ns flattened) system.

    Args:
        S_stacked: Shape (T, Ns, P) → internally flattened to (T*Ns, P).
            OR already (n_rows, P) if caller has pre-flattened.
        delta_V_stacked: Shape (T, Ns) or (n_rows,) pre-flattened.
        param_names: Length-P list of parameter names.
        priors: Dict mapping param name → PriorSpec (for scale weighting).
        cfg: Inversion config.

    Returns:
        OmpResult with selected parameters, estimated ΔP, explained share.
    """
    # Flatten if needed
    if S_stacked.ndim == 3:
        T, P, Ns = S_stacked.shape   # S_stacked is (T, P, Ns)
        # Transpose to (T, Ns, P) so rows are [time×sensor] and cols are parameters.
        # dV is (T, Ns) → reshape gives [t0s0, t0s1, ..., t0sNs-1, t1s0, ...].
        # S must match this ordering: S_mat[t*Ns+s, p] = S[t, p, s].
        S_mat = S_stacked.transpose(0, 2, 1).reshape(T * Ns, P).astype(float)
        dV_vec = delta_V_stacked.reshape(T * Ns).astype(float)
    else:
        S_mat = S_stacked.astype(float)
        dV_vec = delta_V_stacked.astype(float)
        P = S_mat.shape[1]

    # Build scale vector (one per param)
    scales = np.array([priors[p].scale if p in priors else 1.0 for p in param_names], dtype=float)
    scales = np.where(scales > 1e-12, scales, 1.0)   # floor at 1 to avoid NaN

    # Pre-scale columns: A[:,p] = (∂V/∂p)·scale_p is the ΔV from a one-prior-scale
    # move in p, putting all columns in uniform sensor units for fair selection.
    S_tilde = S_mat * scales[np.newaxis, :]   # (n_rows, P)

    dV_norm_sq = float(np.dot(dV_vec, dV_vec))
    if dV_norm_sq < 1e-24:
        logger.info("OMP: zero deviation — returning trivial solution")
        return OmpResult(
            active_params=[],
            delta_P={},
            es=compute_explained_share(dV_vec, np.empty((len(dV_vec), 0)), np.array([]), []),
            residual=dV_vec.copy(),
            omp_iterations=[],
        )

    remaining = list(range(P))
    active: list[int] = []
    residual = dV_vec.copy()
    omp_iters: list[dict] = []
    residual_history: list[np.ndarray] = []
    cumulative_es = 0.0

    for step in range(cfg.omp_max_iter):
        if not remaining:
            break

        # Inner products of residual with each remaining scaled column
        inner = np.array([float(np.dot(residual, S_tilde[:, j])) for j in remaining])
        best_local = int(np.argmax(np.abs(inner)))
        best_j = remaining[best_local]
        best_inner = float(inner[best_local])

        # Add to active set
        active.append(best_j)
        remaining.remove(best_j)

        # Least-squares solve on the active set (in UN-scaled space)
        S_active = S_mat[:, active]
        delta_P_vec, *_ = np.linalg.lstsq(S_active, dV_vec, rcond=None)

        # Update residual
        residual = dV_vec - S_active @ delta_P_vec
        res_norm_sq = float(np.dot(residual, residual))
        step_es = 1.0 - res_norm_sq / dV_norm_sq
        marginal_gain = step_es - cumulative_es
        cumulative_es = step_es
        residual_history.append(residual.copy())

        omp_iters.append({
            "step": step + 1,
            "param": param_names[best_j],
            "inner_product": best_inner,
            "delta_P": float(delta_P_vec[-1]),
            "cumulative_es": cumulative_es,
            "marginal_gain": marginal_gain,
        })

        logger.debug(
            "OMP step %d: %s  ES=%.3f  marginal=%.4f",
            step + 1, param_names[best_j], cumulative_es, marginal_gain,
        )

        # Stopping criteria
        if cumulative_es >= cfg.explained_share_target:
            logger.info(
                "OMP converged at step %d (ES=%.3f ≥ target=%.3f)",
                step + 1, cumulative_es, cfg.explained_share_target,
            )
            break
        if marginal_gain < cfg.marginal_gain_threshold and step > 0:
            logger.info(
                "OMP stopped at step %d (marginal gain %.4f < threshold %.4f)",
                step + 1, marginal_gain, cfg.marginal_gain_threshold,
            )
            break

    # Final solve on active set
    active_names = [param_names[j] for j in active]
    if active:
        S_active = S_mat[:, active]
        delta_P_final, *_ = np.linalg.lstsq(S_active, dV_vec, rcond=None)
        delta_P_dict = {param_names[j]: float(delta_P_final[k]) for k, j in enumerate(active)}
    else:
        delta_P_dict = {}
        S_active = np.empty((len(dV_vec), 0))
        delta_P_final = np.array([])

    es = compute_explained_share(
        dV_vec,
        S_active,
        delta_P_final,
        active_names,
        omp_residuals=residual_history,
    )

    logger.info(
        "OMP final: %d params selected, ES=%.3f, residual norm=%.4f",
        len(active), es.total_es, es.residual_norm,
    )

    return OmpResult(
        active_params=active_names,
        delta_P=delta_P_dict,
        es=es,
        residual=residual,
        omp_iterations=omp_iters,
    )


def solve_per_phase_and_fuse(
    S_tensor: np.ndarray,
    delta_V: np.ndarray,
    timepoints: np.ndarray,
    param_names: list[str],
    priors: dict[str, PriorSpec],
    segments: list[PhaseSegment],
    cfg: InversionConfig,
) -> tuple[OmpResult, list[dict]]:
    """Run OMP per phase, then fuse by information-content weighting.

    Per-phase diagnostics show which parameters explain which phases.

    Args:
        S_tensor: Shape (T, P, Ns).
        delta_V: Shape (T, Ns).
        timepoints: Shape (T,).
        param_names: Length-P parameter names.
        priors: Prior specs for scale weighting.
        segments: Phase segments with per-timepoint weights.
        cfg: Inversion config.

    Returns:
        Tuple of:
          fused_result — OmpResult from solving the full weighted system
          per_phase_results — list of per-phase diagnostic dicts
    """
    T, P, Ns = S_tensor.shape

    # Collect per-phase results
    per_phase: list[dict] = []
    for seg in segments:
        mask = (timepoints >= seg.start_t) & (timepoints <= seg.end_t)
        n_seg = int(mask.sum())
        if n_seg < 2:
            continue

        S_seg = S_tensor[mask]   # (T_seg, P, Ns)
        dV_seg = delta_V[mask]   # (T_seg, Ns)
        w_seg = seg.weights[:n_seg] if len(seg.weights) >= n_seg else np.ones(n_seg)

        # Transpose to (T_seg, Ns, P) then flatten to (T_seg*Ns, P)
        S_flat = S_seg.transpose(0, 2, 1).reshape(n_seg * Ns, P).astype(float)
        dV_flat = dV_seg.reshape(n_seg * Ns).astype(float)

        # Apply information-content weights: each timepoint's Ns rows get the same weight
        w_rep = np.repeat(w_seg.astype(float), Ns)
        S_flat_w = S_flat * w_rep[:, np.newaxis]
        dV_flat_w = dV_flat * w_rep

        result_p = greedy_omp(S_flat_w, dV_flat_w, param_names, priors, cfg)
        per_phase.append({
            "label": seg.label,
            "start_t": seg.start_t,
            "end_t": seg.end_t,
            "active_params": result_p.active_params,
            "delta_P": result_p.delta_P,
            "total_es": result_p.es.total_es,
        })

    # Fuse: solve the full weighted system
    # Build weight vector from all segments
    weights_all = np.ones(T, dtype=float)
    for seg in segments:
        mask = (timepoints >= seg.start_t) & (timepoints <= seg.end_t)
        n_seg = int(mask.sum())
        if n_seg == 0:
            continue
        w_seg = seg.weights[:n_seg] if len(seg.weights) >= n_seg else np.ones(n_seg)
        weights_all[mask] = w_seg[:n_seg]

    # Transpose to (T, Ns, P) then flatten to (T*Ns, P)
    S_flat_full = S_tensor.transpose(0, 2, 1).reshape(T * Ns, P).astype(float)
    dV_flat_full = delta_V.reshape(T * Ns).astype(float)
    w_rep_full = np.repeat(weights_all.astype(float), Ns)

    fused = greedy_omp(
        S_flat_full * w_rep_full[:, np.newaxis],
        dV_flat_full * w_rep_full,
        param_names, priors, cfg,
    )
    fused.per_phase = per_phase

    return fused, per_phase
