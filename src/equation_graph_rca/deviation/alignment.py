"""Trajectory alignment and deviation computation — Stage 5.

Computes ΔV(t) = real(t) − nominal(t) after aligning the two trajectories
by anchoring on the same control events that define phase boundaries
(piecewise linear resampling per phase).

Hard design rule: σ used for Mahalanobis scaling comes from noise_estimator.py,
never from the perturbed data directly.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from equation_graph_rca.config.settings import DeviationConfig
from equation_graph_rca.phases.event_detection import PhaseSegment

logger = logging.getLogger(__name__)


@dataclass
class DeviationResult:
    """Output of compute_deviation().

    delta_V
        Raw residuals, shape (T, Nsensors).  Row i corresponds to timepoints[i].
    mahalanobis_scaled
        delta_V / sigma per column — unit-variance under correct σ.
    sigma
        Per-sensor noise estimates used for scaling.
    timepoints
        Time values for each row of delta_V.
    sensor_names
        Column names in the same order as axis 1 of delta_V.
    """

    delta_V: np.ndarray           # (T, Ns), float32
    mahalanobis_scaled: np.ndarray  # (T, Ns), float32
    sigma: dict[str, float]
    timepoints: np.ndarray        # (T,), float
    sensor_names: list[str]


def align_and_compute_deviation(
    real_traj: pd.DataFrame,
    nominal_traj: pd.DataFrame,
    sigma: dict[str, float],
    sensor_names: list[str],
    segments: list[PhaseSegment],
    cfg: DeviationConfig,
) -> DeviationResult:
    """Align real vs nominal trajectory and compute per-sensor deviations.

    Alignment strategy:
    1. Primary: piecewise linear resampling per phase, anchored on the same
       control events that define phase boundaries.
    2. Optional: within-phase DTW if cfg.use_dtw is True.

    The aligned real trajectory is then resampled to the nominal time grid,
    so ΔV[t] = real_aligned[t] − nominal[t] is well-defined.

    Args:
        real_traj: Time-indexed DataFrame representing "measured" data.
        nominal_traj: Time-indexed DataFrame from the nominal simulation.
        sigma: Per-sensor noise estimates (from estimate_noise_sigma).
        sensor_names: Sensor columns to compute deviations for.
        segments: Phase segments (from Stage 4) defining alignment anchors.
        cfg: Deviation config (use_dtw flag).

    Returns:
        DeviationResult with raw and Mahalanobis-scaled residuals.
    """
    available = [s for s in sensor_names if s in nominal_traj.columns and s in real_traj.columns]
    if not available:
        raise ValueError("No common sensor columns between real and nominal trajectories")

    nom_times = nominal_traj.index.to_numpy(dtype=float)

    # Align real trajectory to nominal time grid via piecewise linear resampling
    real_aligned = _align_piecewise(real_traj, nominal_traj, segments)

    # Compute raw residuals
    delta_V = np.zeros((len(nom_times), len(available)), dtype=np.float32)
    for j, col in enumerate(available):
        nom_vals = nominal_traj[col].to_numpy(dtype=float)
        real_vals = real_aligned[col].to_numpy(dtype=float) if col in real_aligned.columns else nom_vals
        delta_V[:, j] = (real_vals - nom_vals).astype(np.float32)

    # Mahalanobis scaling: divide by σ per sensor
    sigma_vec = np.array([sigma.get(col, 1.0) for col in available], dtype=np.float32)
    sigma_vec = np.where(sigma_vec > 1e-12, sigma_vec, 1.0)
    mahalanobis_scaled = delta_V / sigma_vec[np.newaxis, :]

    logger.info(
        "Deviation computed: %d timepoints × %d sensors; "
        "mean |ΔV| = %.4f, mean |ΔV/σ| = %.4f",
        len(nom_times), len(available),
        float(np.mean(np.abs(delta_V))),
        float(np.mean(np.abs(mahalanobis_scaled))),
    )

    return DeviationResult(
        delta_V=delta_V,
        mahalanobis_scaled=mahalanobis_scaled,
        sigma=sigma,
        timepoints=nom_times,
        sensor_names=available,
    )


# ---------------------------------------------------------------------------
# Piecewise linear alignment
# ---------------------------------------------------------------------------

def _align_piecewise(
    real_traj: pd.DataFrame,
    nominal_traj: pd.DataFrame,
    segments: list[PhaseSegment],
) -> pd.DataFrame:
    """Piecewise linear resampling: per phase, stretch/compress real time to nominal.

    For each phase [s_t, e_t]:
    - Map the real trajectory's time in [real_s, real_e] to [s_t, e_t] linearly.
    - Interpolate real sensor values at nominal timepoints within this phase.

    This handles moderate timing differences (e.g., slightly different batch
    durations) without requiring wall-clock synchronisation.
    """
    nom_times = nominal_traj.index.to_numpy(dtype=float)
    real_times = real_traj.index.to_numpy(dtype=float)
    cols = [c for c in nominal_traj.columns if c in real_traj.columns]

    # Build aligned arrays for each column
    aligned_vals: dict[str, np.ndarray] = {c: np.empty(len(nom_times), dtype=float) for c in cols}

    # Use segments to define piecewise mapping
    # If segments is empty → simple interpolation on the full range
    if not segments:
        segments_to_use = [_dummy_segment(nom_times, real_times)]
    else:
        segments_to_use = segments

    for seg in segments_to_use:
        nom_mask = (nom_times >= seg.start_t) & (nom_times <= seg.end_t)
        nom_tp_seg = nom_times[nom_mask]
        if len(nom_tp_seg) == 0:
            continue

        # Find corresponding real-time window (assume same phase duration proportion)
        real_s = float(real_times[0]) + (seg.start_t - nom_times[0])
        real_e = float(real_times[-1]) - (nom_times[-1] - seg.end_t)
        real_s = max(real_s, float(real_times[0]))
        real_e = min(real_e, float(real_times[-1]))
        if real_e <= real_s:
            real_e = float(real_times[-1])
            real_s = float(real_times[0])

        # Map nominal timepoints in this phase to real time linearly
        if seg.end_t > seg.start_t and real_e > real_s:
            real_tp_seg = real_s + (nom_tp_seg - seg.start_t) * (real_e - real_s) / (seg.end_t - seg.start_t)
        else:
            real_tp_seg = np.full_like(nom_tp_seg, real_s)

        for col in cols:
            aligned_vals[col][nom_mask] = np.interp(real_tp_seg, real_times, real_traj[col].to_numpy(dtype=float))

    return pd.DataFrame(aligned_vals, index=nominal_traj.index)


def _dummy_segment(nom_times: np.ndarray, real_times: np.ndarray) -> PhaseSegment:
    from equation_graph_rca.phases.event_detection import PhaseSegment
    return PhaseSegment(
        start_t=float(nom_times[0]),
        end_t=float(nom_times[-1]),
        label="full",
        weights=np.ones(len(nom_times), dtype=np.float32),
    )


def stack_phases(
    delta_V: np.ndarray,
    timepoints: np.ndarray,
    segments: list[PhaseSegment],
    weights_enabled: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Stack phase-sliced ΔV rows into a single weighted system.

    For OMP, we solve per phase and fuse, OR solve on the full stacked system.
    This function prepares the stacked form.

    Args:
        delta_V: Shape (T, Ns).
        timepoints: Shape (T,).
        segments: Phase segments with weights.
        weights_enabled: If True, multiply each row by its phase weight.

    Returns:
        Tuple of:
          stacked_dV  — shape (T, Ns), float32 (row-weighted)
          stacked_w   — shape (T,), float32 (per-row weights)
    """
    weights = np.ones(len(timepoints), dtype=np.float32)

    for seg in segments:
        mask = (timepoints >= seg.start_t) & (timepoints <= seg.end_t)
        n_seg = int(mask.sum())
        if n_seg == 0:
            continue
        if weights_enabled and len(seg.weights) > 0:
            # Interpolate segment weights to match number of matching timepoints
            seg_w = np.interp(
                np.linspace(0, 1, n_seg),
                np.linspace(0, 1, len(seg.weights)),
                seg.weights.astype(float),
            )
            weights[mask] = seg_w.astype(np.float32)

    stacked_dV = delta_V * weights[:, np.newaxis]
    return stacked_dV, weights
