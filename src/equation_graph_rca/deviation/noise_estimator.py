"""Per-sensor noise σ estimation — Stage 5.

HARD DESIGN RULE: σ is estimated ONLY from the nominal/baseline simulation.
It is NEVER derived from the perturbed data or the data generator.

Priority order for σ:
  1. Configured sensor_noise dict (ModelConfig.sensor_noise) — use directly.
     This is the correct approach for pseudo-real / synthetic data where no
     measurement noise exists in the trajectory, and for real data where sensor
     datasheets specify the precision.
  2. MAD-based estimation from the nominal trajectory — used when no configured
     value is available.  Requires real noisy measurements; on a noiseless
     simulation it produces near-zero σ which is NOT a valid noise estimate.

MAD estimator:  σ_MAD = median(|x - median(x)|) / 0.6745
This is the Gaussian-consistent MAD estimator, resistant to outliers
and to the transient peaks that appear at phase transitions.
"""
from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd

from equation_graph_rca.config.settings import DeviationConfig

logger = logging.getLogger(__name__)


def estimate_noise_sigma(
    nominal_traj: pd.DataFrame,
    sensor_names: list[str],
    cfg: DeviationConfig,
    configured_noise: Optional[dict[str, float]] = None,
) -> dict[str, float]:
    """Estimate per-sensor noise standard deviation.

    Priority:
      1. configured_noise dict — used directly when provided (correct for synthetic data).
      2. MAD-based estimation from the nominal trajectory — fallback for real noisy data.

    Args:
        nominal_traj: Time-indexed DataFrame from the nominal simulation.
        sensor_names: List of sensor column names.
        cfg: Deviation config (quiet_dx_percentile, min_quiet_points).
        configured_noise: Optional dict sensor → absolute σ (from ModelConfig.sensor_noise).
            When a sensor appears here its value is used directly; MAD is not computed.

    Returns:
        Dict mapping sensor name → σ (float, > 0).
    """
    sigmas: dict[str, float] = {}

    # --- Priority 1: use configured values directly ---
    if configured_noise:
        for s in sensor_names:
            if s in configured_noise:
                v = float(configured_noise[s])
                sigmas[s] = v if v > 0 else 1e-6
        configured = set(sigmas.keys())
        remaining = [s for s in sensor_names if s not in configured]
        if remaining:
            logger.info(
                "σ: using configured values for %d sensors, MAD fallback for %d",
                len(configured), len(remaining),
            )
        else:
            logger.info("σ: all %d sensors using configured precision values", len(sigmas))
            return sigmas
        sensor_names = remaining  # estimate the rest from MAD

    # --- Priority 2: MAD from nominal trajectory ---
    times = nominal_traj.index.to_numpy(dtype=float)
    if len(times) < 2:
        logger.warning("Trajectory too short for σ estimation — using fallback σ = 1e-3")
        for s in sensor_names:
            sigmas.setdefault(s, 1e-3)
        return sigmas

    available = [s for s in sensor_names if s in nominal_traj.columns]
    if not available:
        logger.warning("No sensor columns found in trajectory for MAD estimation")
        for s in sensor_names:
            sigmas.setdefault(s, 1e-3)
        return sigmas

    dt = np.diff(times)
    dt = np.where(dt > 0, dt, 1.0)

    # Compute per-timestep mean normalised |dx/dt| across all sensors
    mean_abs_dx = np.zeros(len(times) - 1)
    n_used = 0
    for col in available:
        vals = nominal_traj[col].to_numpy(dtype=float)
        sigma_col = float(np.std(vals))
        if sigma_col < 1e-12:
            continue
        dx = np.abs(np.diff(vals)) / (sigma_col * dt)
        mean_abs_dx += dx
        n_used += 1

    if n_used > 0:
        mean_abs_dx /= n_used

    # Select quietest fraction of interior timesteps
    n_inner = len(times) - 1   # number of intervals
    n_quiet = max(cfg.min_quiet_points, int(cfg.quiet_dx_percentile * n_inner))
    n_quiet = min(n_quiet, n_inner)

    quiet_interval_indices = np.argsort(mean_abs_dx)[:n_quiet]
    # Convert to timestep indices (the start of each interval)
    quiet_tp_indices = sorted(set(quiet_interval_indices) | set(quiet_interval_indices + 1))
    quiet_tp_indices = [i for i in quiet_tp_indices if i < len(times)]

    logger.info(
        "Noise estimation: using %d/%d quiet timesteps (percentile=%.2f)",
        len(quiet_tp_indices), len(times), cfg.quiet_dx_percentile,
    )

    for col in available:
        vals = nominal_traj[col].iloc[quiet_tp_indices].to_numpy(dtype=float)
        if len(vals) < 2:
            sigmas[col] = 1e-6
            continue

        med = float(np.median(vals))
        mad = float(np.median(np.abs(vals - med)))
        sigma_mad = mad / 0.6745   # Gaussian-consistent MAD

        if sigma_mad < 1e-9:
            # Near-zero MAD (noiseless simulation): floor at 0.1% of signal range
            sig_range = float(np.max(vals) - np.min(vals))
            sigma_mad = max(1e-6, sig_range * 0.001)
            logger.debug(
                "σ MAD for %s near zero → using range floor: %.2e", col, sigma_mad
            )

        sigmas[col] = sigma_mad

    return sigmas
