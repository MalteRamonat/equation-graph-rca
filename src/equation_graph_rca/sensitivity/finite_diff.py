"""Sensitivity matrix S(t) computation by central finite differences.

Stage 2 of the RCA pipeline.

For each candidate parameter p with nominal value p_nom:
  δ = perturbation_frac × p_nom
  S[t, p, s] = (V_s(t; p+δ) − V_s(t; p−δ)) / (2δ)
  (normalised: × p_nom / V_s_nom so units cancel)

The full S tensor has shape (T, P, S) where:
  T = number of sampled timepoints
  P = number of candidate parameters
  S = number of sensor variables

Parallelism: each parameter requires 2 simulations (p+δ and p−δ).
These are dispatched via concurrent.futures.ProcessPoolExecutor.
S is cached to a .parquet file; if the cache exists it is loaded directly.
"""
from __future__ import annotations

import logging
import pickle
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from equation_graph_rca.config.settings import ModelConfig, SensitivityConfig

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def compute_sensitivity_matrix(
    nominal_traj: pd.DataFrame,
    candidate_params: list[str],
    nominal_values: dict[str, float],
    model_cfg: ModelConfig,
    sens_cfg: SensitivityConfig,
    sensor_names: list[str],
    output_dir: Optional[Path] = None,
    cache: bool = True,
) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    """Compute the LTV sensitivity matrix S(t) by central finite differences.

    Args:
        nominal_traj: Time-indexed DataFrame from the nominal simulation.
            Index = time values; columns = variable names.
        candidate_params: List of parameter names to perturb.
        nominal_values: Dict mapping parameter name → nominal float value.
            Parameters not in this dict use 1.0 as nominal.
        model_cfg: Model configuration (mo_file, model_name, sim settings).
        sens_cfg: Sensitivity config (perturbation_frac, n_timepoints, …).
        sensor_names: Which columns of nominal_traj to include in S.
        output_dir: Where to save/load the cached S tensor.
        cache: If True, save to disk and reload from cache on subsequent calls.

    Returns:
        Tuple of:
          S_tensor  — np.ndarray shape (T, P, Nsensors), float32
          timepoints — np.ndarray shape (T,) of sampled time values
          param_names — list[str] of length P (same order as S_tensor axis 1)
          sensor_names_out — list[str] of length Nsensors (same order as axis 2)
    """
    cache_path = None
    if output_dir and cache:
        output_dir.mkdir(parents=True, exist_ok=True)
        cache_path = output_dir / "S_matrix.pkl"
        if cache_path.exists():
            logger.info("Loading cached S matrix from %s", cache_path)
            with open(cache_path, "rb") as fh:
                data = pickle.load(fh)
            return data["S"], data["timepoints"], data["params"], data["sensors"]

    # Sample timepoints uniformly from the trajectory
    t_all = nominal_traj.index.to_numpy(dtype=float)
    n_tp = min(sens_cfg.n_timepoints, len(t_all))
    tp_indices = np.linspace(0, len(t_all) - 1, n_tp, dtype=int)
    timepoints = t_all[tp_indices]

    # Select sensor columns that exist in the trajectory
    sensor_cols = [s for s in sensor_names if s in nominal_traj.columns]
    if not sensor_cols:
        raise ValueError(f"None of the requested sensors found in trajectory columns: {sensor_names}")

    nom_at_tp = nominal_traj.iloc[tp_indices][sensor_cols].to_numpy(dtype=float)  # (T, Ns)

    # Dispatch per-parameter central-FD simulations
    param_names = candidate_params
    n_params = len(param_names)
    n_sensors = len(sensor_cols)
    n_tp_actual = len(timepoints)

    S_tensor = np.zeros((n_tp_actual, n_params, n_sensors), dtype=np.float32)

    # Build per-parameter simulation tasks
    tasks = []
    for p in param_names:
        p_nom = nominal_values.get(p, 1.0)
        delta = sens_cfg.perturbation_frac * abs(p_nom)
        if delta == 0:
            delta = sens_cfg.perturbation_frac
        tasks.append((p, p_nom, delta))

    logger.info(
        "Computing S(t) for %d params × %d sensors × %d timepoints (workers=%d)",
        n_params, n_sensors, n_tp_actual, sens_cfg.parallel_workers,
    )

    # Avoid pickling issues with complex objects — run serially if 1 worker
    if sens_cfg.parallel_workers == 1:
        for i, (p, p_nom, delta) in enumerate(tasks):
            col_data = _compute_one_param_fd(
                p, p_nom, delta, timepoints, sensor_cols,
                model_cfg, sens_cfg.normalize, nom_at_tp,
            )
            S_tensor[:, i, :] = col_data
    else:
        # Build argument tuples for the subprocess worker
        futures_to_idx = {}
        with ProcessPoolExecutor(max_workers=sens_cfg.parallel_workers) as pool:
            for i, (p, p_nom, delta) in enumerate(tasks):
                fut = pool.submit(
                    _compute_one_param_fd,
                    p, p_nom, delta, timepoints, sensor_cols,
                    model_cfg, sens_cfg.normalize, nom_at_tp,
                )
                futures_to_idx[fut] = i

            done = 0
            for fut in as_completed(futures_to_idx):
                i = futures_to_idx[fut]
                try:
                    S_tensor[:, i, :] = fut.result()
                    done += 1
                    if done % max(1, n_params // 10) == 0:
                        logger.info("Sensitivity: %d/%d params done", done, n_params)
                except Exception as exc:
                    logger.error("Param %s failed: %s", param_names[i], exc)
                    # Leave column as zeros — will be flagged by screening

    if cache_path:
        with open(cache_path, "wb") as fh:
            pickle.dump({
                "S": S_tensor,
                "timepoints": timepoints,
                "params": param_names,
                "sensors": sensor_cols,
            }, fh)
        logger.info("S matrix cached to %s", cache_path)

    return S_tensor, timepoints, param_names, sensor_cols


def _compute_one_param_fd(
    param_name: str,
    p_nom: float,
    delta: float,
    timepoints: np.ndarray,
    sensor_cols: list[str],
    model_cfg: ModelConfig,
    normalize: bool,
    nom_at_tp: np.ndarray,
) -> np.ndarray:
    """Run the two perturbed simulations for one parameter and compute ∂V/∂p.

    This function runs in a subprocess (called via ProcessPoolExecutor).

    Returns:
        np.ndarray shape (T, Nsensors) — the column of S for this parameter.
    """
    # Import here to avoid pickling issues with module-level state
    from equation_graph_rca.simulation.backends.omc_backend import OMCBackend
    import tempfile, os

    backend = OMCBackend()

    def _run(val: float) -> np.ndarray:
        with tempfile.TemporaryDirectory() as tmpdir:
            df = backend.run(
                model_cfg,
                start_values={param_name: val},
                output_dir_override=tmpdir,
            )
        # Interpolate to requested timepoints
        cols = [c for c in sensor_cols if c in df.columns]
        t_sim = df.index.to_numpy(dtype=float)
        result = np.zeros((len(timepoints), len(sensor_cols)), dtype=float)
        for j, col in enumerate(sensor_cols):
            if col in df.columns:
                result[:, j] = np.interp(timepoints, t_sim, df[col].to_numpy(dtype=float))
        return result

    try:
        V_plus = _run(p_nom + delta)
        V_minus = _run(p_nom - delta)
    except Exception as exc:
        logger.warning("FD simulation failed for %s: %s — column set to zero", param_name, exc)
        return np.zeros((len(timepoints), len(sensor_cols)), dtype=np.float32)

    dV_dp = (V_plus - V_minus) / (2.0 * delta)   # (T, Ns)

    if normalize:
        # Relative signed: (∂V/∂p) × (p_nom / V_nom) — dimensionless
        with np.errstate(divide="ignore", invalid="ignore"):
            nom_safe = np.where(np.abs(nom_at_tp) > 1e-12, nom_at_tp, 1.0)
            dV_dp = dV_dp * (p_nom / nom_safe)

    return dV_dp.astype(np.float32)
