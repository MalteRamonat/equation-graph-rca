"""Iterative re-linearization (quasi-Gauss-Newton) — counters superposition error.

The linear inversion solves ΔV ≈ S·ΔP using the Jacobian S linearised at the
*nominal* operating point.  For larger or multiple simultaneous faults the true
forward map is nonlinear, so the single linear solve is biased and ignores
cross-terms (flaw B6).

This module refines the estimate using the *true* nonlinear forward model for the
residual while reusing the nominal Jacobian for the update (a fixed-Jacobian
Gauss-Newton iteration):

  r_k   = ΔV_obs − ( model(p̂_k) − model(p_nom) )      # residual via the real model
  Δ_k   = argmin_Δ ‖ S_active · Δ − r_k ‖              # update via the nominal Jacobian
  p̂_{k+1} = p̂_k + Δ_k

This needs only one forward simulation per iteration (no Jacobian recompute) yet
converges toward the ΔP that makes the *nonlinear* model reproduce the observation
within the active subspace.  Optionally the active Jacobian columns are recomputed
at p̂ each iteration (full Gauss-Newton) via ``relinearize_fn``.

The forward model is injected as a callback so this is model-agnostic and unit
testable without OMC.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

logger = logging.getLogger(__name__)

# Predicted deviation Δŷ = model(p̂) − model(p_nom), flattened to match ΔV_obs.
ForwardDeltaFn = Callable[[dict], np.ndarray]
# Optional re-linearisation: returns the active Jacobian (n_rows, k) at p̂.
RelinearizeFn = Callable[[dict], np.ndarray]


@dataclass
class RefineResult:
    """Output of iterative_refine."""

    delta_P: dict[str, float]            # refined absolute ΔP per active param
    residual_norm: float                 # ‖ΔV_obs − Δŷ(p̂)‖ after refinement
    initial_residual_norm: float         # same, before refinement (iteration 0)
    n_iterations: int
    converged: bool
    history: list[float] = field(default_factory=list)   # residual norm per iteration


def iterative_refine(
    delta_V_obs: np.ndarray,
    S_active: np.ndarray,
    active_params: list[str],
    delta_P_init: dict[str, float],
    nominal_values: dict[str, float],
    forward_delta_fn: ForwardDeltaFn,
    n_iterations: int,
    relinearize_fn: Optional[RelinearizeFn] = None,
    tol: float = 1e-9,
) -> RefineResult:
    """Refine an absolute-ΔP estimate against the true nonlinear forward model.

    Args:
        delta_V_obs: Observed deviation, shape (n_rows,) — same flattening/units as S_active.
        S_active: Nominal Jacobian for the active params, shape (n_rows, k).
        active_params: Names of the k active params (order matches S_active columns).
        delta_P_init: Initial absolute ΔP per active param (from OMP).
        nominal_values: Nominal absolute parameter values.
        forward_delta_fn: Callback param_values_dict → predicted deviation Δŷ (n_rows,).
            Must return model(p̂) − model(p_nom) at the same rows as delta_V_obs.
        n_iterations: Number of refinement iterations (≥1; caller gates on >0).
        relinearize_fn: Optional callback → refreshed active Jacobian at p̂ (full GN).
        tol: Stop early if an update's norm falls below this.

    Returns:
        RefineResult with the refined ΔP and residual diagnostics.
    """
    dV = np.asarray(delta_V_obs, dtype=float).ravel()
    S_act = np.asarray(S_active, dtype=float)

    # Current absolute parameter estimate p̂ and ΔP vector aligned with active_params.
    delta_P = np.array([float(delta_P_init.get(p, 0.0)) for p in active_params], dtype=float)

    def _param_dict(dp: np.ndarray) -> dict[str, float]:
        return {p: nominal_values.get(p, 0.0) + dp[i] for i, p in enumerate(active_params)}

    def _resid_norm(dp: np.ndarray) -> float:
        pred = np.asarray(forward_delta_fn(_param_dict(dp)), dtype=float).ravel()
        return float(np.linalg.norm(dV - pred))

    initial_norm = _resid_norm(delta_P)
    history: list[float] = [initial_norm]
    converged = False

    for it in range(max(1, n_iterations)):
        pred = np.asarray(forward_delta_fn(_param_dict(delta_P)), dtype=float).ravel()
        r = dV - pred

        if relinearize_fn is not None:
            S_act = np.asarray(relinearize_fn(_param_dict(delta_P)), dtype=float)

        update, *_ = np.linalg.lstsq(S_act, r, rcond=None)
        delta_P = delta_P + update

        norm = _resid_norm(delta_P)
        history.append(norm)
        logger.debug("Refine iter %d: residual %.4g → %.4g", it + 1, history[-2], norm)

        if float(np.linalg.norm(update)) < tol:
            converged = True
            break

    return RefineResult(
        delta_P={p: float(delta_P[i]) for i, p in enumerate(active_params)},
        residual_norm=history[-1],
        initial_residual_norm=initial_norm,
        n_iterations=len(history) - 1,
        converged=converged,
        history=history,
    )
