"""Linearity guard — Stage 9.

Chi-square test of the unexplained residual against the independently-estimated
noise level σ.

Under the null hypothesis (linear model correct + noise only):
  ||r||² / σ²_eff ~ χ²(df)
where df = n_rows (degrees of freedom after subtracting active parameters).

If p-value < alpha (default 0.05), the residual is too large to be explained
by measurement noise alone.  This flags either:
  - Linearity violated (fault too large for linear approximation)
  - True cause is NOT in the candidate set

Optional: Gauss-Newton refinement re-simulates with estimated ΔP and
re-linearises at the updated operating point (one iteration).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from scipy import stats

logger = logging.getLogger(__name__)


@dataclass
class LinearityGuardResult:
    """Outcome of the linearity guard test."""

    chi2_statistic: float
    p_value: float
    degrees_of_freedom: int
    sigma_eff: float           # effective σ used for the test
    passed: bool               # True if residual is consistent with noise
    flag_message: str


def linearity_guard_test(
    residual: np.ndarray,
    sigma_vec: np.ndarray,
    n_active_params: int,
    alpha: float = 0.05,
) -> LinearityGuardResult:
    """Chi-square test on the unexplained OMP residual.

    Args:
        residual: Flattened residual vector r = ΔV − S·ΔP̂, shape (n_rows,).
        sigma_vec: Per-row noise standard deviations, shape (n_rows,).
            Typically broadcast from per-sensor σ estimates.
        n_active_params: Number of parameters selected by OMP.
            Reduces degrees of freedom.
        alpha: Significance level for the chi-square test (default 0.05).

    Returns:
        LinearityGuardResult with test outcome and flag message.
    """
    n = len(residual)
    df = max(1, n - n_active_params)

    # Normalise residual by σ
    sigma_safe = np.where(sigma_vec > 1e-12, sigma_vec, 1.0)
    normalised = residual / sigma_safe
    chi2_stat = float(np.sum(normalised ** 2))
    p_value = float(1.0 - stats.chi2.cdf(chi2_stat, df=df))
    sigma_eff = float(np.mean(sigma_vec))

    passed = p_value >= alpha
    if passed:
        flag = f"Linearity guard PASSED (p={p_value:.4f} ≥ α={alpha}). Residual consistent with noise."
    else:
        flag = (
            f"Linearity guard FAILED (p={p_value:.4f} < α={alpha}). "
            f"χ²={chi2_stat:.1f} >> df={df}. "
            "Possible causes: fault size exceeds linear regime, or cause not in candidate set."
        )

    logger.info(flag)

    return LinearityGuardResult(
        chi2_statistic=chi2_stat,
        p_value=p_value,
        degrees_of_freedom=df,
        sigma_eff=sigma_eff,
        passed=passed,
        flag_message=flag,
    )
