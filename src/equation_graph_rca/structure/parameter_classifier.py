"""Parameter classification into geometry / degradation / operating classes.

Each candidate parameter is assigned to one of three classes based on:
  1. SI type from OMCVariable.type_name
  2. Regex/keyword matching on the parameter name
  3. Fallback: 'degradation' (widest scale, conservative)

The classification determines the scale factor used in Stage 3 (priors)
and the soft regulariser in Stage 6 (OMP/Ridge inversion).
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Literal

from equation_graph_rca.config.settings import PriorConfig
from equation_graph_rca.structure.omc_interface import OMCData

logger = logging.getLogger(__name__)

ParameterClass = Literal["geometry", "degradation", "operating"]
SignConstraint = Literal["+", "-", "±"]


@dataclass
class ClassificationResult:
    """Classification output for one parameter."""

    name: str
    param_class: ParameterClass
    sign: SignConstraint
    nominal_value: float
    scale: float        # = nominal_value × class_factor
    comment: str = ""   # human-readable reason for classification


def classify_parameters(
    candidate_names: list[str],
    omc_data: OMCData,
    prior_cfg: PriorConfig,
    nominal_values: dict[str, float] | None = None,
) -> dict[str, ClassificationResult]:
    """Classify each candidate parameter into geometry/degradation/operating.

    Args:
        candidate_names: Names of parameters to classify.
        omc_data: Parsed OMC data (provides type_name and comment).
        prior_cfg: Config containing regex patterns and class factors.
        nominal_values: Optional map of param_name → nominal simulation value.
            If missing, defaults to 1.0 for scale computation.

    Returns:
        Dict mapping parameter name → ClassificationResult.
    """
    results: dict[str, ClassificationResult] = {}
    nom = nominal_values or {}

    geo_patterns = [re.compile(p, re.IGNORECASE) for p in prior_cfg.geometry_patterns]
    op_patterns = [re.compile(p, re.IGNORECASE) for p in prior_cfg.operating_patterns]
    pos_sign_kw = [kw.lower() for kw in prior_cfg.positive_sign_keywords]
    neg_sign_kw = [kw.lower() for kw in prior_cfg.negative_sign_keywords]

    for name in candidate_names:
        var = omc_data.var_by_name.get(name)
        nominal = nom.get(name, 1.0)
        comment_text = (var.comment if var else "").lower()
        name_lower = name.lower()

        # --- classify ---
        param_class: ParameterClass
        reason: str
        if any(p.search(name) for p in geo_patterns):
            param_class = "geometry"
            reason = "geometry pattern match"
        elif any(p.search(name) for p in op_patterns):
            param_class = "operating"
            reason = "operating pattern match"
        else:
            param_class = "degradation"
            reason = "fallback (no pattern matched)"

        # --- sign constraint ---
        sign: SignConstraint
        if any(kw in name_lower or kw in comment_text for kw in pos_sign_kw):
            sign = "+"
            reason += "; positive-only SI type"
        elif any(kw in name_lower or kw in comment_text for kw in neg_sign_kw):
            sign = "-"
            reason += "; negative-only SI type"
        else:
            sign = "±"

        scale = abs(nominal) * prior_cfg.class_factors[param_class]
        if scale == 0:
            scale = prior_cfg.class_factors[param_class]   # fallback for zero nominal

        results[name] = ClassificationResult(
            name=name,
            param_class=param_class,
            sign=sign,
            nominal_value=nominal,
            scale=scale,
            comment=reason,
        )

    return results


def select_wear_candidates(
    candidate_names: list[str],
    exclude_patterns: list[str],
    nominal_values: dict[str, float] | None = None,
    min_abs_nominal: float = 1e-9,
) -> list[int]:
    """Return indices of candidates that are plausible, diagnosable wear faults.

    Drops two kinds of parameters:
      1. Non-wear physical / structural design constants (gravity, parallel-pipe
         counts, flow-model nominal references, …) matched by ``exclude_patterns``.
      2. Parameters with a ~zero nominal value.  Faults are modelled as a
         *relative* deviation p·(1±δ); a zero nominal cannot be perturbed
         relatively (the fault collapses to no change), so such parameters are
         undiagnosable by construction and would otherwise appear as degenerate
         null test cases.

    Matching is case-insensitive regex search against the parameter name.

    Args:
        candidate_names: Ordered parameter names.
        exclude_patterns: Regex patterns identifying non-wear parameters
            (see PriorConfig.exclude_patterns).
        nominal_values: Optional map param → nominal value, for the zero-nominal
            screen.  If None, only the pattern screen is applied.
        min_abs_nominal: Minimum |nominal| for a parameter to be diagnosable.

    Returns:
        Sorted list of indices into candidate_names to KEEP.  Returned as
        indices (not names) so callers can slice an aligned sensitivity tensor.
    """
    pats = [re.compile(p, re.IGNORECASE) for p in exclude_patterns]
    keep: list[int] = []
    dropped: list[str] = []
    for i, name in enumerate(candidate_names):
        if any(p.search(name) for p in pats):
            dropped.append(name)
        elif nominal_values is not None and abs(nominal_values.get(name, 1.0)) < min_abs_nominal:
            dropped.append(f"{name}(nom~0)")
        else:
            keep.append(i)
    if dropped:
        logger.info("Wear-candidate filter: dropped %d non-wear/undiagnosable params: %s",
                    len(dropped), ", ".join(dropped))
    return keep


def filter_candidates_by_influence(
    candidate_names: list[str],
    influence_table: "import pandas; pandas.DataFrame",  # type: ignore[name-defined]
    sensor_names: list[str],
) -> list[str]:
    """Pre-filter candidates to those with any transitive influence on sensors.

    Params that cannot reach any sensor variable are structurally unobservable;
    exclude them from sensitivity computation to save compute time.

    Args:
        candidate_names: Full candidate list.
        influence_table: Transitive influence table (params × all variables).
        sensor_names: Variables used as sensors.

    Returns:
        Subset of candidate_names that can influence at least one sensor.
    """
    import pandas as pd

    available_sensors = [s for s in sensor_names if s in influence_table.columns]
    if not available_sensors:
        logger.warning("No sensor names found in influence table columns; returning all candidates")
        return candidate_names

    sensor_cols = influence_table[available_sensors]
    reachable = sensor_cols.sum(axis=1) > 0
    filtered = [n for n in candidate_names if n in reachable.index and reachable[n]]

    n_dropped = len(candidate_names) - len(filtered)
    if n_dropped:
        logger.info("Influence pre-filter: dropped %d/%d candidates", n_dropped, len(candidate_names))

    return filtered
