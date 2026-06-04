"""Automatic prior construction — Stage 3.

Derives per-parameter scale and sign constraints from:
  - Parameter class (geometry / degradation / operating) from Stage 1 classifier
  - Hard sign bounds for physically one-sided parameters

The prior scale feeds:
  - Ridge regulariser: λ_p = ridge_alpha / scale_p²
  - OMP column pre-weighting: S_tilde[:,p] = S[:,p] · scale_p  (ΔV from a
    one-prior-scale move in p — uniform sensor units for fair selection)
  - Bootstrap residual variance: ε ~ N(0, σ²) uses independently-estimated σ

Design rule: σ is NEVER derived from the perturbed data or the data generator.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from equation_graph_rca.config.settings import PriorConfig
from equation_graph_rca.structure.parameter_classifier import (
    ClassificationResult,
    SignConstraint,
)


@dataclass
class PriorSpec:
    """Prior specification for one parameter.

    scale
        Expected magnitude of ΔP (in parameter units).
        = nominal × class_factor.  Used as soft regularisation scale.
    sign
        '+': ΔP can only be positive (e.g. increasing roughness).
        '-': ΔP can only be negative (e.g. decreasing diameter via erosion).
        '±': unconstrained sign.
    lower_bound, upper_bound
        Hard bounds enforced during inversion.  None means unconstrained.
        Physical one-sided params (e.g. diameter > 0) get lower_bound = -nominal.
    """

    name: str
    scale: float
    sign: SignConstraint
    lower_bound: float | None
    upper_bound: float | None
    param_class: str
    nominal_value: float


def build_priors(
    classification: dict[str, ClassificationResult],
    prior_cfg: PriorConfig,
) -> dict[str, PriorSpec]:
    """Construct PriorSpec for each classified parameter.

    Args:
        classification: Output of classify_parameters().
        prior_cfg: Prior configuration (class factors, patterns).

    Returns:
        Dict mapping parameter name → PriorSpec.
    """
    priors: dict[str, PriorSpec] = {}

    for name, cls in classification.items():
        lower: float | None = None
        upper: float | None = None

        # Hard bounds: positive-only or negative-only parameters
        if cls.sign == "+":
            lower = 0.0   # cannot decrease
        elif cls.sign == "-":
            upper = 0.0   # cannot increase

        # Physical positivity bound: nominal > 0 → cannot go below -nominal
        # (prevents unphysical sign changes for e.g. diameters, areas)
        if cls.nominal_value > 0 and lower is None:
            lower = -cls.nominal_value   # soft lower bound in delta space

        priors[name] = PriorSpec(
            name=name,
            scale=cls.scale,
            sign=cls.sign,
            lower_bound=lower,
            upper_bound=upper,
            param_class=cls.param_class,
            nominal_value=cls.nominal_value,
        )

    return priors
