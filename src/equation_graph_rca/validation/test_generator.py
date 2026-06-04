"""Benchmark test case generator — adapted from Sim2DBN/src/test_case_generator.py.

Generates stratified test cases for the RCA benchmark harness:
  - Fault counts: {1, 2, 5, 7} simultaneously
  - Per-fault-count case count: ceil(n_candidates / fault_count × n_cases_per_param)
  - Balanced per-parameter coverage
  - Configurable fraction of "outside candidates" perturbations
  - Two robustness tiers: fault size sweep + σ misspecification sweep
  - Fixed RNG seed for reproducibility (must differ from bootstrap seed)

Fault magnitudes are drawn uniformly from the fault_size_sweep_fracs list as
relative deviation: perturbed_value = nominal × (1 ± magnitude).
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from equation_graph_rca.config.settings import ValidationConfig, ModelConfig

logger = logging.getLogger(__name__)


@dataclass
class TestCase:
    """One benchmark test case."""

    test_id: str
    fault_params: list[str]          # true fault parameters
    fault_deltas: dict[str, float]   # true ΔP for each fault param (relative)
    start_values: dict[str, float]   # absolute parameter values to simulate
    n_faults: int
    fault_magnitude: float           # characteristic magnitude (max relative)
    sigma_factor: float = 1.0        # σ scaling factor for this case
    outside_candidates: bool = False  # True if fault not in candidate list
    identifiable: bool = True        # flagged during pre-screening


def generate_test_cases(
    candidate_params: list[str],
    nominal_values: dict[str, float],
    model_cfg: ModelConfig,
    val_cfg: ValidationConfig,
    equivalence_classes: list | None = None,
) -> list[TestCase]:
    """Generate stratified test cases for the benchmark harness.

    Args:
        candidate_params: Diagnosable candidate parameter names.
        nominal_values: Nominal parameter values.
        model_cfg: Model config (for outside-candidate params if any).
        val_cfg: Validation config.
        equivalence_classes: Pre-computed equivalence classes (for identifiability flag).

    Returns:
        List of TestCase objects covering all fault counts and robustness tiers.
    """
    rng = np.random.default_rng(val_cfg.rng_seed)
    cases: list[TestCase] = []
    non_identifiable_params: set[str] = set()
    if equivalence_classes:
        for cls in equivalence_classes:
            if len(cls.members) > 1:
                non_identifiable_params.update(cls.members)

    case_idx = 0

    for n_faults in val_cfg.fault_counts:
        n_params = len(candidate_params)
        if n_faults > n_params:
            logger.warning(
                "Fault count %d > n_candidates %d — skipping",
                n_faults, n_params,
            )
            continue

        n_cases = math.ceil(n_params / n_faults * val_cfg.n_cases_per_param)
        logger.info(
            "Generating %d test cases for n_faults=%d",
            n_cases, n_faults,
        )

        # Track per-parameter coverage
        param_counts: dict[str, int] = {p: 0 for p in candidate_params}

        for _ in range(n_cases):
            # Stratified parameter selection: prefer under-covered parameters
            weights = np.array([
                1.0 / (param_counts[p] + 1) for p in candidate_params
            ])
            weights /= weights.sum()

            chosen = rng.choice(
                candidate_params,
                size=n_faults,
                replace=False,
                p=weights,
            ).tolist()

            for p in chosen:
                param_counts[p] += 1

            # Draw fault magnitude from sweep fracs
            magnitude = float(rng.choice(val_cfg.fault_size_sweep_fracs))

            # Apply with random sign (where physically allowed)
            # Only pass faulted parameters as overrides — OMC uses model defaults for the rest.
            fault_deltas: dict[str, float] = {}
            start_values: dict[str, float] = {}

            for p in chosen:
                nom = nominal_values.get(p, 1.0)
                sign = float(rng.choice([-1.0, 1.0]))
                delta_rel = sign * magnitude
                fault_deltas[p] = delta_rel
                start_values[p] = nom * (1.0 + delta_rel)

            is_identifiable = not any(p in non_identifiable_params for p in chosen)

            cases.append(TestCase(
                test_id=f"tc_{case_idx:05d}_nf{n_faults}",
                fault_params=chosen,
                fault_deltas=fault_deltas,
                start_values=start_values,
                n_faults=n_faults,
                fault_magnitude=magnitude,
                sigma_factor=1.0,
                identifiable=is_identifiable,
            ))
            case_idx += 1

    # Add σ misspecification variants (clone cases with different sigma_factor)
    base_cases = list(cases)
    for sf in val_cfg.sigma_misspecification_factors:
        if abs(sf - 1.0) < 1e-6:
            continue   # skip nominal σ (already included)
        for tc in base_cases[:min(len(base_cases), 50)]:   # subset for efficiency
            new_tc = TestCase(
                test_id=f"{tc.test_id}_sigma{sf:.1f}",
                fault_params=tc.fault_params,
                fault_deltas=tc.fault_deltas,
                start_values=tc.start_values,
                n_faults=tc.n_faults,
                fault_magnitude=tc.fault_magnitude,
                sigma_factor=sf,
                identifiable=tc.identifiable,
            )
            cases.append(new_tc)

    logger.info("Test case generation complete: %d total cases", len(cases))
    return cases
