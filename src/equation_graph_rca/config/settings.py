"""Centralized, typed configuration for the equation-graph RCA pipeline.

All hyperparameters are documented with their physical rationale.
Load from YAML via :func:`load_config`; override fields programmatically.

Stage mapping
-------------
ModelConfig           → Stage 1 (structure), Stage 2 (simulation)
SensitivityConfig     → Stage 2 (S(t) finite differences)
PriorConfig           → Stage 3 (automatic priors)
PhaseConfig           → Stage 4 (phase segmentation)
DeviationConfig       → Stage 5 (noise σ, alignment)
InversionConfig       → Stage 6 (OMP + Ridge)
BootstrapConfig       → Stage 8 (uncertainty)
ValidationConfig      → Benchmark harness
RCAConfig             → umbrella loaded from YAML
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml

PROJECT_ROOT = Path(__file__).parent.parent.parent.parent  # repo root
MODELS_DIR = PROJECT_ROOT / "Simulation_Models"


# ---------------------------------------------------------------------------
# Model configuration
# ---------------------------------------------------------------------------

@dataclass
class ModelConfig:
    """Per-model settings — swap this to switch models without touching pipeline code.

    sensors
        Curated list of observable variable names used in RCA.
        Must be disjoint from candidates.
    candidates
        Curated list of candidate parameter names to diagnose.
        If empty, auto-discovered from the transitive influence table.
    """

    name: str
    model_name: str
    mo_file: Path
    sensors: list[str] = field(default_factory=list)
    candidates: list[str] = field(default_factory=list)
    sensor_noise: dict[str, float] = field(default_factory=dict)
    """Physical measurement precision per sensor (absolute σ, same units as sensor output).
    When provided, overrides the trajectory-based MAD estimator.
    For pseudo-real / synthetic data this must be set explicitly since the
    noiseless simulation produces near-zero MAD, which is not a valid noise estimate.
    Example:  tank levels ±5 mm  →  tank1.level: 0.005
              mass flow   ±10 g/s →  pipe1.port_a.m_flow: 0.01
    """
    sim_start_time: float = 0.0
    sim_stop_time: float = 200.0
    sim_step_size: float = 0.5
    sim_tolerance: float = 1e-5

    @property
    def output_dir(self) -> Path:
        return PROJECT_ROOT / "output" / self.name

    @property
    def n_intervals(self) -> int:
        return max(1, int((self.sim_stop_time - self.sim_start_time) / self.sim_step_size))


# ---------------------------------------------------------------------------
# Stage 2: Sensitivity computation
# ---------------------------------------------------------------------------

@dataclass
class SensitivityConfig:
    """Central-finite-difference sensitivity S(t) computation.

    perturbation_frac
        δ = perturbation_frac × p_nominal for each parameter p.
        1% is large enough to see mild nonlinearity while keeping the
        linearisation error well below sensor noise for wear-scale faults.
    n_timepoints
        Number of uniformly-spaced timepoints sampled from the trajectory.
        50 balances compute cost vs temporal coverage.
    normalize
        If True, compute relative signed sensitivities:
        S[t,p,s] = (∂V_s/∂p) × (p_nominal / V_s_nominal)
        (dimensionless, comparable across units/scales).
    parallel_workers
        ProcessPoolExecutor worker count for per-parameter simulations.
        Default 4; set to 1 to disable parallelism (easier debugging).
    screening_threshold
        Drop candidate parameters where max_t |S[t,p]| < threshold.
        Applied after computing S for all influence-table-passing candidates.
    """

    perturbation_frac: float = 0.01
    n_timepoints: int = 50
    normalize: bool = True
    parallel_workers: int = 4
    screening_threshold: float = 1e-4


# ---------------------------------------------------------------------------
# Stage 3: Automatic priors
# ---------------------------------------------------------------------------

@dataclass
class PriorConfig:
    """Sign and scale priors derived from SI type + regex classification.

    class_factors
        Scale factor per parameter class (geometry, degradation, operating).
        scale_i = nominal_i × class_factor.
        These feed the Ridge soft regulariser and the residual bootstrap.
    geometry_patterns
        Regex patterns (case-insensitive) identifying geometry/design constants.
        Example: pipe length, cross-sectional area, tank height.
    operating_patterns
        Regex patterns identifying operating/boundary conditions.
        Example: inlet pressure, setpoint, initial level.
    Unmatched parameters fall back to 'degradation' (widest scale, conservative).
    """

    class_factors: dict[str, float] = field(default_factory=lambda: {
        "geometry": 0.05,       # ±5 % — geometry shouldn't drift much
        "degradation": 0.30,    # ±30 % — moderate wear
        "operating": 0.20,      # ±20 % — moderate operating variation
    })
    geometry_patterns: list[str] = field(default_factory=lambda: [
        r"\.length$", r"\.height", r"\.crossArea", r"\.diameter",
        r"\.area$", r"_area$", r"\.volume$",
    ])
    operating_patterns: list[str] = field(default_factory=lambda: [
        r"_start$", r"\.level_start", r"p_ambient", r"\.p0", r"T_ambient",
        r"\.setpoint", r"nominal\.", r"\.n_nominal",
    ])
    # Non-wear physical constants / structural design constants that must NEVER be
    # treated as diagnosable wear faults (the project targets wear faults only).
    # Matching parameters are dropped from the candidate set before inversion,
    # identifiability, bootstrap, and benchmark test-case generation.
    #   system.g        — gravitational constant (universal physical constant)
    #   nParallel       — integer count of parallel pipes (discrete design constant)
    #   *_nominal       — flow-model reference constants (rho_nominal, dp_nominal, …)
    exclude_patterns: list[str] = field(default_factory=lambda: [
        r"\bsystem\.g\b", r"\.g_n\b", r"nParallel", r"_nominal$",
    ])
    # SI type keywords → sign constraint ("+": can only increase, "-": decrease)
    positive_sign_keywords: list[str] = field(default_factory=lambda: [
        "roughness", "resistance", "friction", "loss", "drag",
    ])
    negative_sign_keywords: list[str] = field(default_factory=lambda: [
        "diameter", "area", "crosssection", "permeability",
    ])


# ---------------------------------------------------------------------------
# Stage 4: Phase segmentation
# ---------------------------------------------------------------------------

@dataclass
class PhaseConfig:
    """Event-based phase detection + PELT refinement.

    min_phase_duration_s
        Merge detected events within this window to avoid micro-phases.
    pelt_penalty
        PELT change-point penalty (ruptures default = 1.0).
        Increase to get fewer change points; decrease for finer segmentation.
    transient_threshold_dx
        Information-content weighting: w(t) = 1 / (1 + |dx/dt| / threshold).
        Timesteps where |dx/dt| >> threshold get near-zero weight.
    control_signal_step_threshold
        Minimum step size (normalised) to detect a switching event.
    """

    min_phase_duration_s: float = 5.0
    pelt_penalty: float = 1.0
    transient_threshold_dx: float = 0.1
    control_signal_step_threshold: float = 0.05


# ---------------------------------------------------------------------------
# Stage 5: Deviation + noise + alignment
# ---------------------------------------------------------------------------

@dataclass
class DeviationConfig:
    """Noise σ estimation and trajectory alignment.

    quiet_dx_percentile
        Select the quietest (lowest |dx/dt|) fraction of timesteps for
        σ estimation.  0.5 = bottom half of timesteps by derivative magnitude.
    use_dtw
        Whether to apply within-phase dynamic time warping after event-anchored
        alignment.  Default off — use only if phase durations diverge strongly.
    """

    quiet_dx_percentile: float = 0.5
    use_dtw: bool = False
    min_quiet_points: int = 10     # minimum points needed to estimate σ reliably


# ---------------------------------------------------------------------------
# Stage 6: Inversion / attribution
# ---------------------------------------------------------------------------

@dataclass
class InversionConfig:
    """OMP and Ridge solver settings.

    explained_share_target
        OMP stops when cumulative explained share ≥ this value.
        0.95 means "stop when 95 % of ΔV variance is explained".
    marginal_gain_threshold
        Also stop if the next OMP step adds < this fraction of explained share.
        Prevents adding low-value parameters near the target.
    omp_max_iter
        Hard cap on OMP iterations (safety valve).
    ridge_alpha
        Tikhonov regularisation strength (scale-weighted, so units-invariant).
    """

    explained_share_target: float = 0.95
    marginal_gain_threshold: float = 0.01
    omp_max_iter: int = 10
    ridge_alpha: float = 0.1
    # Iterative re-linearization (quasi-Gauss-Newton) to counter the first-order
    # superposition error for multi-fault / large-fault cases.  0 disables it
    # (default — keeps the baseline fast and behaviour unchanged).  Each iteration
    # costs one extra forward simulation per case.
    refine_iterations: int = 0
    # If True, also recompute the active sensitivity columns at the refined point
    # each iteration (full Gauss-Newton, more simulations).  If False (default),
    # reuse the nominal Jacobian (fixed-Jacobian iteration — only forward sims).
    refine_relinearize: bool = False


# ---------------------------------------------------------------------------
# Stage 7: Identifiability
# ---------------------------------------------------------------------------

@dataclass
class IdentifiabilityConfig:
    """Equivalence class detection.

    collinearity_threshold
        Normalised column inner product |<S_i, S_j>| / (||S_i|| ||S_j||)
        above which two parameters are considered indistinguishable.
    """

    collinearity_threshold: float = 0.99


# ---------------------------------------------------------------------------
# Stage 8: Uncertainty quantification
# ---------------------------------------------------------------------------

@dataclass
class BootstrapConfig:
    """Residual bootstrap for selection probability and explained-share distributions.

    n_bootstrap
        Number of bootstrap replicates B.  200–1000 recommended.
        Each replicate runs the full OMP pipeline on ΔV^(b) = S·ΔP̂ + ε^(b).
    seed
        RNG seed for reproducible bootstrap draws.
    confidence_stable_threshold
        Minimum selection frequency for the top-1 parameter to call STABLE.
    confidence_explained_threshold
        Minimum explained share to avoid the UNEXPLAINED flag.
    run_perturbation_bootstrap
        If True, also perturb S (re-linearise at shifted trajectory points)
        to test model-stability as well as noise-stability.
    """

    n_bootstrap: int = 200
    seed: int = 42
    confidence_stable_threshold: float = 0.7
    confidence_explained_threshold: float = 0.5
    run_perturbation_bootstrap: bool = False


# ---------------------------------------------------------------------------
# Benchmark / validation harness
# ---------------------------------------------------------------------------

@dataclass
class ValidationConfig:
    """Settings for the benchmark harness.

    fault_counts
        Simultaneous fault counts to benchmark (drives test case count).
    n_cases_per_param
        Coverage factor: each parameter appears in ≥ n_cases_per_param test cases.
    outside_candidate_fraction
        Fraction of test cases that perturb a parameter NOT in the candidate set.
        Verifies "cause not in candidates" detection via unexplained residual.
    sigma_misspecification_factors
        σ scaling factors for the robustness sweep (×0.5, ×1, ×2 etc.).
    fault_size_sweep_fracs
        Relative fault magnitudes for the fault-size robustness sweep.
    rng_seed
        Master RNG seed — must differ from BootstrapConfig.seed (42).
    """

    fault_counts: list[int] = field(default_factory=lambda: [1, 2, 5, 7])
    n_cases_per_param: int = 5
    outside_candidate_fraction: float = 0.10
    sigma_misspecification_factors: list[float] = field(default_factory=lambda: [0.5, 1.0, 2.0])
    fault_size_sweep_fracs: list[float] = field(default_factory=lambda: [
        0.05, 0.10, 0.15, 0.25, 0.35, 0.50,
    ])
    rng_seed: int = 137
    # Add synthetic measurement noise to the pseudo-real benchmark trajectories so
    # the evaluation is not noise-free.  σ per sensor comes from ModelConfig.sensor_noise
    # (the same σ the method assumes in weighting/bootstrap → self-consistent).
    inject_measurement_noise: bool = True
    # Seed for the per-case noise draw; offset by case index so cases are independent.
    # MUST differ from BootstrapConfig.seed (42) and ValidationConfig.rng_seed (137).
    noise_seed: int = 251


# ---------------------------------------------------------------------------
# Umbrella config
# ---------------------------------------------------------------------------

@dataclass
class RCAConfig:
    """Top-level configuration, loaded from YAML."""

    model: ModelConfig
    sensitivity: SensitivityConfig = field(default_factory=SensitivityConfig)
    prior: PriorConfig = field(default_factory=PriorConfig)
    phase: PhaseConfig = field(default_factory=PhaseConfig)
    deviation: DeviationConfig = field(default_factory=DeviationConfig)
    inversion: InversionConfig = field(default_factory=InversionConfig)
    identifiability: IdentifiabilityConfig = field(default_factory=IdentifiabilityConfig)
    bootstrap: BootstrapConfig = field(default_factory=BootstrapConfig)
    validation: ValidationConfig = field(default_factory=ValidationConfig)
    results_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "results")


# ---------------------------------------------------------------------------
# YAML loader
# ---------------------------------------------------------------------------

def _coerce_path(value: object, base: Path = PROJECT_ROOT) -> Path:
    p = Path(str(value))
    if not p.is_absolute():
        p = base / p
    return p


def load_config(yaml_path: Path | str) -> RCAConfig:
    """Load a YAML config file and return a fully-populated RCAConfig.

    Unknown keys are silently ignored so future YAML extensions don't break
    older code.  Missing optional sections use dataclass defaults.

    Args:
        yaml_path: Path to the YAML config file.

    Returns:
        RCAConfig populated from the YAML, with project-root-relative paths
        resolved to absolute paths.
    """
    with open(yaml_path) as fh:
        raw: dict = yaml.safe_load(fh)

    m = raw.get("model", {})
    mo_file = _coerce_path(m.get("mo_file", ""), MODELS_DIR)
    model = ModelConfig(
        name=m.get("name", ""),
        model_name=m.get("model_name", ""),
        mo_file=mo_file,
        sensors=list(m.get("sensors", [])),
        candidates=list(m.get("candidates", [])),
        sensor_noise=dict(m.get("sensor_noise", {})),
        sim_start_time=float(m.get("sim_start_time", 0.0)),
        sim_stop_time=float(m.get("sim_stop_time", 200.0)),
        sim_step_size=float(m.get("sim_step_size", 0.5)),
        sim_tolerance=float(m.get("sim_tolerance", 1e-5)),
    )

    def _from_dict(cls, d: dict):
        """Populate a dataclass from a dict, ignoring extra keys."""
        fields = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in d.items() if k in fields})

    sens = _from_dict(SensitivityConfig, raw.get("sensitivity", {}))
    prior = _from_dict(PriorConfig, raw.get("prior", {}))
    phase = _from_dict(PhaseConfig, raw.get("phase", {}))
    dev = _from_dict(DeviationConfig, raw.get("deviation", {}))
    inv = _from_dict(InversionConfig, raw.get("inversion", {}))
    ident = _from_dict(IdentifiabilityConfig, raw.get("identifiability", {}))
    boot = _from_dict(BootstrapConfig, raw.get("bootstrap", {}))
    val = _from_dict(ValidationConfig, raw.get("validation", {}))

    results_dir = _coerce_path(raw.get("results_dir", "results"))

    return RCAConfig(
        model=model,
        sensitivity=sens,
        prior=prior,
        phase=phase,
        deviation=dev,
        inversion=inv,
        identifiability=ident,
        bootstrap=boot,
        validation=val,
        results_dir=results_dir,
    )
