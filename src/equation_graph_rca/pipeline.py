"""End-to-end RCA pipeline orchestrator and CLI.

Each subcommand corresponds to one pipeline stage and can be run independently.
Stages communicate via files in results/{run_id}/.

Usage:
  python -m equation_graph_rca run-all --config configs/three_tanks.yaml
  python -m equation_graph_rca nominal   --config configs/three_tanks.yaml
  python -m equation_graph_rca sensitivity --config configs/three_tanks.yaml
  ...
"""
from __future__ import annotations

import logging
import pickle
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

import click
import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("pipeline")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

@click.group()
def cli() -> None:
    """equation-graph-rca: Model-based RCA for wear faults in Modelica models."""
    pass


@cli.command()
@click.option("--config", "config_path", required=True, type=click.Path(exists=True),
              help="Path to YAML config file.")
@click.option("--run-id", default=None, help="Run identifier (auto-generated if omitted).")
@click.pass_context
def run_all(ctx: click.Context, config_path: str, run_id: Optional[str]) -> None:
    """Run the full pipeline end-to-end."""
    cfg = _load_cfg(config_path)
    rid = run_id or _make_run_id(cfg.model.name)
    out = _run_dir(cfg, rid)
    logger.info("=== run-all: run_id=%s output=%s ===", rid, out)

    ctx.invoke(nominal, config_path=config_path, run_id=rid)
    ctx.invoke(sensitivity, config_path=config_path, run_id=rid)
    ctx.invoke(rca, config_path=config_path, run_id=rid)
    ctx.invoke(benchmark, config_path=config_path, run_id=rid, max_cases=None)
    ctx.invoke(report, config_path=config_path, run_id=rid)
    logger.info("=== run-all complete ===")


@cli.command()
@click.option("--config", "config_path", required=True, type=click.Path(exists=True))
@click.option("--run-id", default=None)
def nominal(config_path: str, run_id: Optional[str]) -> None:
    """Stage 0: Run nominal simulation and save trajectory."""
    from equation_graph_rca.config.settings import load_config
    from equation_graph_rca.simulation.backends.omc_backend import OMCBackend

    cfg = load_config(config_path)
    rid = run_id or _make_run_id(cfg.model.name)
    out = _run_dir(cfg, rid) / "nominal"
    out.mkdir(parents=True, exist_ok=True)

    traj_path = out / "trajectory.parquet"
    struct_ready = (_run_dir(cfg, rid) / "structure" / "nominal_values.pkl").exists()

    if traj_path.exists() and struct_ready:
        logger.info("Nominal trajectory + structure cached — skipping")
        return

    if not traj_path.exists():
        logger.info("Running nominal simulation for %s ...", cfg.model.name)
        backend = OMCBackend()
        traj = backend.run(cfg.model, output_dir_override=str(out))
        traj.to_parquet(traj_path)
        logger.info("Trajectory saved: %s  (%d rows × %d cols)", traj_path, *traj.shape)

    # Run (or re-run) structure extraction
    _run_structure(cfg, rid)


@cli.command()
@click.option("--config", "config_path", required=True, type=click.Path(exists=True))
@click.option("--run-id", default=None)
@click.option("--workers", default=None, type=int, help="Override parallel workers.")
def sensitivity(config_path: str, run_id: Optional[str], workers: Optional[int]) -> None:
    """Stage 2: Compute sensitivity matrix S(t) by central finite differences."""
    from equation_graph_rca.config.settings import load_config
    from equation_graph_rca.sensitivity.finite_diff import compute_sensitivity_matrix
    from equation_graph_rca.sensitivity.screening import structural_screen, magnitude_screen

    cfg = load_config(config_path)
    rid = run_id or _make_run_id(cfg.model.name)
    sens_dir = _run_dir(cfg, rid) / "sensitivity"
    nom_dir = _run_dir(cfg, rid) / "nominal"

    traj_path = nom_dir / "trajectory.parquet"
    if not traj_path.exists():
        logger.error("Nominal trajectory not found at %s — run 'nominal' first", traj_path)
        sys.exit(1)

    traj = pd.read_parquet(traj_path)

    # Load candidate list + nominal values
    candidates, nominal_values = _load_candidates_and_nominals(cfg, rid)
    sensor_names = cfg.model.sensors or list(traj.columns)[:6]

    # Structural pre-screen
    influence_table = _load_influence_table(rid, cfg)
    if influence_table is not None:
        candidates = structural_screen(candidates, influence_table, sensor_names)

    sens_cfg = cfg.sensitivity
    if workers is not None:
        sens_cfg = type(sens_cfg)(**{**vars(sens_cfg), "parallel_workers": workers})

    S, timepoints, param_names, sensor_out = compute_sensitivity_matrix(
        nominal_traj=traj,
        candidate_params=candidates,
        nominal_values=nominal_values,
        model_cfg=cfg.model,
        sens_cfg=sens_cfg,
        sensor_names=sensor_names,
        output_dir=sens_dir,
        cache=True,
    )

    # Magnitude screen
    S_filtered, kept_names, _ = magnitude_screen(S, param_names, sens_cfg.screening_threshold)

    # Save metadata
    meta = {"param_names": kept_names, "sensor_names": sensor_out, "timepoints": timepoints.tolist()}
    _save_pkl(sens_dir / "sensitivity_meta.pkl", meta)
    logger.info(
        "Sensitivity done: S shape %s → after screening %s",
        S.shape, S_filtered.shape,
    )


@cli.command()
@click.option("--config", "config_path", required=True, type=click.Path(exists=True))
@click.option("--run-id", default=None)
@click.option("--fault-params", default=None, help="Comma-separated true fault parameters (for pseudo-real data).")
@click.option("--fault-magnitude", default=0.15, type=float, help="Relative fault magnitude.")
def rca(config_path: str, run_id: Optional[str], fault_params: Optional[str], fault_magnitude: float) -> None:
    """Stage 6: Run full RCA (OMP inversion + UQ + linearity guard)."""
    from equation_graph_rca.config.settings import load_config
    from equation_graph_rca.simulation.backends.omc_backend import OMCBackend
    from equation_graph_rca.phases.event_detection import detect_events, build_phase_segments
    from equation_graph_rca.phases.change_point import refine_segments_with_changepoints
    from equation_graph_rca.deviation.noise_estimator import estimate_noise_sigma
    from equation_graph_rca.deviation.alignment import align_and_compute_deviation, stack_phases
    from equation_graph_rca.inversion.omp_solver import solve_per_phase_and_fuse
    from equation_graph_rca.inversion.ridge_solver import ridge_solve
    from equation_graph_rca.identifiability.collinearity import detect_equivalence_classes
    from equation_graph_rca.uncertainty.bootstrap import residual_bootstrap
    from equation_graph_rca.uncertainty.confidence import compute_confidence
    from equation_graph_rca.validation.linearity_guard import linearity_guard_test
    from equation_graph_rca.priors.prior_builder import build_priors
    from equation_graph_rca.structure.parameter_classifier import classify_parameters

    cfg = load_config(config_path)
    rid = run_id or _make_run_id(cfg.model.name)
    rca_dir = _run_dir(cfg, rid) / "rca"
    rca_dir.mkdir(parents=True, exist_ok=True)

    nom_dir = _run_dir(cfg, rid) / "nominal"
    sens_dir = _run_dir(cfg, rid) / "sensitivity"

    # Load nominal trajectory
    traj_path = nom_dir / "trajectory.parquet"
    if not traj_path.exists():
        logger.error("Nominal trajectory not found — run 'nominal' first"); sys.exit(1)
    nominal_traj = pd.read_parquet(traj_path)

    # Load sensitivity
    S_cache = sens_dir / "S_matrix.pkl"
    meta_path = sens_dir / "sensitivity_meta.pkl"
    if not S_cache.exists():
        logger.error("S matrix not found — run 'sensitivity' first"); sys.exit(1)

    with open(S_cache, "rb") as fh:
        s_data = pickle.load(fh)
    S_tensor = s_data["S"]           # (T, P, Ns)
    timepoints = s_data["timepoints"]
    param_names = s_data["params"]
    sensor_names = s_data["sensors"]

    candidates, nominal_values = _load_candidates_and_nominals(cfg, rid)

    # Drop non-wear physical/design constants (gravity, parallel-pipe counts, …)
    # and undiagnosable zero-nominal params so they cannot be selected as causes.
    from equation_graph_rca.structure.parameter_classifier import select_wear_candidates
    keep_idx = select_wear_candidates(param_names, cfg.prior.exclude_patterns, nominal_values)
    if len(keep_idx) < len(param_names):
        S_tensor = S_tensor[:, keep_idx, :]
        param_names = [param_names[i] for i in keep_idx]

    # Build pseudo-real trajectory (inject fault)
    # Only pass the faulted parameters as overrides — OMC uses model defaults for the rest.
    start_values: dict[str, float] = {}
    true_fault_params = []
    if fault_params:
        true_fault_params = [p.strip() for p in fault_params.split(",")]
        for fp in true_fault_params:
            nom = nominal_values.get(fp, 1.0)
            faulted = nom * (1.0 + fault_magnitude)
            start_values[fp] = faulted
            logger.info("Injecting fault: %s  nominal=%.4g → faulted=%.4g (×%.3f)", fp, nom, faulted, 1.0 + fault_magnitude)

    backend = OMCBackend()
    real_dir = rca_dir / "real_sim"
    real_dir.mkdir(exist_ok=True)
    try:
        real_traj = backend.run(cfg.model, start_values=start_values, output_dir_override=str(real_dir))
    except RuntimeError as e:
        logger.error("Real simulation failed: %s", e); sys.exit(1)

    # Add synthetic measurement noise so the pseudo-real trajectory is not noise-free.
    if cfg.validation.inject_measurement_noise and cfg.model.sensor_noise:
        from equation_graph_rca.simulation.noise_injection import inject_absolute_noise
        real_traj = inject_absolute_noise(real_traj, cfg.model.sensor_noise,
                                          seed=cfg.validation.noise_seed)

    # Phase segmentation
    events = detect_events(nominal_traj, cfg.phase)
    segments = build_phase_segments(nominal_traj, events, cfg.phase)
    segments = refine_segments_with_changepoints(segments, S_tensor, timepoints, cfg.phase)

    # Noise σ estimation
    sigma = estimate_noise_sigma(nominal_traj, sensor_names, cfg.deviation, configured_noise=cfg.model.sensor_noise or None)

    # Deviation computation (at full trajectory resolution)
    dev_full = align_and_compute_deviation(real_traj, nominal_traj, sigma, sensor_names, segments, cfg.deviation)

    # Subsample delta_V to the sensitivity timepoints so shapes match S_tensor
    nom_times_full = nominal_traj.index.to_numpy(dtype=float)
    dV_at_tp = np.zeros((len(timepoints), len(sensor_names)), dtype=np.float32)
    for j, s in enumerate(sensor_names):
        if j < dev_full.delta_V.shape[1]:
            dV_at_tp[:, j] = np.interp(timepoints, nom_times_full, dev_full.delta_V[:, j])

    # Build a DeviationResult at the sensitivity timepoints for the inversion
    from equation_graph_rca.deviation.alignment import DeviationResult as _DR
    sigma_vec_sub = np.array([sigma.get(s, 1.0) for s in sensor_names], dtype=np.float32)
    sigma_vec_sub = np.where(sigma_vec_sub > 1e-12, sigma_vec_sub, 1.0)
    dev = _DR(
        delta_V=dV_at_tp,
        mahalanobis_scaled=dV_at_tp / sigma_vec_sub[np.newaxis, :],
        sigma=sigma,
        timepoints=timepoints,
        sensor_names=sensor_names,
    )

    # Stack with phase weights
    S_perm = np.transpose(S_tensor, (0, 2, 1))  # (T, Ns, P)
    dV_stacked, w_vec = stack_phases(dev.delta_V, timepoints, segments)

    # Priors
    omc_data = _load_omc_data(rid, cfg)
    if omc_data is not None:
        classification = classify_parameters(param_names, omc_data, cfg.prior, nominal_values)
    else:
        from equation_graph_rca.structure.parameter_classifier import ClassificationResult
        classification = {p: ClassificationResult(p, "degradation", "±", nominal_values.get(p, 1.0),
                                                   nominal_values.get(p, 1.0) * cfg.prior.class_factors["degradation"])
                          for p in param_names}
    priors = build_priors(classification, cfg.prior)

    # OMP inversion
    omp_result, per_phase = solve_per_phase_and_fuse(
        S_tensor, dev.delta_V, timepoints, param_names, priors, segments, cfg.inversion
    )

    # Ridge baseline
    S_flat = S_perm.reshape(len(timepoints) * len(sensor_names), len(param_names))
    dV_flat = dev.delta_V.reshape(-1)
    ridge_result = ridge_solve(S_flat, dV_flat, param_names, priors, cfg.inversion)

    # Diagnostic rankings over ALL candidates (decoupled from OMP stopping)
    from equation_graph_rca.inversion.ranking import rank_all_candidates
    ranking_cosine = rank_all_candidates(S_flat, dV_flat, param_names, priors, "cosine")
    ranking_prior = rank_all_candidates(S_flat, dV_flat, param_names, priors, "prior_scaled")

    # Optional iterative re-linearization of the ΔP estimate (counters superposition)
    refined_delta_P: dict[str, float] = {}
    if cfg.inversion.refine_iterations > 0 and omp_result.active_params:
        from equation_graph_rca.inversion.refine import iterative_refine
        nom_at_tp = np.zeros((len(timepoints), len(sensor_names)), dtype=float)
        for j, s in enumerate(sensor_names):
            if s in nominal_traj.columns:
                nom_at_tp[:, j] = np.interp(timepoints, nom_times_full,
                                            nominal_traj[s].to_numpy(dtype=float))
        active_idx = [param_names.index(p) for p in omp_result.active_params]
        refine_dir = real_dir / "refine"; refine_dir.mkdir(parents=True, exist_ok=True)

        def _forward_delta(pv, _rd=refine_dir):
            df = backend.run(cfg.model, start_values=pv, output_dir_override=str(_rd))
            t_sim = df.index.to_numpy(dtype=float)
            pred = np.zeros((len(timepoints), len(sensor_names)), dtype=float)
            for j, s in enumerate(sensor_names):
                if s in df.columns:
                    pred[:, j] = np.interp(timepoints, t_sim, df[s].to_numpy(dtype=float))
            return (pred - nom_at_tp).reshape(-1)

        ref = iterative_refine(dV_flat, S_flat[:, active_idx], list(omp_result.active_params),
                               omp_result.delta_P, nominal_values, _forward_delta,
                               cfg.inversion.refine_iterations)
        refined_delta_P = ref.delta_P
        logger.info("Re-linearization: residual %.4g → %.4g over %d iter(s)",
                    ref.initial_residual_norm, ref.residual_norm, ref.n_iterations)

    # Identifiability
    classes, C_matrix = detect_equivalence_classes(S_flat, param_names, cfg.identifiability)

    # Bootstrap UQ
    sigma_vec = np.array([sigma.get(s, 1.0) for s in sensor_names], dtype=np.float32)
    bootstrap = residual_bootstrap(
        S_flat, dV_flat, sigma_vec, omp_result, param_names, priors,
        cfg.inversion, cfg.bootstrap,
    )

    # Linearity guard
    sigma_row = np.tile(sigma_vec, len(timepoints))[:len(dV_flat)]
    linearity = linearity_guard_test(omp_result.residual, sigma_row, len(omp_result.active_params))

    # Confidence
    confidence = compute_confidence(omp_result, bootstrap, linearity.passed, cfg.bootstrap)

    # Save all results
    results = {
        "omp": omp_result,
        "ridge": ridge_result,
        "bootstrap": bootstrap,
        "linearity": linearity,
        "confidence": confidence,
        "equivalence_classes": classes,
        "C_matrix": C_matrix,
        "deviation": dev,             # subsampled to sensitivity timepoints (for OMP)
        "deviation_full": dev_full,   # full trajectory resolution (for visualization)
        "segments": segments,
        "param_names": param_names,
        "sensor_names": sensor_names,
        "true_fault_params": true_fault_params,
        "nominal_values": nominal_values,
        "ranking_cosine": ranking_cosine,
        "ranking_prior": ranking_prior,
        "refined_delta_P": refined_delta_P,
    }
    _save_pkl(rca_dir / "rca_results.pkl", results)

    # Print summary
    logger.info("=== RCA RESULT ===")
    logger.info("Confidence: %s", confidence.level)
    logger.info("OMP active set: %s", omp_result.active_params[:5])
    logger.info("Cosine ranking (scale-free, top 5): %s", ranking_cosine[:5])
    logger.info("Prior-weighted ranking (top 5): %s", ranking_prior[:5])
    logger.info("Explained share: %.3f", omp_result.es.total_es)
    if true_fault_params:
        for fp in true_fault_params:
            freq = bootstrap.selection_frequency.get(fp, 0.0)
            rank = next((i+1 for i, p in enumerate(omp_result.active_params) if p == fp), None)
            logger.info("  True fault '%s': rank=%s, sel_freq=%.2f", fp, rank, freq)


@cli.command()
@click.option("--config", "config_path", required=True, type=click.Path(exists=True))
@click.option("--run-id", default=None)
def report(config_path: str, run_id: Optional[str]) -> None:
    """Generate the HTML report for a completed RCA run."""
    from equation_graph_rca.config.settings import load_config
    from equation_graph_rca.visualization.report import build_report
    from equation_graph_rca.visualization.graph_viz import plot_graph_interactive, plot_influence_heatmap
    from equation_graph_rca.visualization.trajectory_viz import plot_trajectory_with_phases
    from equation_graph_rca.visualization.sensitivity_viz import plot_sensitivity_heatmap, plot_column_fingerprints
    from equation_graph_rca.visualization.deviation_viz import plot_deviation
    from equation_graph_rca.visualization.omp_viz import plot_omp_iterations
    from equation_graph_rca.visualization.bootstrap_viz import (
        plot_selection_frequencies, plot_explained_share_boxplots,
        plot_co_selection_matrix, plot_collinearity_heatmap,
    )

    cfg = load_config(config_path)
    rid = run_id or _make_run_id(cfg.model.name)
    rca_dir = _run_dir(cfg, rid) / "rca"
    out = _run_dir(cfg, rid)

    rca_path = rca_dir / "rca_results.pkl"
    if not rca_path.exists():
        logger.error("RCA results not found at %s — run 'rca' first", rca_path); sys.exit(1)

    with open(rca_path, "rb") as fh:
        res = pickle.load(fh)

    omp = res["omp"]
    boot = res["bootstrap"]
    dev = res.get("deviation_full", res["deviation"])   # prefer full-resolution for viz
    segments = res["segments"]
    classes = res["equivalence_classes"]
    C_mat = res["C_matrix"]
    linearity = res["linearity"]
    confidence = res["confidence"]

    figs = _run_dir(cfg, rid) / "figures"
    figs.mkdir(exist_ok=True)

    ctx: dict = {
        "total_es": omp.es.total_es,
        "top1_freq": boot.top1_selection_freq,
        "n_selected": len(omp.active_params),
        "confidence_level": confidence.level,
        "linearity_passed": linearity.passed,
        "linearity_pval": linearity.p_value,
        "linearity_message": linearity.flag_message,
        "validation_section": False,
        "equivalence_classes": [c for c in classes if len(c.members) > 1],
        "per_phase_summary": omp.per_phase,
    }

    # Ranked params table
    param_names = res["param_names"]
    ctx["ranked_params"] = [
        {
            "rank": i + 1,
            "name": p,
            "delta_P": omp.delta_P.get(p, 0.0),
            "inc_es": omp.es.incremental_es[i] if i < len(omp.es.incremental_es) else 0.0,
            "sel_freq": boot.selection_frequency.get(p, 0.0),
            "param_class": res.get("classification", {}).get(p, {}).get("param_class", "?"),
        }
        for i, p in enumerate(omp.active_params)
    ]

    # Generate figures
    nom_traj_path = _run_dir(cfg, rid) / "nominal" / "trajectory.parquet"
    if nom_traj_path.exists():
        nom_traj = pd.read_parquet(nom_traj_path)
        ctx["trajectory_png"] = plot_trajectory_with_phases(
            nom_traj, segments, dev.sensor_names, figs / "trajectory.png"
        )
        ctx["deviation_png"] = plot_deviation(
            dev.delta_V, dev.timepoints, dev.sensor_names, dev.sigma, segments,
            figs / "deviation.png"
        )

    sens_path = _run_dir(cfg, rid) / "sensitivity" / "S_matrix.pkl"
    if sens_path.exists():
        with open(sens_path, "rb") as fh:
            s_data = pickle.load(fh)
        S = s_data["S"]
        tp = s_data["timepoints"]
        pn = s_data["params"]
        sn = s_data["sensors"]
        ctx["s_heatmap_png"] = plot_sensitivity_heatmap(S, tp, pn, sn, figs / "S_heatmap.png")
        ctx["fingerprints_png"] = plot_column_fingerprints(S, tp, pn, sn, figs / "fingerprints.png")

    ctx["omp_png"] = plot_omp_iterations(omp, figs / "omp_iterations.png", cfg.inversion.explained_share_target)
    ctx["sel_freq_png"] = plot_selection_frequencies(boot, figs / "sel_freq.png")
    ctx["es_box_png"] = plot_explained_share_boxplots(boot, figs / "es_boxplots.png")
    ctx["cosel_png"] = plot_co_selection_matrix(boot, figs / "co_selection.png")
    ctx["collinearity_png"] = plot_collinearity_heatmap(C_mat, param_names, figs / "collinearity.png",
                                                         cfg.identifiability.collinearity_threshold)

    # Graph
    struct_dir = _run_dir(cfg, rid) / "structure"
    g_path = struct_dir / "graph.html"
    if g_path.exists():
        ctx["graph_html"] = g_path
    inf_path = struct_dir / "influence_heatmap.png"
    if inf_path.exists():
        ctx["influence_heatmap"] = inf_path

    # Validation figures (present only if benchmark was run)
    bm_figs = _run_dir(cfg, rid) / "benchmark" / "figures"
    deg_fig = bm_figs / "degradation_curve.png"
    rob_fig = bm_figs / "sigma_robustness.png"
    met_fig = bm_figs / "metrics_table.png"
    hitk_fig = bm_figs / "hit_at_k_summary.png"
    method_fig = bm_figs / "method_comparison.png"
    map_fig = bm_figs / "map_degradation.png"
    if method_fig.exists() or deg_fig.exists() or hitk_fig.exists():
        ctx["degradation_png"] = deg_fig if deg_fig.exists() else None
        ctx["sigma_robust_png"] = rob_fig if rob_fig.exists() else None
        ctx["metrics_table_png"] = met_fig if met_fig.exists() else None
        ctx["hit_at_k_summary_png"] = hitk_fig if hitk_fig.exists() else None
        ctx["method_comparison_png"] = method_fig if method_fig.exists() else None
        ctx["map_degradation_png"] = map_fig if map_fig.exists() else None
        ctx["noisy"] = cfg.validation.inject_measurement_noise
        # Total benchmark case count + candidate-set size for the overview caption
        cr_path = _run_dir(cfg, rid) / "benchmark" / "case_results.pkl"
        if cr_path.exists():
            with open(cr_path, "rb") as fh:
                _cases = pickle.load(fh)
            ctx["n_test_cases"] = len(_cases)
            ctx["n_candidates"] = _cases[0].n_candidates if _cases else 0
        ctx["validation_section"] = True

    report_path = build_report(rid, cfg.model.name, out, ctx)
    logger.info("Report: %s", report_path)


@cli.command()
@click.option("--config", "config_path", required=True, type=click.Path(exists=True))
@click.option("--run-id", default=None)
@click.option("--max-cases", default=None, type=int, help="Limit total test cases (for quick runs).")
def benchmark(config_path: str, run_id: Optional[str], max_cases: Optional[int]) -> None:
    """Generate stratified test cases and run the full validation harness.

    Produces Hit@k / MRR tables, degradation curve, and σ-robustness sweep.
    Requires 'nominal' and 'sensitivity' to have been run first.
    """
    from equation_graph_rca.config.settings import load_config
    from equation_graph_rca.simulation.backends.omc_backend import OMCBackend
    from equation_graph_rca.phases.event_detection import detect_events, build_phase_segments
    from equation_graph_rca.phases.change_point import refine_segments_with_changepoints
    from equation_graph_rca.deviation.noise_estimator import estimate_noise_sigma
    from equation_graph_rca.deviation.alignment import align_and_compute_deviation, stack_phases
    from equation_graph_rca.inversion.omp_solver import greedy_omp
    from equation_graph_rca.inversion.ridge_solver import ridge_solve
    from equation_graph_rca.inversion.ranking import rank_all_candidates, ridge_ranking
    from equation_graph_rca.inversion.refine import iterative_refine
    from equation_graph_rca.inversion.explained_share import compute_explained_share
    from equation_graph_rca.priors.prior_builder import build_priors
    from equation_graph_rca.structure.parameter_classifier import classify_parameters
    from equation_graph_rca.simulation.noise_injection import inject_absolute_noise
    from equation_graph_rca.validation.test_generator import generate_test_cases
    from equation_graph_rca.validation.metrics import (
        CaseResult, compute_aggregate_metrics, degradation_curve, sigma_robustness_sweep,
        hit_at_k_curve, map_degradation_curve,
    )
    from equation_graph_rca.validation.linearity_guard import linearity_guard_test
    from equation_graph_rca.identifiability.collinearity import detect_equivalence_classes
    from equation_graph_rca.visualization.validation_viz import (
        plot_degradation_curve, plot_sigma_robustness, plot_metrics_table,
        plot_hit_at_k_summary, plot_method_comparison, plot_map_degradation,
    )

    cfg = load_config(config_path)
    rid = run_id or _make_run_id(cfg.model.name)
    bm_dir = _run_dir(cfg, rid) / "benchmark"
    bm_dir.mkdir(parents=True, exist_ok=True)
    figs_dir = bm_dir / "figures"
    figs_dir.mkdir(exist_ok=True)

    # Load prerequisites
    nom_dir = _run_dir(cfg, rid) / "nominal"
    sens_dir = _run_dir(cfg, rid) / "sensitivity"
    s_cache = sens_dir / "S_matrix.pkl"
    traj_path = nom_dir / "trajectory.parquet"

    if not traj_path.exists():
        logger.error("Nominal trajectory not found — run 'nominal' first"); sys.exit(1)
    if not s_cache.exists():
        logger.error("S matrix not found — run 'sensitivity' first"); sys.exit(1)

    nominal_traj = pd.read_parquet(traj_path)
    with open(s_cache, "rb") as fh:
        s_data = pickle.load(fh)
    sensor_names = s_data["sensors"]
    nom_times_full = nominal_traj.index.to_numpy(dtype=float)

    # Use magnitude-screened params from sensitivity_meta (not the full pre-screen list)
    meta_path = sens_dir / "sensitivity_meta.pkl"
    if meta_path.exists():
        with open(meta_path, "rb") as fh:
            meta = pickle.load(fh)
        screened_params = meta["param_names"]
        timepoints = np.array(meta["timepoints"])
        # Extract screened columns from full S tensor
        full_params = s_data["params"]
        screened_indices = [full_params.index(p) for p in screened_params if p in full_params]
        S_tensor = s_data["S"][:, screened_indices, :]   # (T, P_screened, Ns)
        param_names = screened_params
    else:
        S_tensor = s_data["S"]
        timepoints = s_data["timepoints"]
        param_names = s_data["params"]

    candidates, nominal_values = _load_candidates_and_nominals(cfg, rid)

    # Drop non-wear physical/design constants and undiagnosable zero-nominal
    # params so they are neither injected as synthetic faults nor selectable.
    from equation_graph_rca.structure.parameter_classifier import select_wear_candidates
    keep_idx = select_wear_candidates(param_names, cfg.prior.exclude_patterns, nominal_values)
    if len(keep_idx) < len(param_names):
        S_tensor = S_tensor[:, keep_idx, :]
        param_names = [param_names[i] for i in keep_idx]
    omc_data = _load_omc_data(rid, cfg)

    # Build priors
    if omc_data is not None:
        classification = classify_parameters(param_names, omc_data, cfg.prior, nominal_values)
    else:
        from equation_graph_rca.structure.parameter_classifier import ClassificationResult
        classification = {p: ClassificationResult(p, "degradation", "±", nominal_values.get(p, 1.0),
                                                   nominal_values.get(p, 1.0) * cfg.prior.class_factors["degradation"])
                          for p in param_names}
    priors = build_priors(classification, cfg.prior)

    # Compute equivalence classes for identifiability flag
    # S_tensor is (T, P, Ns) → transpose to (T, Ns, P) before flattening
    T_tp, P, Ns = S_tensor.shape
    S_flat = S_tensor.transpose(0, 2, 1).reshape(T_tp * Ns, P).astype(float)
    classes, _ = detect_equivalence_classes(S_flat, param_names, cfg.identifiability)

    # Map each parameter to all members of its equivalence class, so a case is
    # credited when the method ranks a structurally-indistinguishable sibling.
    equiv_map: dict[str, set[str]] = {}
    for cls in classes:
        for m in cls.members:
            equiv_map.setdefault(m, set()).update(cls.members)

    # Phase segmentation on nominal trajectory
    events = detect_events(nominal_traj, cfg.phase)
    segments = build_phase_segments(nominal_traj, events, cfg.phase)
    segments = refine_segments_with_changepoints(segments, S_tensor, timepoints, cfg.phase)

    # Noise σ estimation
    sigma = estimate_noise_sigma(nominal_traj, sensor_names, cfg.deviation, configured_noise=cfg.model.sensor_noise or None)
    sigma_vec = np.array([sigma.get(s, 1.0) for s in sensor_names], dtype=np.float32)

    # Generate test cases
    test_cases = generate_test_cases(
        candidate_params=param_names,
        nominal_values=nominal_values,
        model_cfg=cfg.model,
        val_cfg=cfg.validation,
        equivalence_classes=classes,
    )
    if max_cases:
        test_cases = test_cases[:max_cases]
    logger.info("Running benchmark with %d test cases ...", len(test_cases))

    # Nominal sensor values at the sensitivity timepoints (for refinement residuals)
    nom_at_tp = np.zeros((len(timepoints), len(sensor_names)), dtype=float)
    for j, s in enumerate(sensor_names):
        if s in nominal_traj.columns:
            nom_at_tp[:, j] = np.interp(timepoints, nom_times_full,
                                        nominal_traj[s].to_numpy(dtype=float))

    refine_iters = cfg.inversion.refine_iterations
    rand_rng = np.random.default_rng(cfg.validation.rng_seed + 9000)

    # Run each test case
    backend = OMCBackend()
    case_results: list[CaseResult] = []
    n_done = 0
    refine_ratios: list[float] = []

    for case_idx, tc in enumerate(test_cases):
        try:
            real_dir = bm_dir / "sims" / tc.test_id
            real_dir.mkdir(parents=True, exist_ok=True)

            # Simulate with fault
            real_traj = backend.run(cfg.model, start_values=tc.start_values,
                                    output_dir_override=str(real_dir))

            # Add synthetic measurement noise so the benchmark is not noise-free.
            if cfg.validation.inject_measurement_noise and cfg.model.sensor_noise:
                real_traj = inject_absolute_noise(
                    real_traj, cfg.model.sensor_noise,
                    seed=cfg.validation.noise_seed + case_idx,
                )

            # Scale σ by the test case's sigma_factor
            sigma_scaled = {k: v * tc.sigma_factor for k, v in sigma.items()}

            # Compute deviation at full trajectory resolution
            dev_full = align_and_compute_deviation(
                real_traj, nominal_traj, sigma_scaled, sensor_names, segments, cfg.deviation
            )

            # Subsample delta_V to sensitivity timepoints so shapes match S_tensor
            sigma_vec_tc = np.array([sigma_scaled.get(s, 1.0) for s in sensor_names], dtype=np.float32)
            sigma_vec_tc = np.where(sigma_vec_tc > 1e-12, sigma_vec_tc, 1.0)
            dV_at_tp = np.zeros((len(timepoints), len(sensor_names)), dtype=np.float32)
            for j, s in enumerate(sensor_names):
                if j < dev_full.delta_V.shape[1]:
                    dV_at_tp[:, j] = np.interp(timepoints, nom_times_full, dev_full.delta_V[:, j])

            # Stack with phase weights (timepoints-aligned)
            dV_stacked, w_vec = stack_phases(dV_at_tp, timepoints, segments)
            dV_flat = (dV_at_tp * w_vec[:, np.newaxis]).reshape(-1)
            # S_tensor is (T, P, Ns) → transpose to (T, Ns, P) before weighting + flattening
            S_w = (S_tensor.transpose(0, 2, 1) * w_vec[:, np.newaxis, np.newaxis]).reshape(T_tp * Ns, P)

            # OMP (explanation: sparse active set + ΔP)
            omp_r = greedy_omp(S_w, dV_flat, param_names, priors, cfg.inversion)

            # Diagnostic rankings over ALL candidates (decoupled from OMP stopping):
            #   cosine = scale-free correlation, prior = prior-weighted (OMP-style),
            #   ridge = Ridge baseline, random = chance baseline.
            rankings = {
                "cosine": rank_all_candidates(S_w, dV_flat, param_names, priors, "cosine"),
                "prior": rank_all_candidates(S_w, dV_flat, param_names, priors, "prior_scaled"),
                "ridge": ridge_ranking(ridge_solve(S_w, dV_flat, param_names, priors, cfg.inversion), priors),
                "random": list(rand_rng.permutation(param_names)),
                "omp": list(omp_r.active_params),
            }
            primary_ranking = rankings["cosine"]

            # Linearity guard (for multi-fault superposition stratification)
            sigma_row = np.resize(sigma_vec_tc, len(omp_r.residual))
            lin = linearity_guard_test(omp_r.residual, sigma_row, len(omp_r.active_params))

            # True-param ES (how much of ΔV the true params explain alone)
            # Only count true params that are in the screened candidate set
            true_indices = [i for i, p in enumerate(param_names) if p in tc.fault_params]
            if true_indices:
                S_true = S_flat[:, true_indices]
                true_dP_true, *_ = np.linalg.lstsq(S_true, dV_flat, rcond=None)
                true_es_r = compute_explained_share(dV_flat, S_true, true_dP_true,
                                                    [param_names[i] for i in true_indices])
                true_param_es = true_es_r.total_es
            else:
                true_param_es = 0.0

            # Optional iterative re-linearization (quasi-Gauss-Newton) — corrects the
            # ΔP estimate against the true nonlinear forward model (counters B6).
            delta_P_est = omp_r.delta_P
            total_es = omp_r.es.total_es
            if refine_iters > 0 and omp_r.active_params:
                active_idx = [param_names.index(p) for p in omp_r.active_params]
                refine_dir = real_dir / "refine"
                refine_dir.mkdir(parents=True, exist_ok=True)

                def _forward_delta(pv, _rd=refine_dir, _w=w_vec):
                    df = backend.run(cfg.model, start_values=pv, output_dir_override=str(_rd))
                    t_sim = df.index.to_numpy(dtype=float)
                    pred = np.zeros((len(timepoints), len(sensor_names)), dtype=float)
                    for j, s in enumerate(sensor_names):
                        if s in df.columns:
                            pred[:, j] = np.interp(timepoints, t_sim, df[s].to_numpy(dtype=float))
                    return ((pred - nom_at_tp) * _w[:, np.newaxis]).reshape(-1)

                ref = iterative_refine(dV_flat, S_w[:, active_idx], list(omp_r.active_params),
                                       omp_r.delta_P, nominal_values, _forward_delta, refine_iters)
                delta_P_est = ref.delta_P
                dV_norm = float(np.linalg.norm(dV_flat))
                if dV_norm > 1e-12:
                    total_es = max(total_es, 1.0 - (ref.residual_norm / dV_norm) ** 2)
                if ref.initial_residual_norm > 1e-12:
                    refine_ratios.append(ref.residual_norm / ref.initial_residual_norm)

            accept = set(tc.fault_params)
            for p in tc.fault_params:
                accept |= equiv_map.get(p, set())

            case_results.append(CaseResult(
                test_id=tc.test_id,
                true_params=tc.fault_params,
                ranked_params=primary_ranking,
                delta_P_true={p: tc.fault_deltas.get(p, 0.0) for p in tc.fault_params},
                delta_P_estimated=delta_P_est,
                total_es=total_es,
                true_param_es=true_param_es,
                n_faults=tc.n_faults,
                fault_magnitude=tc.fault_magnitude,
                sigma_factor=tc.sigma_factor,
                identifiable=tc.identifiable,
                accept_params=accept,
                rankings=rankings,
                n_candidates=len(param_names),
                linearity_passed=lin.passed,
            ))
            n_done += 1
            if n_done % max(1, len(test_cases) // 10) == 0:
                logger.info("Benchmark: %d/%d cases done", n_done, len(test_cases))

        except Exception as exc:
            logger.warning("Test case %s failed: %s", tc.test_id, exc)

    logger.info("Benchmark complete: %d/%d cases succeeded", len(case_results), len(test_cases))

    if not case_results:
        logger.error("No successful test cases — cannot compute metrics")
        return

    # The primary diagnostic ranking is the scale-free cosine ranking (ranked_params).
    metrics_df = compute_aggregate_metrics(case_results)
    deg_df = degradation_curve(case_results)
    rob_df = sigma_robustness_sweep(case_results)
    map_df = map_degradation_curve(case_results, ranking_key="cosine")

    # Per-rank CMC curves (with Wilson CIs) for the primary ranking + per-method comparison
    k_max = max(5, min(10, len(param_names)))
    cmc_equiv = hit_at_k_curve(case_results, k_max=k_max, exact=False)
    cmc_exact = hit_at_k_curve(case_results, k_max=k_max, exact=True)
    method_curves = {
        m: hit_at_k_curve(case_results, k_max=k_max, exact=False, ranking_key=m)
        for m in ("cosine", "prior", "ridge")
    }
    random_curve = hit_at_k_curve(case_results, k_max=k_max, exact=False, ranking_key="random")

    # Per-method headline table (Hit@1/3/5, MRR, MAP) including the chance baseline
    method_rows = []
    for m in ("cosine", "prior", "ridge", "random"):
        am = compute_aggregate_metrics(case_results, ranking_key=m)
        allrow = am[am["subset"] == "all"].iloc[0]
        method_rows.append({
            "method": m, "hit_at_1": allrow["hit_at_1"], "hit_at_3": allrow["hit_at_3"],
            "hit_at_5": allrow["hit_at_5"], "mrr": allrow["mrr"], "map": allrow["map"],
        })
    method_df = pd.DataFrame(method_rows)

    # Save results
    _save_pkl(bm_dir / "case_results.pkl", case_results)
    metrics_df.to_csv(bm_dir / "metrics.csv", index=False)
    method_df.to_csv(bm_dir / "method_comparison.csv", index=False)
    deg_df.to_csv(bm_dir / "degradation.csv", index=False)
    map_df.to_csv(bm_dir / "map_degradation.csv", index=False)
    rob_df.to_csv(bm_dir / "sigma_robustness.csv", index=False)
    cmc_equiv.to_csv(bm_dir / "hit_at_k_curve.csv", index=False)

    # Generate validation plots
    plot_method_comparison(method_curves, figs_dir / "method_comparison.png",
                           random_curve=random_curve,
                           title=f"RCA Ranking Performance — {cfg.model.name}",
                           n_candidates=len(param_names))
    plot_map_degradation(map_df, figs_dir / "map_degradation.png")
    plot_hit_at_k_summary(cmc_equiv, cmc_exact, figs_dir / "hit_at_k_summary.png",
                          title=f"Cosine ranking — exact vs identifiable-equivalent ({cfg.model.name})")
    plot_degradation_curve(deg_df, figs_dir / "degradation_curve.png")
    plot_sigma_robustness(rob_df, figs_dir / "sigma_robustness.png")
    plot_metrics_table(metrics_df, figs_dir / "metrics_table.png")

    # Headline summary — directly answers "of N cases, how many Top-1/3/5?"
    n_total = len(case_results)
    logger.info("=== BENCHMARK RESULTS (N=%d cases, %s) ===", n_total,
                "noisy" if cfg.validation.inject_measurement_noise else "noise-free")
    logger.info("Primary (cosine) ranking — true cause within Top-k (incl. identifiable equivalents):")
    for k in (1, 3, 5):
        row = cmc_equiv[cmc_equiv["k"] == k]
        ex = cmc_exact[cmc_exact["k"] == k]
        if len(row):
            logger.info("  Top-%d: %d/%d (%.1f%%, 95%% CI %.0f–%.0f%%)   [exact: %d/%d, %.1f%%]",
                        k, int(row["n_hits"].iloc[0]), n_total, 100 * row["hit_rate"].iloc[0],
                        100 * row["ci_lo"].iloc[0], 100 * row["ci_hi"].iloc[0],
                        int(ex["n_hits"].iloc[0]), n_total, 100 * ex["hit_rate"].iloc[0])
    logger.info("Ranking-method comparison (all cases):\n%s", method_df.round(3).to_string(index=False))
    lin_fail = sum(1 for r in case_results if not r.linearity_passed)
    logger.info("Linearity guard: %d/%d cases flagged non-linear (residual > noise)", lin_fail, n_total)
    if refine_ratios:
        logger.info("Re-linearization (%d iter): mean residual ratio %.3f over %d cases "
                    "(1.0=no change, <1=nonlinearity captured)",
                    refine_iters, float(np.mean(refine_ratios)), len(refine_ratios))
    logger.info("\n%s", metrics_df.to_string(index=False))
    logger.info("Figures saved to %s", figs_dir)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_cfg(config_path: str):
    from equation_graph_rca.config.settings import load_config
    return load_config(config_path)


def _make_run_id(model_name: str) -> str:
    return f"{model_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"


def _run_dir(cfg, rid: str) -> Path:
    d = cfg.results_dir / rid
    d.mkdir(parents=True, exist_ok=True)
    return d


def _save_pkl(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        pickle.dump(obj, fh)


def _load_candidates_and_nominals(cfg, rid: str) -> tuple[list[str], dict[str, float]]:
    """Load or derive candidate parameter list and nominal values."""
    struct_dir = _run_dir(cfg, rid) / "structure"
    nom_path = struct_dir / "nominal_values.pkl"
    cand_path = struct_dir / "candidates.pkl"

    if nom_path.exists() and cand_path.exists():
        with open(nom_path, "rb") as fh:
            nominal_values = pickle.load(fh)
        with open(cand_path, "rb") as fh:
            candidates = pickle.load(fh)
        return candidates, nominal_values

    # Fallback: use config candidate list with nominal = 1.0 for unknown params
    candidates = list(cfg.model.candidates)
    nominal_values = {p: 1.0 for p in candidates}
    return candidates, nominal_values


def _run_structure(cfg, rid: str) -> None:
    """Run structure extraction and save graph + influence table."""
    from equation_graph_rca.structure.omc_interface import get_omc_data
    from equation_graph_rca.structure.graph_builder import (
        build_omc_bipartite_graph, collapse_bipartite_to_variable_graph,
        build_omc_transitive_influence_table, get_reduced_graph,
    )
    from equation_graph_rca.visualization.graph_viz import plot_graph_interactive, plot_influence_heatmap

    struct_dir = _run_dir(cfg, rid) / "structure"
    struct_dir.mkdir(exist_ok=True)

    logger.info("Running structure extraction for %s ...", cfg.model.name)
    omc_data = get_omc_data(cfg.model.mo_file, cfg.model.model_name, struct_dir)
    if omc_data is None:
        logger.warning("Structure extraction failed — OMC unavailable or model error")
        return

    B = build_omc_bipartite_graph(omc_data)
    G = collapse_bipartite_to_variable_graph(B, omc_data)
    G_red = get_reduced_graph(G)

    # Save graph + influence table
    import networkx as nx
    nx.write_graphml(G_red, str(struct_dir / "graph.graphml"))

    transitive_table = build_omc_transitive_influence_table(G, omc_data)
    transitive_table.to_parquet(struct_dir / "transitive_influence.parquet")

    # Interactive graph HTML
    plot_graph_interactive(G_red, f"Dependency Graph — {cfg.model.name}", struct_dir / "graph.html")
    plot_influence_heatmap(transitive_table, "Transitive Influence", struct_dir / "influence_heatmap.png",
                           sensor_subset=cfg.model.sensors or None)

    # Derive candidates from influence table if not configured
    candidates = list(cfg.model.candidates)
    if not candidates:
        candidates = list(transitive_table.index)

    # Drop non-wear physical/design constants (wear faults only) so they are
    # never simulated in the sensitivity sweep.
    from equation_graph_rca.structure.parameter_classifier import select_wear_candidates
    keep_idx = select_wear_candidates(candidates, cfg.prior.exclude_patterns)
    candidates = [candidates[i] for i in keep_idx]

    # Save nominal values from initial sim
    nom_traj_path = _run_dir(cfg, rid) / "nominal" / "trajectory.parquet"
    nominal_values: dict[str, float] = {}
    if nom_traj_path.exists():
        traj = pd.read_parquet(nom_traj_path)
        for p in candidates:
            if p in traj.columns:
                nominal_values[p] = float(traj[p].iloc[0])
            else:
                var = omc_data.var_by_name.get(p)
                iv = var.initial_value if var else None
                try:
                    nominal_values[p] = float(iv) if iv else 1.0
                except (TypeError, ValueError):
                    nominal_values[p] = 1.0

    _save_pkl(struct_dir / "nominal_values.pkl", nominal_values)
    _save_pkl(struct_dir / "candidates.pkl", candidates)
    _save_pkl(struct_dir / "omc_data.pkl", omc_data)
    logger.info("Structure saved: %d candidates, graph %d nodes", len(candidates), G_red.number_of_nodes())


def _load_influence_table(rid: str, cfg) -> "pd.DataFrame | None":
    p = cfg.results_dir / rid / "structure" / "transitive_influence.parquet"
    if p.exists():
        return pd.read_parquet(p)
    return None


def _load_omc_data(rid: str, cfg) -> "object | None":
    p = cfg.results_dir / rid / "structure" / "omc_data.pkl"
    if p.exists():
        with open(p, "rb") as fh:
            return pickle.load(fh)
    return None


if __name__ == "__main__":
    cli()
