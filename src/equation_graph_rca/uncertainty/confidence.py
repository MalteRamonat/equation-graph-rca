"""Confidence indicator — Stage 8.

Aggregates OMP result, bootstrap frequencies, and linearity-guard outcome
into a single three-level indicator:

  STABLE     — high explained share, high selection frequency, residual ok
  AMBIGUOUS  — low selection frequency or large equivalence classes
  UNEXPLAINED — low explained share or residual >> σ (possibly nonlinear or
                parameter outside candidate set)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from equation_graph_rca.config.settings import BootstrapConfig
from equation_graph_rca.inversion.omp_solver import OmpResult
from equation_graph_rca.uncertainty.bootstrap import BootstrapResult

ConfidenceLevel = Literal["STABLE", "AMBIGUOUS", "UNEXPLAINED"]


@dataclass
class ConfidenceReport:
    level: ConfidenceLevel
    reason: str
    top1_selection_freq: float
    total_explained_share: float
    linearity_ok: bool


def compute_confidence(
    omp_result: OmpResult,
    bootstrap_result: BootstrapResult,
    linearity_ok: bool,
    cfg: BootstrapConfig,
) -> ConfidenceReport:
    """Combine OMP + bootstrap + linearity into a confidence level.

    Args:
        omp_result: Primary OMP inversion result.
        bootstrap_result: Residual bootstrap results.
        linearity_ok: True if chi-square linearity guard passed.
        cfg: Bootstrap config (thresholds).

    Returns:
        ConfidenceReport with level and human-readable reason.
    """
    es = omp_result.es.total_es
    freq = bootstrap_result.top1_selection_freq

    # Cascade rules (most severe first)
    if es < cfg.confidence_explained_threshold:
        return ConfidenceReport(
            level="UNEXPLAINED",
            reason=(
                f"Explained share {es:.2f} < threshold {cfg.confidence_explained_threshold:.2f}. "
                "Possible causes: fault parameter not in candidate set, "
                "or severe nonlinearity (check linearity guard)."
            ),
            top1_selection_freq=freq,
            total_explained_share=es,
            linearity_ok=linearity_ok,
        )

    if not linearity_ok:
        return ConfidenceReport(
            level="UNEXPLAINED",
            reason=(
                "Linearity guard FAILED: unexplained residual exceeds noise level. "
                "The linear approximation may be too coarse for the fault size, "
                "or there is an unmodelled cause."
            ),
            top1_selection_freq=freq,
            total_explained_share=es,
            linearity_ok=linearity_ok,
        )

    if freq < cfg.confidence_stable_threshold:
        return ConfidenceReport(
            level="AMBIGUOUS",
            reason=(
                f"Top-1 selection frequency {freq:.2f} < threshold {cfg.confidence_stable_threshold:.2f}. "
                "The diagnosis is sensitive to noise; possibly an equivalence class."
            ),
            top1_selection_freq=freq,
            total_explained_share=es,
            linearity_ok=linearity_ok,
        )

    return ConfidenceReport(
        level="STABLE",
        reason=(
            f"ES={es:.2f}, selection_freq={freq:.2f}, linearity OK. "
            "Diagnosis is reliable."
        ),
        top1_selection_freq=freq,
        total_explained_share=es,
        linearity_ok=linearity_ok,
    )
