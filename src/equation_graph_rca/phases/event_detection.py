"""Event-based phase detection — Stage 4 (primary).

Detects switching events from step changes in discrete or control signals.
Events define phase boundaries: contiguous segments with distinct dynamics
(fill / hold / empty for a tank process).

For Three_Tanks (gravity-driven, no external control):
  - No discrete control events → single phase covering full trajectory
  - Phase segmentation relies on change-point refinement (change_point.py)
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from equation_graph_rca.config.settings import PhaseConfig

logger = logging.getLogger(__name__)


@dataclass
class PhaseEdge:
    """A detected switching event."""

    time: float
    signal_name: str
    direction: str      # 'rising' | 'falling' | 'change'
    magnitude: float    # absolute change magnitude


@dataclass
class PhaseSegment:
    """One contiguous phase segment.

    Attributes:
        start_t: Start time (inclusive).
        end_t: End time (exclusive, except for the last segment).
        label: Semantic label (e.g. 'fill', 'hold', 'empty', 'transient', 'unknown').
        weights: Per-timepoint information-content weights in [0, 1].
            w(t) = 1 / (1 + |dx/dt_normalised|).
            Large derivatives → near-zero weight (transient timestep).
        edge: The PhaseEdge that triggered this segment (None for the first).
    """

    start_t: float
    end_t: float
    label: str = "unknown"
    weights: np.ndarray = field(default_factory=lambda: np.array([1.0]))
    edge: "PhaseEdge | None" = None


def detect_events(
    traj: pd.DataFrame,
    cfg: PhaseConfig,
    signal_columns: list[str] | None = None,
) -> list[PhaseEdge]:
    """Detect switching edges in discrete/control signal columns.

    Searches for step changes where normalised |Δx / σ_x| > threshold.

    Args:
        traj: Time-indexed DataFrame from nominal simulation.
        cfg: Phase config (step threshold, min phase duration).
        signal_columns: Columns to watch for events.
            None → detect candidate columns (discrete variability heuristic:
            columns with few distinct values or dtype int/bool).

    Returns:
        Sorted list of PhaseEdge events.
    """
    if signal_columns is None:
        signal_columns = _auto_detect_signal_columns(traj)

    edges: list[PhaseEdge] = []
    times = traj.index.to_numpy(dtype=float)

    for col in signal_columns:
        if col not in traj.columns:
            continue
        vals = traj[col].to_numpy(dtype=float)
        sigma = float(np.std(vals))
        if sigma < 1e-12:
            continue   # constant signal — skip

        diffs = np.diff(vals)
        norm_diffs = np.abs(diffs) / sigma

        for i in np.where(norm_diffs > cfg.control_signal_step_threshold)[0]:
            direction = "rising" if diffs[i] > 0 else "falling"
            edges.append(PhaseEdge(
                time=float(times[i + 1]),
                signal_name=col,
                direction=direction,
                magnitude=float(abs(diffs[i])),
            ))

    edges.sort(key=lambda e: e.time)
    edges = _merge_nearby_events(edges, cfg.min_phase_duration_s)
    logger.info("Event detection: found %d phase edges", len(edges))
    return edges


def build_phase_segments(
    traj: pd.DataFrame,
    events: list[PhaseEdge],
    cfg: PhaseConfig,
    reference_columns: list[str] | None = None,
) -> list[PhaseSegment]:
    """Build PhaseSegment list from detected events and trajectory.

    Computes per-timepoint information-content weights based on the normalised
    derivative magnitude: w(t) = 1 / (1 + |dx̄/dt| / threshold)
    where dx̄ is the mean normalised derivative across reference_columns.

    Args:
        traj: Nominal simulation trajectory.
        events: Sorted list of phase edges from detect_events().
        cfg: Phase config.
        reference_columns: Columns used to compute transient weights.
            None → all numeric columns.

    Returns:
        List of PhaseSegment objects covering the full trajectory.
    """
    times = traj.index.to_numpy(dtype=float)
    t_start = float(times[0])
    t_end = float(times[-1])

    # Build boundary list
    boundaries = [t_start] + [e.time for e in events] + [t_end]

    # Compute per-timepoint transient weights
    weights = _compute_transient_weights(traj, cfg, reference_columns)

    segments: list[PhaseSegment] = []
    for seg_i in range(len(boundaries) - 1):
        s_t = boundaries[seg_i]
        e_t = boundaries[seg_i + 1]
        mask = (times >= s_t) & (times <= e_t)
        seg_weights = weights[mask]
        if len(seg_weights) == 0:
            seg_weights = np.array([1.0])

        edge = events[seg_i - 1] if seg_i > 0 else None
        label = _infer_label(edge, seg_i, len(boundaries) - 1)

        segments.append(PhaseSegment(
            start_t=s_t,
            end_t=e_t,
            label=label,
            weights=seg_weights,
            edge=edge,
        ))

    logger.info("Phase segments: %d segments from %d events", len(segments), len(events))
    return segments


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _auto_detect_signal_columns(traj: pd.DataFrame) -> list[str]:
    """Heuristically identify columns that look like discrete control signals."""
    candidates = []
    for col in traj.columns:
        vals = traj[col].dropna()
        if len(vals) == 0:
            continue
        n_unique = vals.nunique()
        n_total = len(vals)
        # Treat as discrete if: few unique values (<5% of points or ≤ 5 absolute)
        if n_unique <= 5 or n_unique / n_total < 0.05:
            candidates.append(col)
    return candidates


def _merge_nearby_events(events: list[PhaseEdge], min_gap: float) -> list[PhaseEdge]:
    """Remove events that are closer than min_gap to the previous event."""
    if not events:
        return []
    merged = [events[0]]
    for ev in events[1:]:
        if ev.time - merged[-1].time >= min_gap:
            merged.append(ev)
    return merged


def _compute_transient_weights(
    traj: pd.DataFrame,
    cfg: PhaseConfig,
    reference_columns: list[str] | None,
) -> np.ndarray:
    """Compute per-timepoint weights based on normalised derivative magnitude.

    w(t) = 1 / (1 + |dx_normalised/dt| / threshold)
    """
    if reference_columns is None:
        reference_columns = [c for c in traj.columns if pd.api.types.is_numeric_dtype(traj[c])]

    times = traj.index.to_numpy(dtype=float)
    dt = np.diff(times)
    dt = np.where(dt > 0, dt, 1.0)   # avoid div-by-zero

    # Accumulate mean |normalised dx/dt| across reference columns
    mean_abs_dx = np.zeros(len(times) - 1)
    n_used = 0
    for col in reference_columns:
        if col not in traj.columns:
            continue
        vals = traj[col].to_numpy(dtype=float)
        sigma = float(np.std(vals))
        if sigma < 1e-12:
            continue
        dx = np.abs(np.diff(vals)) / (sigma * dt)
        mean_abs_dx += dx
        n_used += 1

    if n_used > 0:
        mean_abs_dx /= n_used

    # w = 1 / (1 + mean_abs_dx / threshold)
    w_inner = 1.0 / (1.0 + mean_abs_dx / max(cfg.transient_threshold_dx, 1e-12))

    # Pad to match len(times): duplicate the last weight for the final point
    weights = np.append(w_inner, w_inner[-1] if len(w_inner) > 0 else 1.0)
    return weights.astype(np.float32)


def _infer_label(edge: "PhaseEdge | None", seg_idx: int, n_segs: int) -> str:
    """Infer a semantic label from the triggering edge."""
    if edge is None:
        return "initial"
    name = edge.signal_name.lower()
    if "fill" in name or "inlet" in name or "in" in name:
        return "fill" if edge.direction == "rising" else "hold"
    if "drain" in name or "outlet" in name or "out" in name:
        return "empty" if edge.direction == "rising" else "hold"
    if "valve" in name or "actuator" in name:
        return "active" if edge.direction == "rising" else "idle"
    return f"phase_{seg_idx}"
