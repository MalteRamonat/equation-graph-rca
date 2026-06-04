"""PELT-based change-point refinement — Stage 4 (secondary).

Applies offline change-point detection (ruptures.Pelt) to refine phase
boundaries identified by event_detection.py.  New breakpoints are enforced
to lie within ε of existing event boundaries (temporal contiguity constraint),
preventing spurious phase splits in the middle of a quasi-stationary segment.

The sensitivity matrix S(t) is a natural input for change-point detection
because structural changes in S indicate that different parameters become
dominant — exactly the transitions we want to capture as phase boundaries.
"""
from __future__ import annotations

import logging

import numpy as np

from equation_graph_rca.config.settings import PhaseConfig
from equation_graph_rca.phases.event_detection import PhaseSegment, build_phase_segments

logger = logging.getLogger(__name__)


def refine_segments_with_changepoints(
    segments: list[PhaseSegment],
    S_tensor: np.ndarray,
    timepoints: np.ndarray,
    cfg: PhaseConfig,
    snap_tolerance_s: float = 10.0,
) -> list[PhaseSegment]:
    """Refine phase boundaries using PELT change-point detection on S(t).

    Change points that are NOT within snap_tolerance_s of an existing event
    boundary are discarded (temporal contiguity constraint).

    Args:
        segments: Initial phase segments from build_phase_segments().
        S_tensor: Shape (T, P, Ns) — sensitivity matrix at sampled timepoints.
        timepoints: Shape (T,) — time values corresponding to S_tensor rows.
        cfg: Phase config (pelt_penalty, min_phase_duration_s).
        snap_tolerance_s: Maximum distance a new change point may be from an
            existing boundary to be accepted.

    Returns:
        Refined list of PhaseSegment objects.
    """
    try:
        import ruptures as rpt
    except ImportError:
        logger.warning("ruptures not installed — skipping PELT refinement")
        return segments

    # Build signal for ruptures: flatten S over (P, Ns) → (T, P×Ns)
    T, P, Ns = S_tensor.shape
    signal = S_tensor.reshape(T, P * Ns).astype(float)

    # Run PELT
    model = rpt.Pelt(model="rbf").fit(signal)
    try:
        breakpoints = model.predict(pen=cfg.pelt_penalty)
    except Exception as exc:
        logger.warning("PELT failed: %s — skipping refinement", exc)
        return segments

    # Convert ruptures breakpoint indices to times
    # ruptures returns 1-indexed endpoints; last element = len(signal)
    bp_times = []
    for bp_idx in breakpoints[:-1]:   # skip the final sentinel
        if 0 <= bp_idx < len(timepoints):
            bp_times.append(float(timepoints[bp_idx]))

    # Existing boundaries
    existing_boundaries = {s.start_t for s in segments} | {s.end_t for s in segments}

    # Accept only change points close to existing boundaries
    accepted = set()
    for bp_t in bp_times:
        nearest_dist = min(abs(bp_t - b) for b in existing_boundaries)
        if nearest_dist <= snap_tolerance_s:
            accepted.add(bp_t)
        else:
            logger.debug("PELT breakpoint t=%.1f rejected (nearest boundary %.1f s away)", bp_t, nearest_dist)

    if accepted:
        logger.info("PELT refinement: accepted %d/%d breakpoints", len(accepted), len(bp_times))
    else:
        logger.info("PELT refinement: no accepted breakpoints — segments unchanged")

    # Re-build boundaries with accepted change points
    all_boundaries = sorted(existing_boundaries | accepted)

    # Merge boundaries that are too close
    merged: list[float] = [all_boundaries[0]]
    for b in all_boundaries[1:]:
        if b - merged[-1] >= cfg.min_phase_duration_s:
            merged.append(b)

    if len(merged) <= 2:   # only start + end
        return segments

    # Re-create segments (inherit weights from nearest original segment)
    refined: list[PhaseSegment] = []
    for i in range(len(merged) - 1):
        s_t = merged[i]
        e_t = merged[i + 1]
        # Find original segment that best overlaps
        orig = _find_best_overlap(segments, s_t, e_t)
        # Slice weights
        if orig and len(orig.weights) > 1:
            # Interpolate weight selection: assume weights uniform within orig segment
            frac_start = (s_t - orig.start_t) / max(orig.end_t - orig.start_t, 1e-6)
            frac_end = (e_t - orig.start_t) / max(orig.end_t - orig.start_t, 1e-6)
            frac_start = max(0.0, min(1.0, frac_start))
            frac_end = max(0.0, min(1.0, frac_end))
            i_start = int(frac_start * len(orig.weights))
            i_end = max(i_start + 1, int(frac_end * len(orig.weights)))
            w = orig.weights[i_start:i_end]
        else:
            w = np.array([1.0])
        refined.append(PhaseSegment(
            start_t=s_t,
            end_t=e_t,
            label=(orig.label if orig else "unknown"),
            weights=w,
            edge=(orig.edge if orig else None),
        ))

    return refined


def _find_best_overlap(segments: list[PhaseSegment], s_t: float, e_t: float) -> "PhaseSegment | None":
    """Return the original segment with the largest overlap with [s_t, e_t]."""
    best = None
    best_overlap = 0.0
    for seg in segments:
        overlap = min(e_t, seg.end_t) - max(s_t, seg.start_t)
        if overlap > best_overlap:
            best_overlap = overlap
            best = seg
    return best
