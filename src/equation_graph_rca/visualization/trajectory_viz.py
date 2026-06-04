"""Nominal trajectory visualisation with phase overlays and transient weights."""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from equation_graph_rca.phases.event_detection import PhaseSegment

logger = logging.getLogger(__name__)

# Colour cycle for phases
_PHASE_COLORS = ["#AED6F1", "#A9DFBF", "#F9E79F", "#F5CBA7", "#D2B4DE",
                 "#FADBD8", "#D5D8DC", "#A3E4D7", "#FDEBD0", "#D6EAF8"]


def plot_trajectory_with_phases(
    traj: pd.DataFrame,
    segments: list[PhaseSegment],
    sensor_names: list[str],
    output_path: Path,
    title: str = "Nominal Trajectory with Phase Segmentation",
    show_weights: bool = True,
) -> Path:
    """Plot nominal trajectory per sensor with phase overlay and transient weights.

    Args:
        traj: Time-indexed DataFrame.
        segments: Phase segments with labels and weights.
        sensor_names: Sensor columns to plot.
        output_path: PNG output path.
        title: Figure title.
        show_weights: If True, overlay transient weight shading.

    Returns:
        Path to the saved PNG.
    """
    available = [s for s in sensor_names if s in traj.columns]
    if not available:
        logger.warning("No sensor columns found in trajectory for plotting")
        return output_path

    n_sensors = len(available)
    fig, axes = plt.subplots(n_sensors + (1 if show_weights else 0), 1,
                              figsize=(14, 2.5 * (n_sensors + 1)), sharex=True)
    if n_sensors == 1 and not show_weights:
        axes = [axes]
    elif isinstance(axes, plt.Axes):
        axes = [axes]

    times = traj.index.to_numpy(dtype=float)
    patches = []

    # Phase shading on all axes
    for seg_i, seg in enumerate(segments):
        col = _PHASE_COLORS[seg_i % len(_PHASE_COLORS)]
        for ax in axes:
            ax.axvspan(seg.start_t, seg.end_t, alpha=0.25, color=col, zorder=0)
        patches.append(mpatches.Patch(facecolor=col, alpha=0.5, label=f"{seg.label}"))

    # Plot each sensor
    for i, sensor in enumerate(available):
        ax = axes[i]
        vals = traj[sensor].to_numpy(dtype=float)
        ax.plot(times, vals, linewidth=1.5, color="#2C3E50")
        ax.set_ylabel(sensor, fontsize=8)
        ax.grid(True, alpha=0.3)

    # Transient weight panel
    if show_weights and segments:
        ax_w = axes[-1]
        all_weights = np.ones(len(times))
        for seg in segments:
            mask = (times >= seg.start_t) & (times <= seg.end_t)
            n_seg = int(mask.sum())
            if n_seg > 0 and len(seg.weights) > 0:
                w_interp = np.interp(
                    np.linspace(0, 1, n_seg),
                    np.linspace(0, 1, len(seg.weights)),
                    seg.weights.astype(float),
                )
                all_weights[mask] = w_interp
        ax_w.plot(times, all_weights, color="#E74C3C", linewidth=1.2)
        ax_w.set_ylabel("Info weight", fontsize=8)
        ax_w.set_ylim(-0.05, 1.05)
        ax_w.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Time (s)")
    axes[0].set_title(title, fontsize=11)
    if patches:
        axes[0].legend(handles=patches, loc="upper right", fontsize=7, ncol=min(5, len(patches)))

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    logger.info("Trajectory plot saved: %s", output_path)
    return output_path
