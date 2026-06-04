"""ΔV(t) per-sensor deviation plots with σ bands and event alignment markers."""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from equation_graph_rca.phases.event_detection import PhaseSegment

logger = logging.getLogger(__name__)


def plot_deviation(
    delta_V: np.ndarray,
    timepoints: np.ndarray,
    sensor_names: list[str],
    sigma: dict[str, float],
    segments: list[PhaseSegment],
    output_path: Path,
    title: str = "Deviation ΔV(t) = real − nominal",
    n_sigma_bands: float = 2.0,
) -> Path:
    """Plot ΔV(t) per sensor with ±n_sigma_bands σ noise bands.

    Args:
        delta_V: Shape (T, Ns).
        timepoints: Shape (T,).
        sensor_names: Length-Ns sensor names.
        sigma: Per-sensor noise σ estimates.
        segments: Phase segments for event boundary markers.
        output_path: PNG output path.
        title: Figure title.
        n_sigma_bands: σ multiplier for the noise band (default 2 → ±2σ).

    Returns:
        Path to the saved PNG.
    """
    n_sensors = len(sensor_names)
    fig, axes = plt.subplots(n_sensors, 1, figsize=(14, 2.5 * n_sensors), sharex=True)
    if n_sensors == 1:
        axes = [axes]

    for j, (ax, sensor) in enumerate(zip(axes, sensor_names)):
        dv = delta_V[:, j] if j < delta_V.shape[1] else np.zeros_like(timepoints)
        sig = sigma.get(sensor, 1.0)

        ax.plot(timepoints, dv, color="#2980B9", linewidth=1.2, label="ΔV(t)")
        ax.axhline(0, color="black", linewidth=0.5)
        ax.fill_between(timepoints, -n_sigma_bands * sig, n_sigma_bands * sig,
                        alpha=0.2, color="#27AE60", label=f"±{n_sigma_bands:.0f}σ")
        ax.set_ylabel(f"Δ{sensor}", fontsize=8)
        ax.grid(True, alpha=0.3)

        # Phase boundary markers
        for seg in segments[1:]:   # skip the first (starts at t=0)
            ax.axvline(seg.start_t, color="#E74C3C", linewidth=0.8, linestyle=":", alpha=0.7)

        if j == 0:
            ax.legend(fontsize=7, loc="upper right")

    axes[-1].set_xlabel("Time (s)")
    axes[0].set_title(title, fontsize=11)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    logger.info("Deviation plot saved: %s", output_path)
    return output_path
