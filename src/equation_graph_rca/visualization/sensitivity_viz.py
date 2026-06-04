"""Sensitivity matrix S(t) visualisation — heatmaps and column fingerprints."""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def plot_sensitivity_heatmap(
    S_tensor: np.ndarray,
    timepoints: np.ndarray,
    param_names: list[str],
    sensor_names: list[str],
    output_path: Path,
    sensor_idx: int = 0,
    title: str | None = None,
) -> Path:
    """Heatmap of S[:, :, sensor_idx] — sensitivity of one sensor over time.

    Args:
        S_tensor: Shape (T, P, Ns).
        timepoints: Shape (T,).
        param_names: Length-P list.
        sensor_names: Length-Ns list.
        output_path: PNG output path.
        sensor_idx: Which sensor to plot (default 0).
        title: Figure title (auto-generated if None).

    Returns:
        Path to the saved PNG.
    """
    import seaborn as sns

    if sensor_idx >= S_tensor.shape[2]:
        logger.warning("sensor_idx %d out of range (Ns=%d)", sensor_idx, S_tensor.shape[2])
        sensor_idx = 0

    S_slice = S_tensor[:, :, sensor_idx]   # (T, P)
    sensor_name = sensor_names[sensor_idx] if sensor_idx < len(sensor_names) else f"sensor_{sensor_idx}"

    df = pd.DataFrame(S_slice.T, index=param_names, columns=timepoints.round(1))

    fig, ax = plt.subplots(figsize=(min(20, max(10, len(timepoints) * 0.2)), max(5, len(param_names) * 0.25)))
    vmax = float(np.max(np.abs(S_slice)))
    sns.heatmap(
        df, ax=ax, cmap="RdBu_r", center=0, vmin=-vmax, vmax=vmax,
        xticklabels=max(1, len(timepoints) // 20),
        yticklabels=True, cbar_kws={"label": "Normalised ∂V/∂p"},
    )
    ax.set_title(title or f"Sensitivity S(t) — sensor: {sensor_name}", fontsize=11)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Parameter")
    plt.xticks(fontsize=7)
    plt.yticks(fontsize=7)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    logger.info("S heatmap saved: %s", output_path)
    return output_path


def plot_column_fingerprints(
    S_tensor: np.ndarray,
    timepoints: np.ndarray,
    param_names: list[str],
    sensor_names: list[str],
    output_path: Path,
    top_n: int = 10,
) -> Path:
    """Plot S(t) profile (fingerprint) for top_n most active parameters.

    Args:
        S_tensor: Shape (T, P, Ns).
        timepoints: Shape (T,).
        param_names: Length-P list.
        sensor_names: Length-Ns list.
        output_path: PNG output path.
        top_n: Number of parameters to show.

    Returns:
        Path to the saved PNG.
    """
    T, P, Ns = S_tensor.shape
    max_abs = np.max(np.abs(S_tensor), axis=(0, 2))   # (P,)
    top_idx = np.argsort(max_abs)[::-1][:top_n]

    n_cols = min(3, top_n)
    n_rows = (top_n + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 3 * n_rows), sharex=True)
    axes_flat = np.array(axes).flatten()

    for k, pidx in enumerate(top_idx):
        ax = axes_flat[k]
        for s_i, sname in enumerate(sensor_names):
            ax.plot(timepoints, S_tensor[:, pidx, s_i], label=sname, linewidth=1.0)
        ax.axhline(0, color="black", linewidth=0.5, linestyle="--")
        ax.set_title(param_names[pidx], fontsize=8)
        ax.grid(True, alpha=0.3)
        if k == 0 and Ns <= 6:
            ax.legend(fontsize=6, loc="upper right")

    for k in range(len(top_idx), len(axes_flat)):
        axes_flat[k].set_visible(False)

    fig.suptitle("Parameter Sensitivity Fingerprints (top most active)", fontsize=11)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    logger.info("Column fingerprints saved: %s", output_path)
    return output_path
