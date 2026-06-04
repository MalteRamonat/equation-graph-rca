"""Bootstrap UQ visualisation — selection frequencies, box plots, co-selection matrix."""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from equation_graph_rca.uncertainty.bootstrap import BootstrapResult
from equation_graph_rca.identifiability.collinearity import EquivalenceClass

logger = logging.getLogger(__name__)


def plot_selection_frequencies(
    bootstrap: BootstrapResult,
    output_path: Path,
    top_n: int = 20,
    title: str = "Bootstrap Parameter Selection Frequencies",
) -> Path:
    """Bar chart of selection frequency per parameter (top_n by frequency)."""
    freqs = bootstrap.selection_frequency
    sorted_params = sorted(freqs, key=lambda p: freqs[p], reverse=True)[:top_n]
    values = [freqs[p] for p in sorted_params]

    fig, ax = plt.subplots(figsize=(12, 4))
    colors = ["#27AE60" if v >= 0.5 else "#E74C3C" for v in values]
    ax.barh(range(len(sorted_params)), values[::-1], color=colors[::-1])
    ax.set_yticks(range(len(sorted_params)))
    ax.set_yticklabels([p.split(".")[-1] for p in sorted_params[::-1]], fontsize=8)
    ax.axvline(0.5, color="black", linestyle="--", linewidth=0.8, label="0.5 threshold")
    ax.set_xlabel("Selection Frequency")
    ax.set_xlim(0, 1)
    ax.set_title(title, fontsize=11)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, axis="x")
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    logger.info("Selection frequency plot saved: %s", output_path)
    return output_path


def plot_explained_share_boxplots(
    bootstrap: BootstrapResult,
    output_path: Path,
    top_n: int = 15,
    title: str = "Bootstrap Explained Share Distributions",
) -> Path:
    """Box plots of explained share distribution per parameter."""
    freqs = bootstrap.selection_frequency
    # Show top_n by selection frequency
    sorted_params = sorted(freqs, key=lambda p: freqs[p], reverse=True)[:top_n]
    data = [bootstrap.es_distributions.get(p, [0.0]) for p in sorted_params]

    fig, ax = plt.subplots(figsize=(12, 4))
    bp = ax.boxplot(data, labels=[p.split(".")[-1] for p in sorted_params],
                    patch_artist=True, notch=False)
    for patch in bp["boxes"]:
        patch.set_facecolor("#AED6F1")
    ax.set_xlabel("Parameter")
    ax.set_ylabel("Explained Share")
    ax.set_title(title, fontsize=11)
    plt.xticks(rotation=45, ha="right", fontsize=8)
    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    logger.info("ES box plots saved: %s", output_path)
    return output_path


def plot_co_selection_matrix(
    bootstrap: BootstrapResult,
    output_path: Path,
    top_n: int = 15,
    title: str = "Bootstrap Co-Selection Matrix",
) -> Path:
    """Heatmap of pairwise co-selection frequencies (empirical equivalence classes)."""
    freqs = bootstrap.selection_frequency
    sorted_params = sorted(freqs, key=lambda p: freqs[p], reverse=True)[:top_n]
    param_to_idx = {p: i for i, p in enumerate(bootstrap.param_names)}

    indices = [param_to_idx[p] for p in sorted_params if p in param_to_idx]
    labels = [p.split(".")[-1] for p in sorted_params if p in param_to_idx]
    co_sub = bootstrap.co_selection_matrix[np.ix_(indices, indices)]

    fig, ax = plt.subplots(figsize=(max(6, len(labels) * 0.6), max(6, len(labels) * 0.6)))
    sns.heatmap(
        co_sub, ax=ax, annot=True, fmt=".2f", cmap="Blues",
        xticklabels=labels, yticklabels=labels,
        vmin=0, vmax=1, linewidths=0.5,
    )
    ax.set_title(title, fontsize=11)
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    logger.info("Co-selection matrix saved: %s", output_path)
    return output_path


def plot_collinearity_heatmap(
    C_matrix: np.ndarray,
    param_names: list[str],
    output_path: Path,
    threshold: float = 0.99,
    top_n: int = 30,
    title: str = "Parameter Collinearity (Identifiability)",
) -> Path:
    """Heatmap of pairwise column collinearity |<S_i, S_j>|/(||S_i||·||S_j||)."""
    n = min(top_n, len(param_names))
    C_sub = C_matrix[:n, :n]
    labels = [p.split(".")[-1] for p in param_names[:n]]

    fig, ax = plt.subplots(figsize=(max(6, n * 0.5), max(6, n * 0.5)))
    mask = np.eye(n, dtype=bool)
    sns.heatmap(
        C_sub, ax=ax, cmap="Reds", vmin=0, vmax=1,
        xticklabels=labels, yticklabels=labels,
        linewidths=0.3, mask=mask, annot=n <= 15, fmt=".2f",
    )
    ax.set_title(f"{title}\n(threshold={threshold:.2f})", fontsize=10)
    plt.xticks(rotation=45, ha="right", fontsize=7)
    plt.yticks(rotation=0, fontsize=7)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    logger.info("Collinearity heatmap saved: %s", output_path)
    return output_path
