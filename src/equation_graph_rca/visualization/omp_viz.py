"""OMP iteration visualisation — cumulative explained share waterfall."""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt

from equation_graph_rca.inversion.omp_solver import OmpResult

logger = logging.getLogger(__name__)


def plot_omp_iterations(
    omp_result: OmpResult,
    output_path: Path,
    target_es: float = 0.95,
    title: str = "OMP Inversion — Cumulative Explained Share",
) -> Path:
    """Plot cumulative explained share per OMP step (waterfall chart).

    Args:
        omp_result: OMP inversion result.
        output_path: PNG output path.
        target_es: Target explained share line.
        title: Figure title.

    Returns:
        Path to the saved PNG.
    """
    iters = omp_result.omp_iterations
    if not iters:
        logger.warning("No OMP iterations to plot")
        return output_path

    labels = [it["param"].split(".")[-1] for it in iters]   # last segment for brevity
    incremental = [it["marginal_gain"] for it in iters]
    cumulative = [it["cumulative_es"] for it in iters]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Cumulative ES
    ax = axes[0]
    ax.plot(range(1, len(cumulative) + 1), cumulative, "o-", color="#2980B9", linewidth=2)
    ax.axhline(target_es, color="#E74C3C", linestyle="--", linewidth=1, label=f"target={target_es:.0%}")
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_xlabel("OMP step (parameter added)")
    ax.set_ylabel("Cumulative Explained Share")
    ax.set_ylim(0, 1.05)
    ax.set_title("Cumulative ES")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Incremental (marginal) gain
    ax2 = axes[1]
    colors = ["#27AE60" if g > 0.01 else "#E74C3C" for g in incremental]
    ax2.bar(range(1, len(incremental) + 1), incremental, color=colors)
    ax2.set_xticks(range(1, len(labels) + 1))
    ax2.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax2.set_xlabel("OMP step")
    ax2.set_ylabel("Marginal Explained Share")
    ax2.set_title("Incremental (marginal) ES per Step")
    ax2.grid(True, alpha=0.3)

    fig.suptitle(title, fontsize=11)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    logger.info("OMP iteration plot saved: %s", output_path)
    return output_path
