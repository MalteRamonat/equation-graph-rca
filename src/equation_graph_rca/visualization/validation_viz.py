"""Validation dashboard — Hit@k/MRR tables, degradation curve, robustness sweeps."""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

logger = logging.getLogger(__name__)


def plot_degradation_curve(
    degradation_df: pd.DataFrame,
    output_path: Path,
    k: int = 1,
    title: str = "RCA Performance vs Number of Simultaneous Faults",
) -> Path:
    """Plot Hit@k and MRR vs fault count.

    Args:
        degradation_df: Output of metrics.degradation_curve().
        output_path: PNG output path.
        k: k used for Hit@k.
        title: Figure title.

    Returns:
        Path to the saved PNG.
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    x = degradation_df["n_faults"]
    hit_col = f"hit_at_{k}"

    ax.plot(x, degradation_df[hit_col], "o-", label=f"Hit@{k}", color="#2980B9", linewidth=2)
    ax.plot(x, degradation_df["mrr"], "s--", label="MRR", color="#E74C3C", linewidth=2)
    ax.set_xlabel("Number of Simultaneous Faults")
    ax.set_ylabel("Score")
    ax.set_ylim(-0.05, 1.05)
    ax.set_xticks(list(x))
    ax.legend(fontsize=9)
    ax.set_title(title, fontsize=11)
    ax.grid(True, alpha=0.3)

    # Annotate case counts
    for _, row in degradation_df.iterrows():
        ax.annotate(f"n={int(row['n_cases'])}", (row["n_faults"], row[hit_col]),
                    textcoords="offset points", xytext=(3, 5), fontsize=7)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    logger.info("Degradation curve saved: %s", output_path)
    return output_path


def plot_sigma_robustness(
    robustness_df: pd.DataFrame,
    output_path: Path,
    k: int = 1,
    title: str = "Robustness to σ Misspecification",
) -> Path:
    """Plot Hit@k and MRR vs σ scaling factor.

    Args:
        robustness_df: Output of metrics.sigma_robustness_sweep().
        output_path: PNG output path.
        k: k for Hit@k.
        title: Figure title.

    Returns:
        Path to the saved PNG.
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    x = robustness_df["sigma_factor"]
    hit_col = f"hit_at_{k}"

    ax.plot(x, robustness_df[hit_col], "o-", label=f"Hit@{k}", color="#2980B9", linewidth=2)
    ax.plot(x, robustness_df["mrr"], "s--", label="MRR", color="#E74C3C", linewidth=2)
    ax.axvline(1.0, color="gray", linestyle=":", linewidth=1, label="nominal σ")
    ax.set_xlabel("σ Scaling Factor")
    ax.set_ylabel("Score")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(fontsize=9)
    ax.set_title(title, fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    logger.info("σ robustness plot saved: %s", output_path)
    return output_path


def plot_hit_at_k_summary(
    curve_equiv: pd.DataFrame,
    curve_exact: pd.DataFrame,
    output_path: Path,
    k_marks: tuple[int, ...] = (1, 3, 5),
    title: str = "RCA Ranking Performance",
) -> Path:
    """Headline performance overview: Hit@{1,3,5} bars + cumulative Hit@k (CMC) curve.

    Left panel  — bar chart of Hit@1/3/5 with absolute counts (n_hits / N) annotated.
    Right panel — full Cumulative Match Characteristic curve (Hit@k vs rank k).

    Both panels show two series:
      • "incl. identifiable equivalents" — a hit if the true cause OR a
        structurally-indistinguishable (collinear) sibling is in the top-k.
      • "exact parameter"               — a hit only on the exact true parameter.

    Args:
        curve_equiv: Output of metrics.hit_at_k_curve(exact=False).
        curve_exact: Output of metrics.hit_at_k_curve(exact=True).
        output_path: PNG output path.
        k_marks: Which k values to show as bars (default 1, 3, 5).
        title: Figure suptitle.

    Returns:
        Path to the saved PNG.
    """
    n_total = int(curve_equiv["n"].iloc[0]) if len(curve_equiv) else 0
    c_equiv = curve_equiv.set_index("k")
    c_exact = curve_exact.set_index("k")

    fig, (ax_bar, ax_cmc) = plt.subplots(1, 2, figsize=(13, 5.2),
                                         gridspec_kw={"width_ratios": [1.0, 1.3]})

    # --- Left: Hit@{1,3,5} grouped bars ---
    import numpy as np
    marks = [k for k in k_marks if k in c_equiv.index]
    x = np.arange(len(marks))
    w = 0.38
    equiv_rates = [c_equiv.loc[k, "hit_rate"] for k in marks]
    exact_rates = [c_exact.loc[k, "hit_rate"] for k in marks]
    equiv_hits = [int(c_equiv.loc[k, "n_hits"]) for k in marks]
    exact_hits = [int(c_exact.loc[k, "n_hits"]) for k in marks]

    b1 = ax_bar.bar(x - w / 2, equiv_rates, w, label="incl. identifiable equivalents",
                    color="#2980B9")
    b2 = ax_bar.bar(x + w / 2, exact_rates, w, label="exact parameter", color="#85C1E9")
    for bars, hits in ((b1, equiv_hits), (b2, exact_hits)):
        for rect, h in zip(bars, hits):
            ax_bar.annotate(f"{h}/{n_total}\n{rect.get_height():.0%}",
                            (rect.get_x() + rect.get_width() / 2, rect.get_height()),
                            textcoords="offset points", xytext=(0, 3),
                            ha="center", va="bottom", fontsize=8)
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels([f"Top-{k}" for k in marks])
    ax_bar.set_ylabel("Fraction of test cases with true cause in Top-k")
    ax_bar.set_ylim(0, 1.08)
    ax_bar.set_title(f"Hit@k  (N = {n_total} test cases)", fontsize=10)
    ax_bar.legend(fontsize=8, loc="upper left")
    ax_bar.grid(True, axis="y", alpha=0.3)

    # --- Right: full CMC curve ---
    ax_cmc.plot(c_equiv.index, c_equiv["hit_rate"], "o-", color="#2980B9",
                linewidth=2, label="incl. identifiable equivalents")
    ax_cmc.plot(c_exact.index, c_exact["hit_rate"], "s--", color="#85C1E9",
                linewidth=2, label="exact parameter")
    for k in marks:
        ax_cmc.axvline(k, color="gray", linestyle=":", linewidth=0.8, alpha=0.6)
    ax_cmc.set_xlabel("Rank k (true cause within top-k)")
    ax_cmc.set_ylabel("Cumulative hit rate")
    ax_cmc.set_ylim(0, 1.05)
    ax_cmc.set_xticks(list(c_equiv.index))
    ax_cmc.set_title("Cumulative Match Characteristic (CMC)", fontsize=10)
    ax_cmc.legend(fontsize=8, loc="lower right")
    ax_cmc.grid(True, alpha=0.3)

    fig.suptitle(title, fontsize=12, y=1.00)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    logger.info("Hit@k summary saved: %s", output_path)
    return output_path


_METHOD_COLORS = {
    "cosine": "#27AE60",     # scale-free (correlation)
    "prior": "#2980B9",      # prior-weighted (OMP selection)
    "ridge": "#E67E22",      # ridge baseline
    "random": "#95A5A6",     # chance baseline
}
_METHOD_LABELS = {
    "cosine": "cosine (scale-free)",
    "prior": "prior-weighted",
    "ridge": "ridge baseline",
    "random": "random (chance)",
}


def plot_method_comparison(
    curves: dict[str, pd.DataFrame],
    output_path: Path,
    random_curve: pd.DataFrame | None = None,
    k_marks: tuple[int, ...] = (1, 3, 5),
    title: str = "RCA Ranking Performance — Method Comparison",
    n_candidates: int | None = None,
) -> Path:
    """Compare ranking methods with confidence intervals + a chance baseline.

    Left panel  — Top-{1,3,5} grouped bars per method, with 95% Wilson CI error bars.
    Right panel — Cumulative Match Characteristic (CMC) curves with shaded CI bands,
                  plus the random-ranking chance baseline (dashed).

    Args:
        curves: Map method name → hit_at_k_curve DataFrame (needs k, hit_rate,
            n_hits, n, ci_lo, ci_hi).  Keys should be in _METHOD_COLORS.
        output_path: PNG output path.
        random_curve: Optional random-baseline curve (k, hit_rate) for the CMC panel.
        k_marks: Which k to show as bars.
        title: Figure suptitle.

    Returns:
        Path to the saved PNG.
    """
    import numpy as np

    methods = [m for m in ("cosine", "prior", "ridge") if m in curves]
    if not methods:
        methods = list(curves.keys())
    n_total = int(next(iter(curves.values()))["n"].iloc[0]) if curves else 0

    fig, (ax_bar, ax_cmc) = plt.subplots(1, 2, figsize=(14, 5.4),
                                         gridspec_kw={"width_ratios": [1.05, 1.25]})

    # --- Left: grouped Top-k bars with CI error bars ---
    marks = list(k_marks)
    x = np.arange(len(marks))
    w = 0.8 / max(1, len(methods))
    for mi, m in enumerate(methods):
        c = curves[m].set_index("k")
        rates = [c.loc[k, "hit_rate"] if k in c.index else 0.0 for k in marks]
        lo = [c.loc[k, "hit_rate"] - c.loc[k, "ci_lo"] if k in c.index else 0.0 for k in marks]
        hi = [c.loc[k, "ci_hi"] - c.loc[k, "hit_rate"] if k in c.index else 0.0 for k in marks]
        offset = (mi - (len(methods) - 1) / 2) * w
        ax_bar.bar(x + offset, rates, w, label=_METHOD_LABELS.get(m, m),
                   color=_METHOD_COLORS.get(m), yerr=[lo, hi], capsize=3,
                   error_kw={"elinewidth": 1, "alpha": 0.7})
    if random_curve is not None:
        rc = random_curve.set_index("k")
        for k in marks:
            if k in rc.index:
                ax_bar.axhline(rc.loc[k, "hit_rate"], color=_METHOD_COLORS["random"],
                               linestyle=":", linewidth=0.8, alpha=0.5)
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels([f"Top-{k}" for k in marks])
    cand_txt = f", P = {n_candidates} candidates" if n_candidates else ""
    ax_bar.set_ylabel("Hit@k  (true cause in Top-k)")
    ax_bar.set_ylim(0, 1.05)
    ax_bar.set_title(f"Hit@k with 95% CI  (N = {n_total} cases{cand_txt})", fontsize=10)
    ax_bar.legend(fontsize=8, loc="upper left")
    ax_bar.grid(True, axis="y", alpha=0.3)

    # --- Right: CMC curves with CI bands ---
    for m in methods:
        c = curves[m]
        ax_cmc.plot(c["k"], c["hit_rate"], "o-", color=_METHOD_COLORS.get(m),
                    linewidth=2, markersize=4, label=_METHOD_LABELS.get(m, m))
        ax_cmc.fill_between(c["k"], c["ci_lo"], c["ci_hi"],
                            color=_METHOD_COLORS.get(m), alpha=0.13)
    if random_curve is not None:
        ax_cmc.plot(random_curve["k"], random_curve["hit_rate"], "--",
                    color=_METHOD_COLORS["random"], linewidth=1.5,
                    label=_METHOD_LABELS["random"])
    ax_cmc.set_xlabel("Rank k (true cause within top-k)")
    ax_cmc.set_ylabel("Cumulative hit rate")
    ax_cmc.set_ylim(0, 1.05)
    ax_cmc.set_xticks(list(next(iter(curves.values()))["k"]))
    ax_cmc.set_title("Cumulative Match Characteristic (CMC)", fontsize=10)
    ax_cmc.legend(fontsize=8, loc="lower right")
    ax_cmc.grid(True, alpha=0.3)

    fig.suptitle(title, fontsize=12, y=1.00)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    logger.info("Method-comparison figure saved: %s", output_path)
    return output_path


def plot_map_degradation(
    map_df: pd.DataFrame,
    output_path: Path,
    title: str = "Multi-Fault Performance (base-rate-corrected)",
) -> Path:
    """Plot MAP and Recall@m vs fault count, with the random-MAP chance baseline.

    Replaces the raw Hit@1 degradation curve, which was inflated for multi-fault
    cases (more faults → higher chance of hitting any faulted parameter).

    Args:
        map_df: Output of metrics.map_degradation_curve()
            (columns n_faults, map, recall_at_m, map_random, n_cases).
        output_path: PNG output path.
        title: Figure title.

    Returns:
        Path to the saved PNG.
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    x = map_df["n_faults"]
    ax.plot(x, map_df["map"], "o-", color="#2980B9", linewidth=2, label="MAP (method)")
    ax.plot(x, map_df["recall_at_m"], "s--", color="#27AE60", linewidth=2,
            label="Recall@m (all m faults in top-m)")
    ax.plot(x, map_df["map_random"], ":", color="#95A5A6", linewidth=1.5,
            label="MAP (random baseline)")
    ax.set_xlabel("Number of Simultaneous Faults")
    ax.set_ylabel("Score")
    ax.set_ylim(-0.03, 1.05)
    ax.set_xticks(list(x))
    ax.legend(fontsize=9)
    ax.set_title(title, fontsize=11)
    ax.grid(True, alpha=0.3)
    for _, row in map_df.iterrows():
        ax.annotate(f"n={int(row['n_cases'])}", (row["n_faults"], row["map"]),
                    textcoords="offset points", xytext=(3, 5), fontsize=7)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    logger.info("MAP degradation figure saved: %s", output_path)
    return output_path


def plot_metrics_table(
    metrics_df: pd.DataFrame,
    output_path: Path,
    title: str = "RCA Benchmark Metrics",
) -> Path:
    """Render a metrics DataFrame as a matplotlib table PNG."""
    fig, ax = plt.subplots(figsize=(10, max(2, len(metrics_df) * 0.5 + 1)))
    ax.axis("off")
    tbl = ax.table(
        cellText=metrics_df.round(3).values,
        colLabels=metrics_df.columns,
        cellLoc="center",
        loc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1.2, 1.5)
    ax.set_title(title, fontsize=11, pad=20)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    logger.info("Metrics table saved: %s", output_path)
    return output_path
