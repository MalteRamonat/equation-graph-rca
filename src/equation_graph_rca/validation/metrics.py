"""Validation metrics for the RCA benchmark harness.

Adapted from Sim2DBN/src/dbn_evaluator.py (metric helper functions).

Metrics:
  Hit@k     — fraction of test cases where the true fault parameter is
              in the top-k ranked parameters (by explained share).
  MRR       — mean reciprocal rank: 1 / rank of the true parameter.
  Explained share of true parameter — how much of ΔV is explained by the
              ground-truth parameter alone.

Benchmark sweeps:
  Degradation curve   — Hit@k / MRR vs number of simultaneous faults.
  Fault size sweep    — performance vs fault magnitude (tests linearity).
  σ misspecification  — performance when σ is scaled by ×0.5, ×1, ×2.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Per-case metrics
# ---------------------------------------------------------------------------

@dataclass
class CaseResult:
    """Outcome for one test case."""

    test_id: str
    true_params: list[str]
    ranked_params: list[str]        # OMP selection order (1st = most likely)
    delta_P_true: dict[str, float]  # ground-truth ΔP
    delta_P_estimated: dict[str, float]
    total_es: float
    true_param_es: float            # ES when using only the true params
    n_faults: int
    fault_magnitude: float
    sigma_factor: float = 1.0       # σ scaling used (1.0 = nominal)
    identifiable: bool = True
    accept_params: set[str] = field(default_factory=set)
    """Parameters counted as a correct hit for this case = the true params plus
    any parameter collinear/indistinguishable from them (same equivalence class).
    When empty, the metrics fall back to exact matching on ``true_params``.
    This avoids penalising the method for ranking a structurally-equivalent
    sibling (e.g. a symmetric tank's loss coefficient) ahead of the true cause."""
    rankings: dict[str, list[str]] = field(default_factory=dict)
    """Optional alternative full-candidate rankings keyed by method name
    (e.g. "prior", "cosine", "ridge", "random").  When a ranking_key is passed to
    the metric functions, that ranking is scored instead of ``ranked_params``.
    Enables comparing ranking strategies and a chance baseline on the same cases."""
    n_candidates: int = 0           # total number of candidates ranked (for base rates)
    linearity_passed: bool = True   # linearity-guard result (for superposition stratification)


def _accept_set(result: CaseResult) -> set[str]:
    return result.accept_params if result.accept_params else set(result.true_params)


def _ranking(result: CaseResult, ranking_key: str | None) -> list[str]:
    """Ranking list to score: a named alternative, else the default ranked_params."""
    if ranking_key is None:
        return result.ranked_params
    return result.rankings.get(ranking_key, result.ranked_params)


def hit_at_k(result: CaseResult, k: int, ranking_key: str | None = None) -> bool:
    """True if any acceptable (true or equivalent) parameter is in the top-k."""
    top_k = set(_ranking(result, ranking_key)[:k])
    return bool(top_k & _accept_set(result))


def reciprocal_rank(result: CaseResult, ranking_key: str | None = None) -> float:
    """1 / rank of the first acceptable parameter in the ranked list.  0 if absent."""
    accept = _accept_set(result)
    for i, p in enumerate(_ranking(result, ranking_key)):
        if p in accept:
            return 1.0 / (i + 1)
    return 0.0


def _hit(result: CaseResult, k: int, exact: bool, ranking_key: str | None) -> bool:
    target = set(result.true_params) if exact else _accept_set(result)
    return bool(set(_ranking(result, ranking_key)[:k]) & target)


def hit_at_k_curve(
    results: list[CaseResult],
    k_max: int = 10,
    exact: bool = False,
    ranking_key: str | None = None,
) -> pd.DataFrame:
    """Cumulative Hit@k (CMC) curve: how many cases have the true cause in the top-k.

    For each rank k = 1..k_max, count the test cases in which a ground-truth fault
    parameter appears among the top-k ranked parameters.  This is the Cumulative
    Match Characteristic curve, the standard ranking-quality summary for RCA.

    Args:
        results: All benchmark CaseResults.
        k_max: Maximum rank to evaluate.
        exact: If True, require an exact match on the true parameter.  If False
            (default), also credit a collinear/equivalent parameter from the same
            equivalence class (via CaseResult.accept_params).
        ranking_key: Which stored ranking to score (e.g. "cosine"); None = default.

    Returns:
        DataFrame with columns [k, n_hits, n, hit_rate, ci_lo, ci_hi].
    """
    n = len(results)
    rows = []
    for k in range(1, max(1, k_max) + 1):
        n_hits = sum(_hit(r, k, exact, ranking_key) for r in results)
        lo, hi = wilson_ci(n_hits, n)
        rows.append({
            "k": k,
            "n_hits": n_hits,
            "n": n,
            "hit_rate": (n_hits / n) if n else 0.0,
            "ci_lo": lo,
            "ci_hi": hi,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Statistical rigor: confidence intervals + chance baseline
# ---------------------------------------------------------------------------

def wilson_ci(n_hits: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (default 95%).

    More reliable than the normal approximation for small n and extreme rates.

    Args:
        n_hits: Number of successes.
        n: Number of trials.
        z: Standard-normal quantile (1.96 ≈ 95%).

    Returns:
        (low, high) bounds, clamped to [0, 1].
    """
    if n <= 0:
        return (0.0, 0.0)
    p = n_hits / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def random_hit_at_k(n_candidates: int, n_relevant: int, k: int) -> float:
    """Expected Hit@k of a uniformly random ranking.

    Probability that at least one of ``n_relevant`` items is in the top-k of
    ``n_candidates``:  1 − C(P−m, k) / C(P, k).

    Args:
        n_candidates: Total candidates P.
        n_relevant: Number of relevant (true/equivalent) items m.
        k: Cutoff rank.

    Returns:
        Expected hit rate in [0, 1].
    """
    P, m = int(n_candidates), int(n_relevant)
    if P <= 0 or m <= 0:
        return 0.0
    k = min(k, P)
    if m >= P or k >= P:
        return 1.0
    miss = math.comb(P - m, k) / math.comb(P, k) if k <= P - m else 0.0
    return 1.0 - miss


def random_hit_at_k_curve(results: list[CaseResult], k_max: int = 10) -> pd.DataFrame:
    """Average expected random-ranking Hit@k over the case set (chance baseline)."""
    n = len(results)
    rows = []
    for k in range(1, max(1, k_max) + 1):
        vals = [
            random_hit_at_k(r.n_candidates or len(_ranking(r, None)),
                            len(_accept_set(r)), k)
            for r in results
        ]
        rows.append({"k": k, "hit_rate": float(np.mean(vals)) if vals else 0.0, "n": n})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Base-rate-aware multi-fault metrics: Average Precision / MAP, Recall
# ---------------------------------------------------------------------------

def average_precision(ranked: list[str], relevant: set[str]) -> float:
    """Average Precision for a single ranking with binary relevance.

    AP = (1/R) Σ_k [ rank-k is relevant ] · Precision@k,  R = |relevant|.
    For a single relevant item this reduces to the reciprocal rank, so AP/MAP is
    the natural base-rate-aware generalisation of MRR to multiple faults.
    """
    rel = set(relevant)
    if not rel:
        return 0.0
    hits = 0
    sum_prec = 0.0
    for i, p in enumerate(ranked):
        if p in rel:
            hits += 1
            sum_prec += hits / (i + 1)
    return sum_prec / len(rel)


def mean_average_precision(
    results: list[CaseResult],
    ranking_key: str | None = None,
    exact: bool = False,
) -> float:
    """Mean Average Precision over a result set."""
    if not results:
        return 0.0
    aps = []
    for r in results:
        relevant = set(r.true_params) if exact else _accept_set(r)
        aps.append(average_precision(_ranking(r, ranking_key), relevant))
    return float(np.mean(aps))


def recall_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    """Fraction of relevant items that appear in the top-k."""
    rel = set(relevant)
    if not rel:
        return 0.0
    return len(set(ranked[:k]) & rel) / len(rel)


def map_degradation_curve(
    results: list[CaseResult],
    ranking_key: str | None = None,
) -> pd.DataFrame:
    """MAP and Recall@m per fault count, with the random-MAP chance baseline.

    Base-rate-aware replacement for the raw Hit@1 degradation curve, which was
    inflated for multi-fault cases (more faults → higher chance of hitting any).

    Returns:
        DataFrame [n_faults, map, recall_at_m, map_random, n_cases].
    """
    by_count: dict[int, list[CaseResult]] = {}
    for r in results:
        by_count.setdefault(r.n_faults, []).append(r)

    rows = []
    for n_faults in sorted(by_count):
        subset = by_count[n_faults]
        map_val = mean_average_precision(subset, ranking_key)
        rec = float(np.mean([
            recall_at_k(_ranking(r, ranking_key), set(r.true_params), r.n_faults)
            for r in subset
        ]))
        # Random-ranking MAP baseline ≈ prevalence R/P averaged over cases
        map_rand = float(np.mean([
            len(_accept_set(r)) / (r.n_candidates or len(_ranking(r, ranking_key)) or 1)
            for r in subset
        ]))
        rows.append({
            "n_faults": n_faults,
            "map": map_val,
            "recall_at_m": rec,
            "map_random": map_rand,
            "n_cases": len(subset),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Aggregate metrics
# ---------------------------------------------------------------------------

def compute_aggregate_metrics(
    results: list[CaseResult],
    k_values: list[int] | None = None,
    ranking_key: str | None = None,
) -> pd.DataFrame:
    """Compute Hit@k, MRR, MAP, and explained-share statistics over a result set.

    Args:
        results: List of CaseResult from benchmark evaluation.
        k_values: Values of k for Hit@k (default [1, 3, 5]).
        ranking_key: Which stored ranking to score (e.g. "cosine"); None = default.

    Returns:
        DataFrame with one row per metric group (identifiable / non-identifiable / all).
    """
    if k_values is None:
        k_values = [1, 3, 5]

    rows = []
    for subset_label, subset in [
        ("all", results),
        ("identifiable", [r for r in results if r.identifiable]),
        ("non_identifiable", [r for r in results if not r.identifiable]),
    ]:
        if not subset:
            continue
        row: dict[str, float | int | str] = {"subset": subset_label, "n": len(subset)}
        for k in k_values:
            row[f"hit_at_{k}"] = float(np.mean([hit_at_k(r, k, ranking_key) for r in subset]))
        row["mrr"] = float(np.mean([reciprocal_rank(r, ranking_key) for r in subset]))
        row["map"] = mean_average_precision(subset, ranking_key)
        row["mean_total_es"] = float(np.mean([r.total_es for r in subset]))
        row["mean_true_es"] = float(np.mean([r.true_param_es for r in subset]))
        rows.append(row)

    return pd.DataFrame(rows)


def degradation_curve(
    results: list[CaseResult],
    k: int = 1,
) -> pd.DataFrame:
    """Compute Hit@k and MRR per fault count (degradation curve).

    Args:
        results: All benchmark results.
        k: k for Hit@k.

    Returns:
        DataFrame with columns [n_faults, hit_at_k, mrr, n_cases].
    """
    by_count: dict[int, list[CaseResult]] = {}
    for r in results:
        by_count.setdefault(r.n_faults, []).append(r)

    rows = []
    for n_faults in sorted(by_count):
        subset = by_count[n_faults]
        rows.append({
            "n_faults": n_faults,
            f"hit_at_{k}": float(np.mean([hit_at_k(r, k) for r in subset])),
            "mrr": float(np.mean([reciprocal_rank(r) for r in subset])),
            "n_cases": len(subset),
        })
    return pd.DataFrame(rows)


def sigma_robustness_sweep(
    results: list[CaseResult],
    k: int = 1,
) -> pd.DataFrame:
    """Compute Hit@k and MRR per σ scaling factor (robustness sweep).

    Args:
        results: All benchmark results (with different sigma_factor values).
        k: k for Hit@k.

    Returns:
        DataFrame with columns [sigma_factor, hit_at_k, mrr, n_cases].
    """
    by_factor: dict[float, list[CaseResult]] = {}
    for r in results:
        by_factor.setdefault(round(r.sigma_factor, 3), []).append(r)

    rows = []
    for sf in sorted(by_factor):
        subset = by_factor[sf]
        rows.append({
            "sigma_factor": sf,
            f"hit_at_{k}": float(np.mean([hit_at_k(r, k) for r in subset])),
            "mrr": float(np.mean([reciprocal_rank(r) for r in subset])),
            "n_cases": len(subset),
        })
    return pd.DataFrame(rows)
