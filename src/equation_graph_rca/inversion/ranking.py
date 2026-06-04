"""Full-candidate diagnostic ranking — decoupled from the sparse OMP selection.

``greedy_omp`` produces a *sparse* active set for **explanation** (what explains
ΔV).  For **evaluation** (Hit@k / MAP) we instead want a complete, deterministic
ordering of *all* candidates, so the true cause is never truncated away by the
OMP stopping rule (flaw B7) and the within-collinear-group order is at least
deterministic (flaw B5).

Two scoring modes are provided so the prior-scale dependence is explicit (flaw B4):

  mode="cosine"        score_p = |⟨ S_p / ‖S_p‖ , ΔV ⟩|     (scale-free / correlation)
  mode="prior_scaled"  score_p = scale_p · |⟨ S_p , ΔV ⟩|   (matches OMP selection)

The cosine mode removes the prior-scale bias (a tiny- or large-nominal parameter
is judged purely on the *shape* alignment of its signature with ΔV), while the
prior-scaled mode reproduces what OMP's greedy step actually optimises.  The
benchmark reports both so the effect of the prior is visible.
"""
from __future__ import annotations

import logging

import numpy as np

from equation_graph_rca.inversion.ridge_solver import RidgeResult
from equation_graph_rca.priors.prior_builder import PriorSpec

logger = logging.getLogger(__name__)

RankingMode = str  # "cosine" | "prior_scaled"


def candidate_scores(
    S_flat: np.ndarray,
    delta_V_flat: np.ndarray,
    param_names: list[str],
    priors: dict[str, PriorSpec],
    mode: RankingMode = "cosine",
) -> np.ndarray:
    """Return a per-parameter alignment score with the deviation (higher = better).

    Args:
        S_flat: Shape (n_rows, P) — flattened sensitivity matrix.
        delta_V_flat: Shape (n_rows,) — flattened deviation.
        param_names: Length-P parameter names (aligned with S_flat columns).
        priors: Prior specs (for the prior-scaled mode).
        mode: "cosine" (scale-free) or "prior_scaled".

    Returns:
        Length-P array of non-negative scores.
    """
    S = np.asarray(S_flat, dtype=float)
    dV = np.asarray(delta_V_flat, dtype=float).ravel()
    raw = np.abs(S.T @ dV)   # |⟨S_p, ΔV⟩|, shape (P,)

    if mode == "cosine":
        norms = np.linalg.norm(S, axis=0)
        norms = np.where(norms > 1e-12, norms, np.inf)   # zero column → score 0
        return raw / norms
    if mode == "prior_scaled":
        scales = np.array([priors[p].scale if p in priors else 1.0 for p in param_names],
                          dtype=float)
        scales = np.where(scales > 1e-12, scales, 0.0)
        return scales * raw
    raise ValueError(f"Unknown ranking mode: {mode!r}")


def rank_all_candidates(
    S_flat: np.ndarray,
    delta_V_flat: np.ndarray,
    param_names: list[str],
    priors: dict[str, PriorSpec],
    mode: RankingMode = "cosine",
) -> list[str]:
    """Rank every candidate by descending alignment score (full, deterministic order).

    Ties are broken by the original parameter order (stable sort).

    Returns:
        Length-P list of parameter names, best first.
    """
    scores = candidate_scores(S_flat, delta_V_flat, param_names, priors, mode)
    order = np.argsort(-scores, kind="stable")
    return [param_names[i] for i in order]


def ridge_ranking(
    ridge_result: RidgeResult,
    priors: dict[str, PriorSpec],
) -> list[str]:
    """Rank candidates by the Ridge baseline's standardized |ΔP_p / scale_p|.

    Standardising by the prior scale makes the magnitudes comparable across
    parameters with different units/scales.

    Args:
        ridge_result: Output of ridge_solve().
        priors: Prior specs (for scale standardisation).

    Returns:
        List of parameter names, largest standardized deviation first.
    """
    items = []
    for p, dP in ridge_result.delta_P.items():
        scale = priors[p].scale if p in priors and priors[p].scale > 1e-12 else 1.0
        items.append((p, abs(dP) / scale))
    items.sort(key=lambda kv: kv[1], reverse=True)
    return [p for p, _ in items]


def collapse_by_equivalence(
    ranking: list[str],
    equivalence_members: dict[str, set[str]],
) -> list[str]:
    """Collapse a ranking so each equivalence class appears once (best-ranked member).

    Prevents a single collinear group from occupying several top-k slots, which
    would otherwise crowd out genuinely distinct causes.

    Args:
        ranking: Full parameter ranking, best first.
        equivalence_members: Map param → set of all members of its equivalence class
            (a singleton set for identifiable params).  See pipeline ``equiv_map``.

    Returns:
        Ranking with later members of an already-seen class removed.
    """
    seen: set[str] = set()
    collapsed: list[str] = []
    for p in ranking:
        if p in seen:
            continue
        collapsed.append(p)
        seen.update(equivalence_members.get(p, {p}))
    return collapsed
