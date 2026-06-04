"""Unit tests for the full-candidate diagnostic ranking (cosine vs prior, ridge, collapse)."""
from __future__ import annotations

import numpy as np

from equation_graph_rca.inversion.ranking import (
    rank_all_candidates, ridge_ranking, collapse_by_equivalence, candidate_scores,
)
from equation_graph_rca.inversion.ridge_solver import RidgeResult
from equation_graph_rca.inversion.explained_share import ExplainedShareResult
from equation_graph_rca.priors.prior_builder import PriorSpec


def _priors(scales: dict[str, float]) -> dict[str, PriorSpec]:
    return {
        n: PriorSpec(name=n, scale=s, sign="±", lower_bound=None, upper_bound=None,
                     param_class="degradation", nominal_value=1.0)
        for n, s in scales.items()
    }


class TestRankingModes:
    def test_cosine_vs_prior_disagree(self):
        # ΔV = [1,1,1,0]; p0 aligns better (cosine) but p1 has a much larger prior scale.
        dV = np.array([1.0, 1.0, 1.0, 0.0])
        S = np.array([
            [1.0, 1.0],   # p0 column = [1,1,1,0], p1 column = [1,1,0,0]
            [1.0, 1.0],
            [1.0, 0.0],
            [0.0, 0.0],
        ])
        names = ["p0", "p1"]
        priors = _priors({"p0": 1.0, "p1": 10.0})

        cosine = rank_all_candidates(S, dV, names, priors, "cosine")
        prior = rank_all_candidates(S, dV, names, priors, "prior_scaled")
        assert cosine[0] == "p0"     # better shape alignment
        assert prior[0] == "p1"      # larger prior scale dominates

    def test_cosine_is_scale_free(self):
        dV = np.array([1.0, 0.0, 0.0])
        S = np.array([[2.0, 0.0], [0.0, 5.0], [0.0, 0.0]])  # p0 aligned, p1 orthogonal
        names = ["p0", "p1"]
        priors = _priors({"p0": 1.0, "p1": 1.0})
        scores = candidate_scores(S, dV, names, priors, "cosine")
        assert scores[0] > scores[1]            # p0 aligned with ΔV
        assert np.isclose(scores[1], 0.0)        # p1 orthogonal → zero

    def test_full_ranking_covers_all_candidates(self):
        rng = np.random.default_rng(0)
        S = rng.normal(size=(20, 6))
        dV = rng.normal(size=20)
        names = [f"p{i}" for i in range(6)]
        ranking = rank_all_candidates(S, dV, names, _priors({n: 1.0 for n in names}), "cosine")
        assert sorted(ranking) == sorted(names)   # every candidate present


class TestRidgeRanking:
    def test_standardized_by_scale(self):
        es = ExplainedShareResult(0.0, [], [], [], {}, 0.0, 0.0)
        ridge = RidgeResult(delta_P={"a": 0.1, "b": 1.0}, es=es, residual=np.zeros(1))
        priors = _priors({"a": 0.01, "b": 1.0})   # a standardized = 10, b = 1
        assert ridge_ranking(ridge, priors) == ["a", "b"]


class TestCollapse:
    def test_collinear_members_collapsed(self):
        ranking = ["a", "b", "c"]
        equiv = {"a": {"a", "b"}, "b": {"a", "b"}, "c": {"c"}}
        assert collapse_by_equivalence(ranking, equiv) == ["a", "c"]
