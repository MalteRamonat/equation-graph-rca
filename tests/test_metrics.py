"""Unit tests for validation metrics: CIs, base-rate baselines, AP/MAP, recall."""
from __future__ import annotations

import math

from equation_graph_rca.validation.metrics import (
    CaseResult, average_precision, mean_average_precision, recall_at_k,
    wilson_ci, random_hit_at_k, hit_at_k_curve, hit_at_k,
)


def _case(true, ranked, **kw):
    return CaseResult(
        test_id=kw.get("test_id", "tc"), true_params=true, ranked_params=ranked,
        delta_P_true={}, delta_P_estimated={}, total_es=0.0, true_param_es=0.0,
        n_faults=len(true), fault_magnitude=0.1,
        accept_params=set(kw.get("accept", true)),
        rankings=kw.get("rankings", {}), n_candidates=kw.get("n_candidates", len(ranked)),
    )


class TestWilsonCI:
    def test_bounds_within_unit_interval(self):
        lo, hi = wilson_ci(5, 10)
        assert 0.0 <= lo < 0.5 < hi <= 1.0

    def test_zero_trials(self):
        assert wilson_ci(0, 0) == (0.0, 0.0)

    def test_all_hits_upper_near_one(self):
        lo, hi = wilson_ci(10, 10)
        assert hi == 1.0 and lo < 1.0

    def test_contains_point_estimate(self):
        lo, hi = wilson_ci(3, 20)
        assert lo <= 3 / 20 <= hi


class TestRandomBaseline:
    def test_known_values(self):
        assert math.isclose(random_hit_at_k(10, 1, 1), 0.1, abs_tol=1e-9)
        assert math.isclose(random_hit_at_k(10, 2, 1), 0.2, abs_tol=1e-9)

    def test_full_coverage(self):
        assert random_hit_at_k(5, 1, 5) == 1.0
        assert random_hit_at_k(5, 5, 1) == 1.0

    def test_brute_force_agreement(self):
        # P=4, m=2, k=2: P(at least one relevant in top-2)
        # complement: both top-2 are irrelevant = C(2,2)/C(4,2) = 1/6 → 5/6
        assert math.isclose(random_hit_at_k(4, 2, 2), 5 / 6, abs_tol=1e-9)


class TestAveragePrecision:
    def test_single_relevant_is_reciprocal_rank(self):
        assert average_precision(["a", "b", "c"], {"b"}) == 0.5
        assert average_precision(["b", "a"], {"b"}) == 1.0

    def test_all_relevant_top(self):
        assert average_precision(["a", "b", "c"], {"a", "b"}) == 1.0

    def test_spread_relevant(self):
        # relevant at ranks 2 and 4, R=2 → (1/2 + 2/4)/2 = 0.5
        assert math.isclose(average_precision(["x", "a", "y", "b"], {"a", "b"}), 0.5)

    def test_empty_relevant(self):
        assert average_precision(["a"], set()) == 0.0


class TestRecallAndMAP:
    def test_recall_at_k(self):
        assert recall_at_k(["a", "c", "b"], {"a", "b"}, 1) == 0.5
        assert recall_at_k(["a", "c", "b"], {"a", "b"}, 3) == 1.0

    def test_map_over_cases(self):
        cases = [_case(["a"], ["a", "b"]), _case(["b"], ["a", "b"])]
        # AP = 1.0 and 0.5 → MAP = 0.75
        assert math.isclose(mean_average_precision(cases), 0.75)

    def test_map_uses_named_ranking(self):
        c = _case(["a"], ["b", "a"], rankings={"cosine": ["a", "b"]})
        assert mean_average_precision([c]) == 0.5             # default ranked_params
        assert mean_average_precision([c], ranking_key="cosine") == 1.0


class TestHitCurveCI:
    def test_curve_has_ci_columns(self):
        cases = [_case(["a"], ["a", "b", "c"]), _case(["b"], ["a", "b", "c"])]
        df = hit_at_k_curve(cases, k_max=3)
        assert {"k", "n_hits", "n", "hit_rate", "ci_lo", "ci_hi"} <= set(df.columns)
        assert (df["ci_lo"] <= df["hit_rate"]).all()
        assert (df["hit_rate"] <= df["ci_hi"]).all()

    def test_equivalence_credit(self):
        # true=a, ranked b first, but b is an accepted equivalent of a
        c = _case(["a"], ["b", "a"], accept={"a", "b"})
        assert hit_at_k(c, 1) is True
