"""Unit tests for the cost model, decision rules, folds, calibration and bootstrap.
None of them needs the dataset."""

import numpy as np
import pytest

from fraudcost import config as C
from fraudcost.costs import breakdown, row_cost
from fraudcost.data import make_folds
from fraudcost.policies import (Platt, bayes_flag, best_cost_threshold, best_f1_threshold,
                                elkan_threshold)
from fraudcost.stats import paired_bootstrap


def test_row_cost_hand_example():
    flags = np.array([1, 1, 0, 0])
    y = np.array([1, 0, 1, 0])
    amount = np.array([100, 50, 30, 20])
    np.testing.assert_allclose(row_cost(flags, y, amount), [2.5, 12.5, 30, 0])
    b = breakdown(flags, y, amount)
    assert (b["tp"], b["fp"], b["fn"], b["alerts"]) == (1, 1, 1, 2)
    assert b["total_eur"] == pytest.approx(45.0)


def test_elkan_threshold_is_break_even():
    mean_amount = 122.0
    t = elkan_threshold(mean_amount)
    cost_flag = C.C_REVIEW + (1 - t) * C.C_FRICTION
    cost_pass = t * C.SHARE * mean_amount
    assert cost_flag == pytest.approx(cost_pass)
    assert 0.09 < t < 0.10                                # report: t* about 0.09


def test_amount_rule_flags_large_not_small():
    p = np.array([0.05, 0.05])
    flags = bayes_flag(p, np.array([1000.0, 10.0]))
    assert flags.tolist() == [True, False]


def test_threshold_search_finds_grid_optimum():
    rng = np.random.default_rng(0)
    y = (rng.random(4000) < 0.05).astype(int)
    p = np.clip(0.6 * y + rng.normal(0.15, 0.12, 4000), 0, 1)
    amount = rng.uniform(1, 400, 4000)
    t = best_cost_threshold(p, y, amount)
    brute = [row_cost(p >= g, y, amount).sum() for g in C.THRESHOLD_GRID]
    assert t in C.THRESHOLD_GRID
    assert row_cost(p >= t, y, amount).sum() == pytest.approx(min(brute))
    assert t == C.THRESHOLD_GRID[int(np.argmin(brute))]   # first minimum on ties
    assert best_f1_threshold(p, y) in C.THRESHOLD_GRID


def test_threshold_grid_size():
    # 50 + 95 = 145 values before np.unique; 0.05 occurs in both ranges, so 144 remain.
    assert len(C.THRESHOLD_GRID) == 144
    assert np.all(np.diff(C.THRESHOLD_GRID) > 0)


def test_folds_chronological_disjoint():
    n = C.EXPECTED_ROWS
    folds = make_folds(n)
    total_test = 0
    for f in folds:
        assert f["train"].max() < f["val"].min()
        assert f["val"].max() < f["test"].min()
        assert f["train"].min() == 0
        assert len(np.intersect1d(f["val"], f["test"])) == 0
        total_test += len(f["test"])
    tests = np.concatenate([f["test"] for f in folds])
    assert len(np.unique(tests)) == len(tests)
    assert total_test == C.EXPECTED_TEST_ROWS
    assert [len(f["train"]) for f in folds] == [e[0] for e in C.EXPECTED_FOLDS]


def test_platt_is_monotonic():
    rng = np.random.default_rng(1)
    y = (rng.random(2000) < 0.1).astype(int)
    p = np.clip(0.5 * y + rng.random(2000) * 0.5, 0, 1)
    platt = Platt().fit(p, y)
    grid = np.linspace(0, 1, 201)
    q = platt.transform(grid)
    assert np.all(np.diff(q) >= 0)


def test_bootstrap_identical_policies_is_zero():
    diff = np.zeros(1000)
    window = np.repeat([0, 1, 2, 3], 250)
    r = paired_bootstrap(diff, window)
    assert r == {"observed": 0.0, "ci_low": 0.0, "median": 0.0, "ci_high": 0.0}


# --- further evaluation -------------------------------------------------------------
from fraudcost.policies import elkan_threshold as _elkan  # noqa: E402
from fraudcost.evaluation import (break_even_friction, capacity_flags, grid_costs,  # noqa: E402
                                grid_f1, plateau_threshold)


def test_effectiveness_default_leaves_cost_unchanged_and_scales_caught_fraud():
    flags, y, amount = np.array([1, 1, 0, 0]), np.array([1, 0, 1, 0]), np.array([100, 50, 30, 20])
    np.testing.assert_allclose(row_cost(flags, y, amount, effect=1.0), [2.5, 12.5, 30, 0])
    np.testing.assert_allclose(row_cost(flags, y, amount, effect=0.5), [52.5, 12.5, 30, 0])


def test_elkan_with_effectiveness_is_break_even():
    t = _elkan(122.0, effect=0.5)
    assert C.C_REVIEW + (1 - t) * C.C_FRICTION + t * 0.5 * 122 == pytest.approx(t * 122)


def test_fast_grid_search_matches_slow_search():
    rng = np.random.default_rng(3)
    y = (rng.random(3000) < 0.05).astype(int)
    p = np.round(np.clip(0.5 * y + rng.random(3000) * 0.5, 0, 1), 2)   # many exact grid ties
    amount = rng.uniform(1, 500, 3000)
    slow = np.array([row_cost(p >= t, y, amount).sum() for t in C.THRESHOLD_GRID])
    np.testing.assert_allclose(grid_costs(p, y, amount), slow)
    assert C.THRESHOLD_GRID[np.argmax(grid_f1(p, y))] == best_f1_threshold(p, y)
    w = rng.integers(0, 3, 3000).astype(float)
    slow_w = np.array([(w * row_cost(p >= t, y, amount)).sum() for t in C.THRESHOLD_GRID])
    np.testing.assert_allclose(grid_costs(p, y, amount, w), slow_w)


def test_plateau_threshold_is_inside_near_optimal_region():
    costs = np.full(len(C.THRESHOLD_GRID), 100.0)
    costs[10:20] = 50.0
    t = plateau_threshold(costs)
    assert C.THRESHOLD_GRID[10] <= t <= C.THRESHOLD_GRID[19]


def test_net_benefit_ranking_skips_loss_making_alerts():
    p = np.array([0.9, 0.01, 0.5]); amount = np.array([10.0, 5.0, 1000.0])
    flag = capacity_flags(p, p, amount, k=3, rank="net_benefit")
    # net benefit: 0.9*10-2.5-0.1*10 = 5.5; 0.01*5-2.5-0.99*10 < 0; 0.5*1000-2.5-5 = 492.5
    assert flag.tolist() == [True, False, True]


def test_break_even_friction():
    a = {"missed_eur": 1000.0, "review_eur": 10.0, "fp": 2}
    b = {"missed_eur": 600.0, "review_eur": 30.0, "fp": 12}
    assert break_even_friction(a, b) == pytest.approx((400 - 20) / 10)


def test_amount_rule_never_flags_zero_amount_or_threshold_above_one():
    # t(A) = (c_r + c_f) / (e*lam*A + c_f) >= 1 when A = 0, so nothing is flagged and the
    # product form never divides; with c_f = 0 and A = 0 the rule is still well defined.
    p = np.array([0.0, 0.5, 1.0])
    assert not bayes_flag(p, np.zeros(3)).any()
    assert not bayes_flag(p, np.zeros(3), c_friction=0.0).any()
    # A = 2 EUR at base costs: t = 12.5 / 12 > 1, so even p = 1 is not flagged
    assert not bayes_flag(np.array([1.0]), np.array([2.0])).any()


def test_holm_matches_textbook_example():
    from fraudcost.stats import holm
    adj, rej = holm([0.01, 0.04, 0.03, 0.005], alpha=0.05)
    assert np.allclose(adj, [0.03, 0.06, 0.06, 0.02])
    assert list(rej) == [True, False, False, True]


def test_sign_flip_detects_shift_and_not_symmetry():
    from fraudcost.stats import sign_flip_test
    assert sign_flip_test(np.full(30, 5.0), reps=2000, seed=1) < 0.01
    assert sign_flip_test(np.array([5.0, -5.0] * 15), reps=2000, seed=1) > 0.5


def test_block_bootstrap_sum_is_centred():
    from fraudcost.stats import block_bootstrap
    d = np.ones(600); w = np.repeat([0, 1], 300); t = np.tile(np.arange(300) * 60.0, 2)
    r = block_bootstrap(d, w, t, minutes=10, reps=200, seed=1)
    assert r["ci_low"] == r["ci_high"] == 600
