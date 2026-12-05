"""Synthetic-data tests for analysis.paper_tables (run selection, AUROC, agreement score, paired bootstrap)."""

import numpy as np
import pandas as pd

from analysis import paper_tables as P
from analysis import tl_sat_ci


def _rows(run_id, ts, n, task="t", method="verbalized_numeric", model="m"):
    return pd.DataFrame({"run_id": run_id, "task": task, "method": method, "model": model, "timestamp": ts,
                         "item_id": [f"i{k}" for k in range(n)], "answer": "a", "confidence": 0.5, "correct": True,
                         "usage": "{}"})


def test_select_runs_ignores_smoke_and_picks_latest_full_run():
    full_old = _rows("t__vn__m__v1__n1000_seed0", "2026-01-01T00:00:00+00:00", 3)
    full_new = _rows("t__vn__m__v1__n480_seed0", "2026-01-02T00:00:00+00:00", 2)
    smoke = _rows("t__vn__m__v1__n10_seed0", "2026-02-01T00:00:00+00:00", 5)   # newest, must be ignored
    other = _rows("t__vn__m__v1__n1000_seed1", "2026-03-01T00:00:00+00:00", 4)  # other seed, ignored
    dup = _rows("t__vn__m__v1__n480_seed0", "2026-01-02T00:00:00+00:00", 2)    # duplicate item_ids
    sel = P.select_runs(pd.concat([full_old, full_new, smoke, other, dup], ignore_index=True))
    assert set(sel["run_id"]) == {"t__vn__m__v1__n480_seed0"}
    assert len(sel) == 2 and sel["item_id"].is_unique


def test_select_runs_per_task_method_model():
    a = _rows("t__vn__m__v1__n1000_seed0", "2026-01-01T00:00:00+00:00", 2)
    b = _rows("u__vn__m__v1__n1000_seed0", "2026-01-01T00:00:00+00:00", 2, task="u")
    c = _rows("t__vn__x__v1__n1000_seed0", "2026-01-01T00:00:00+00:00", 2, model="x")
    assert P.select_runs(pd.concat([a, b, c], ignore_index=True))["run_id"].nunique() == 3


def _brute(conf, y):
    pos = [c for c, k in zip(conf, y) if k]
    neg = [c for c, k in zip(conf, y) if not k]
    s = sum((p > q) + 0.5 * (p == q) for p in pos for q in neg)
    return s / (len(pos) * len(neg))


def test_auroc_matches_pairwise_definition_with_ties_and_nan():
    rng = np.random.default_rng(1)
    conf = np.round(rng.random(60), 1)
    y = rng.random(60) < 0.6
    assert abs(P.auroc(conf, y) - _brute(conf, y)) < 1e-12
    conf2 = conf.copy(); conf2[:5] = np.nan
    assert abs(P.auroc(conf2, y) - _brute(conf[5:], y[5:])) < 1e-12
    assert P.auroc([0.9, 0.1], [True, True]) != P.auroc([0.9, 0.1], [True, True])  # NaN: one class
    assert P.auroc([0.9, 0.1], [True, False]) == 1.0
    assert P.auroc([0.5, 0.5], [True, False]) == 0.5


def test_weighted_auroc_equals_rank_auroc_and_handles_counts():
    rng = np.random.default_rng(2)
    conf = np.round(rng.random(50), 1)
    y = rng.random(50) < 0.5
    assert abs(P.auroc_weighted(conf, y, np.ones((1, 50)))[0] - P.auroc(conf, y)) < 1e-12
    counts = rng.multinomial(50, np.full(50, 1 / 50), size=1).astype(float)
    idx = np.repeat(np.arange(50), counts[0].astype(int))
    assert abs(P.auroc_weighted(conf, y, counts)[0] - P.auroc(conf[idx], y[idx])) < 1e-12


def test_agree_score():
    a = pd.DataFrame({"answer": ["x", "y", "x", None], "confidence": [0.9, 0.8, 0.7, 0.6],
                      "correct": [True, False, True, False]}, index=["1", "2", "3", "4"])
    b = pd.DataFrame({"answer": ["x", "x", "x", "x"], "confidence": [0.9, 0.8, 0.6, 0.5],
                      "correct": [True, True, True, True]}, index=["1", "2", "3", "5"])
    ag = P.agree_score(a, b)
    assert list(ag.index) == ["1", "2", "3"]                       # inner join on item_id
    assert np.allclose(ag["score"], [0.9, 0.2, 0.6])               # agree -> conf_B ; disagree -> 1 - conf_B
    assert list(ag["agree"]) == [True, False, True]
    assert list(ag["correct"]) == [True, False, True]              # A's correctness


def test_paired_delta_identical_scores_is_zero_and_better_score_is_positive():
    rng = np.random.default_rng(3)
    n = 400
    y = rng.random(n) < 0.7
    good = y + 0.6 * rng.standard_normal(n)
    noise = rng.standard_normal(n)
    pa, pb, d, lo, hi = P.paired_delta(good, y, good, y)
    assert d == 0 and lo == 0 and hi == 0
    pa, pb, d, lo, hi = P.paired_delta(noise, y, good, y)
    assert d > 0.2 and lo > 0 and abs((pb - pa) - d) < 1e-12
    # deterministic given seed 0
    assert P.paired_delta(noise, y, good, y) == (pa, pb, d, lo, hi)
    # missing score in either method drops the item
    s2 = good.copy(); s2[:10] = np.nan
    assert abs(P.paired_delta(noise, y, s2, y)[1] - P.auroc(good[10:], y[10:])) < 1e-12


def test_sign_test_and_permutation_helpers():
    one, two = tl_sat_ci.sign_test_p(17, 20)
    assert abs(one - 1351 / 2 ** 20) < 1e-12 and abs(two - 2 * one) < 1e-12
    # one task with 3 models: P(all 3 pairs discordant) = 1/6 ; two tasks of 2 models: P(both) = 1/4
    assert abs(tl_sat_ci.perm_exact([3], 3) - 1 / 6) < 1e-12
    assert abs(tl_sat_ci.perm_exact([2, 2], 2) - 1 / 4) < 1e-12
