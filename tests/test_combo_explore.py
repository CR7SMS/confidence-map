"""EXPLORATORY DC analysis (analysis/combo_explore.py) on synthetic cells. No network, no results/."""

import numpy as np
import pandas as pd

from analysis import combo_explore as X
from analysis import review_checks as R

MODELS = ["gpt-4.1", "claude-sonnet-5-5", "claude-opus-5-5"]


def synth(n=200, seed=0, accs=(0.80, 0.81, 0.70), task="paws"):
    rng = np.random.default_rng(seed)
    gold = rng.integers(0, 2, n)
    c = {}
    idx = pd.Index([str(i) for i in range(n)], name="item_id")
    for m, acc in zip(MODELS, accs):
        correct = rng.random(n) < acc
        ans = np.where(correct, gold, 1 - gold).astype(object)
        conf = np.clip(np.where(correct, 0.8, 0.6) + rng.normal(0, 0.15, n), 0, 1)
        c[(m, X.VN, task)] = pd.DataFrame({"answer": ans, "confidence": conf, "correct": correct}, index=idx)
        if m != "claude-opus-5-5":   # Opus without SJ, as on the original six datasets
            sj = np.clip(np.where(correct, 0.85, 0.5) + rng.normal(0, 0.2, n), 0, 1)
            c[(m, X.SJM, task)] = pd.DataFrame({"answer": ans, "confidence": sj, "correct": correct}, index=idx)
        if m == "gpt-4.1":
            tl = np.clip(conf + rng.normal(0, 0.1, n), 0, 1)
            c[(m, X.TLM, task)] = pd.DataFrame({"answer": ans, "confidence": tl, "correct": correct}, index=idx)
    return c


def test_logistic_recovers_signal():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(500, 2))
    y = rng.random(500) < 1 / (1 + np.exp(-(2 * x[:, 0] - 0.0 * x[:, 1])))
    m = X.fit_logistic(x, y, l2=0.1)
    assert m["beta"][1] > 1.0 and abs(m["beta"][2]) < 0.4
    p = X.predict_logistic(m, x)
    assert p.shape == (500,) and np.all((p > 0) & (p < 1))
    assert R.auroc(p, y) > 0.8


def test_logistic_separable_finite():
    x = np.r_[np.zeros(20), np.ones(20)][:, None]
    y = np.r_[np.zeros(20), np.ones(20)].astype(bool)
    m = X.fit_logistic(x, y)
    assert np.all(np.isfinite(m["beta"]))


def test_flag_lowest_count_ties_nan():
    s = np.array([0.5, 0.5, 0.5, 0.5, 0.9, np.nan, 0.1, 0.9, 0.9, 0.9])
    f = X.flag_lowest(s, 0.3, seed=0)
    assert f.sum() == 3 and f[5] and f[6]          # NaN and the minimum first
    assert f[[0, 1, 2, 3]].sum() == 1              # one of the tied 0.5s
    assert np.array_equal(f, X.flag_lowest(s, 0.3, seed=0))


def test_overlap():
    err = np.array([1, 1, 1, 1, 0, 0], bool)
    f1 = np.array([1, 1, 0, 0, 1, 0], bool)
    f2 = np.array([0, 1, 1, 0, 0, 1], bool)
    o = X.overlap(err, f1, f2, f1 | f2)
    assert o["n_err"] == 4 and o["rec1"] == 0.5 and o["rec2"] == 0.5
    assert np.isclose(o["jacc"], 1 / 3) and o["only_one"] == 0.5 and o["union"] == 0.75 and o["rec12"] == 0.75
    assert np.isnan(X.overlap(np.zeros(3, bool), f1[:3], f2[:3])["jacc"])


def test_by_adjust_dominates_bh():
    p = np.array([0.001, 0.01, 0.02, 0.5, np.nan])
    bh, by = R.bh_adjust(p), X.by_adjust(p)
    c4 = 1 + 1 / 2 + 1 / 3 + 1 / 4
    np.testing.assert_allclose(by[:4], np.minimum(bh[:4] * c4, 1))
    assert np.isnan(by[4])


def test_twoway_weights_structure():
    ds = ["a", "a", "b", "c"]
    mA, mB = ["x", "y", "x", "z"], ["y", "z", "z", "x"]
    W = X.twoway_weights(ds, mA, mB, nb=500, seed=3)
    assert W.shape == (500, 4) and (W >= 0).all()
    # rows 0 and 1 share the dataset: their weight ratio is a ratio of model counts only
    assert np.isclose(W.mean(), W.mean())
    x = np.array([1.0, 2.0, 3.0, 4.0])
    m = X.wmean_draws(x, W)
    ok = ~np.isnan(m)
    assert ok.any() and np.all((m[ok] >= 1) & (m[ok] <= 4))
    np.testing.assert_allclose(X.wmean_draws(x, np.ones((1, 4))), [2.5])


def test_switch_rule():
    dc = np.array([0.1, 0.2, 0.9, 0.3])
    cond = np.array([True, True, True, False])
    yA = np.array([False, True, True, False])
    yB = np.array([True, False, False, True])
    np.testing.assert_array_equal(X.switch_answers(dc, cond, yA, yB, 0.15), [True, True, True, False])
    assert X.choose_tau(dc, cond, yA, yB) == 0.15        # switches item 0 only
    yA2 = np.array([True, True, True, False])
    assert X.choose_tau(dc, cond, yA2, ~yA2) == 0.0        # switching never helps -> never switch


def test_cells_scores_and_records():
    c = synth()
    cells_ = X.build_cells(c, tasks=["paws"], models=MODELS)
    assert len(cells_) == 3
    g = next(cl for cl in cells_ if cl["order"] == ("gpt-4.1", "claude-sonnet-5-5"))
    B, s, valid = X.orient_scores(g, "gpt-4.1")
    pB = np.where(g["ans"]["gpt-4.1"] == g["ans"][B], g["conf"][B], 1 - g["conf"][B])
    np.testing.assert_allclose(s["DC"], (s["SJ"] + pB) / 2)
    np.testing.assert_allclose(s["DC3"], (s["VN"] + s["SJ"] + pB) / 3)
    np.testing.assert_allclose(s["Peer"], (s["VN"] + pB) / 2)
    assert {"VN", "SJ", "TL", "TL+VN"} <= set(s)
    o = next(cl for cl in cells_ if cl["order"] == ("gpt-4.1", "claude-opus-5-5"))
    assert "DC" not in X.orient_scores(o, "claude-opus-5-5")[1]

    df, K, ACC = X.run_records(cells_, n_splits=3, nb=40)
    assert len(df) == 3 * 3 * 2
    assert K["n"].sum() == df["has_dc"].sum()
    assert ACC["DC"].shape == (len(K), 40)
    # summed item draws / n approximate record means of the full-sample AUROC
    d = X.item_draws(K, ACC, np.ones(len(K), bool), "DC", "VN")
    assert abs(np.mean(d) - (df.loc[df.has_dc, "auc_DC"] - df.loc[df.has_dc, "auc_VN"]).mean()) < 0.05
    assert set(df["best_self"]) <= set(X.SELF_KEYS) and set(df["best_alt"]) <= set(X.ALT_KEYS)
    assert df.loc[df.has_dc, "tau"].between(0, 1).all()
    pl = X.Pool(df, K, ACC, ["paws"], nb=40)
    r = pl.delta("VN")
    assert np.isfinite(r["est"]) and r["records"] == int(df["has_dc"].sum())
    T = X.per_cell(df, K, ACC, cells_)
    assert len(T) == K["cell"].nunique() and T["p_VN"].between(0, 1).all()
    C = X.complementarity(cells_)
    assert len(C) >= 2 and C["rec_DC@10"].between(0, 1).all()
