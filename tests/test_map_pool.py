"""Row-level pooled gate (analysis.map_pool), VC cross-fit re-mapping (analysis.calibration) and the power
formula (analysis.power) on small synthetic data."""

import math

import numpy as np

from analysis import calibration as CAL
from analysis import map_pool as PL
from analysis import power as PW

MS = ["ref", "good", "bad", "cheap_ok", "rare"]


def _synth(c=6, b=1500, het=0.0, gaps=None, noise=0.02, seed=0, missing=()):
    """P (C, M), D (C, M, B): method m in cell c has true value base_c + gap_m + het-shift; draws add item noise that is
    SHARED between methods of a cell (paired) plus a small method-specific part."""
    gaps = gaps or {"ref": 0.0, "good": -0.005, "bad": -0.08, "cheap_ok": -0.01, "rare": 0.0}
    rng = np.random.default_rng(seed)
    P = np.full((c, len(MS)), np.nan)
    D = np.full((c, len(MS), b), np.nan)
    for i in range(c):
        base = 0.7 + rng.normal(0, 0.03)
        shift = rng.normal(0, het)                                  # cell-specific true gap deviation
        shared = rng.normal(0, noise, b)
        for j, m in enumerate(MS):
            if (i, m) in missing:
                continue
            v = base + gaps[m] + (shift if m != "ref" else 0.0)
            P[i, j] = v
            D[i, j] = v + shared + rng.normal(0, noise / 4, b)
    return P, D


COST = np.tile(np.array([5.0, 4.0, 1.0, 0.5, 0.1]), (6, 1))


def test_reference_is_fixed_best_pooled_mean_and_has_zero_diff():
    P, D = _synth()
    res = PL.pooled_vs_reference(P, D, COST, MS, run_min=0.5)
    # 'rare' ties ref in value but is run in all cells here, so ties are broken by cost: rare is cheaper
    assert res["ref"] in ("ref", "rare")
    r = res["ref"]
    assert res["stats"][r]["d"] == 0 and res["stats"][r]["lo"] == 0 == res["stats"][r]["hi"]
    # forcing the reference works and keeps a negative difference for a worse method
    res2 = PL.pooled_vs_reference(P, D, COST, MS, ref="ref")
    assert res2["ref"] == "ref" and res2["stats"]["bad"]["d"] < -0.07


def test_ci_brackets_true_pooled_difference_and_ni_decisions():
    P, D = _synth()
    res = PL.pooled_vs_reference(P, D, COST, MS, ref="ref")
    s = res["stats"]
    assert s["bad"]["hi"] < -0.05                       # clearly worse: CI excludes 0 and the margin
    assert abs(s["bad"]["d"] - (-0.08)) < 0.01
    assert s["good"]["lo"] < s["good"]["d"] < s["good"]["hi"]
    assert PL.is_ni(s["good"], "ref", "good", 0.02) and not PL.is_ni(s["bad"], "ref", "bad", 0.02)
    assert PL.is_ni(s["bad"], "ref", "bad", 0.2)         # a loose margin lets it in
    assert PL.is_ni(s["ref"], "ref", "ref", 0.0)         # the reference always is


def test_between_cell_heterogeneity_widens_the_ci():
    # same within-cell noise; only the cell-to-cell spread of the gap differs
    width = lambda het: (lambda r: r["stats"]["good"]["hi"] - r["stats"]["good"]["lo"])(  # noqa: E731
        PL.pooled_vs_reference(*_synth(het=het, seed=3)[:2], COST, MS, ref="ref"))
    assert width(0.06) > 2.0 * width(0.0)


def test_cell_resampling_is_stochastic_over_cells_not_just_items():
    # items give almost no noise, cells differ a lot: the pooled CI must still be wide
    P, D = _synth(noise=1e-4, het=0.05, seed=5)
    res = PL.pooled_vs_reference(P, D, COST, MS, ref="ref")
    assert res["stats"]["good"]["hi"] - res["stats"]["good"]["lo"] > 0.02


def test_recommendation_is_cheapest_noninferior_and_budget_is_reference():
    P, D = _synth()
    res = PL.pooled_vs_reference(P, D, COST, MS, ref="ref")
    r = PL.recommend_pooled(res, 0.02)
    assert r["budget"] == "ref"
    assert r["recommended"] == "rare"                    # cheapest ($0.1) and non-inferior (same value as ref)
    assert "bad" not in r["ni"] and {"ref", "good", "cheap_ok"} <= set(r["ni"])
    # without the cheap 'rare', the next cheapest non-inferior wins; 'bad' (cheaper) stays out
    res2 = PL.pooled_vs_reference(P, D, COST, MS, allowed=[m != "rare" for m in MS], ref="ref")
    assert PL.recommend_pooled(res2, 0.02)["recommended"] == "cheap_ok"
    # tight margin removes the slightly-worse methods; the reference is then the only one left
    assert PL.recommend_pooled(res2, 0.0001)["recommended"] == "ref"
    assert PL.recommend_pooled(None, 0.02)["recommended"] is None


def test_run_min_missing_cells_and_allowed_branch():
    P, D = _synth(missing={(i, "rare") for i in range(4)} | {(0, "good")})
    res = PL.pooled_vs_reference(P, D, COST, MS)
    assert "rare" not in res["stats"]                    # run in 2 of 6 cells < half
    assert res["stats"]["good"]["n_run"] == 5 and res["stats"]["good"]["n_both"] == 5
    nolp = PL.pooled_vs_reference(P, D, COST, MS, allowed=[m not in ("ref", "good") for m in MS])
    assert nolp["ref"] != "ref" and "good" not in nolp["stats"]


def test_tl_comparison_reported_when_eligible():
    P, D = _synth()
    res = PL.pooled_vs_reference(P, D, COST, MS, ref="ref", tl="bad")
    assert res["tl"] == "bad" and res["stats"]["ref"]["dtl"] > 0.07 and res["stats"]["bad"]["dtl"] == 0


def test_deterministic():
    P, D = _synth()
    a = PL.pooled_vs_reference(P, D, COST, MS, ref="ref")
    b = PL.pooled_vs_reference(P, D, COST, MS, ref="ref")
    assert a["stats"]["bad"]["lo"] == b["stats"]["bad"]["lo"]


# --------------------------------------------------------------------------- VC cross-fit

def _vc_units(n=400, seed=0):
    """Levels 0.9/0.6/0.3 stated, true accuracy 0.62/0.5/0.2 (overconfident); items are the clusters."""
    rng = np.random.default_rng(seed)
    lv = rng.choice([0.9, 0.6, 0.3], n, p=[0.5, 0.3, 0.2])
    acc = {0.9: 0.62, 0.6: 0.5, 0.3: 0.2}
    y = np.array([rng.random() < acc[v] for v in lv])
    return [(f"i{i}", "", float(lv[i]), bool(y[i])) for i in range(n)]


def test_crossfit_lowers_ece_keeps_order_and_auroc():
    us = _vc_units()
    c = np.array([u[2] for u in us])
    y = np.array([u[3] for u in us], float)
    z = CAL.crossfit_level_map(c, y, [u[0] for u in us], seed=1)
    assert CAL.ece(z, y) < 0.5 * CAL.ece(c, y)
    # monotone: a higher stated level never gets a lower mapped value within a fold's map
    for a, b in [(0.3, 0.6), (0.6, 0.9)]:
        assert z[c == a].mean() <= z[c == b].mean() + 1e-9
    assert abs(CAL.auroc(z, y) - CAL.auroc(c, y)) < 0.03
    r = CAL.vc_remap_stats(us, repeats=5)
    assert r["ece"] < CAL.ece(c, y) and abs(r["auroc"] - CAL.auroc(c, y)) < 0.03


def test_crossfit_never_uses_own_fold_and_keeps_nan():
    # a mapping learned from the other fold only: make fold A all-correct, fold B all-wrong at the same level;
    # in-sample fitting would map to ~1 / ~0, cross-fitting maps each fold by the OTHER fold's rate
    n = 200
    cl = [f"c{i}" for i in range(n)]
    rng = np.random.default_rng(3)
    ids = np.array(sorted(set(cl)))
    fold = dict(zip(ids.tolist(), (np.random.default_rng(0).permutation(ids.size) % 2).tolist()))
    y = np.array([fold[c] == 0 for c in cl], float)              # fold 0 correct, fold 1 wrong
    conf = np.full(n, 0.6)
    conf[::17] = np.nan
    z = CAL.crossfit_level_map(conf, y, cl, seed=0, shrink=0.0)
    ok = ~np.isnan(conf)
    f = np.array([fold[c] for c in cl])
    assert np.allclose(z[ok & (f == 0)], 0.0) and np.allclose(z[ok & (f == 1)], 1.0)   # opposite fold's accuracy
    assert np.isnan(z[~ok]).all()
    _ = rng


def test_pav_monotone_and_level_map_shrinks_toward_original():
    assert np.all(np.diff(CAL._pav(np.array([0.5, 0.3, 0.9, 0.8, 1.0]), np.ones(5))) >= -1e-12)
    c = np.array([0.9] * 10)
    y = np.zeros(10)
    mp = CAL.fit_level_map(c, y, shrink=10.0)
    assert abs(mp[0.9] - 0.45) < 1e-9                        # (0 + 10*0.9) / (10 + 10)


def test_ece_matches_uncertainty_module():
    from analysis import uncertainty as U
    rng = np.random.default_rng(2)
    c = rng.random(300)
    y = rng.random(300) < c
    assert abs(CAL.ece(c, y) - U.point_metrics(list(c), list(y))["ece"]) < 1e-9


# --------------------------------------------------------------------------- power formula

def test_pooled_se_floor_and_scaling():
    d = np.array([0.0, 0.05, -0.05, 0.1, -0.1, 0.02])
    se = np.full(6, 0.03)
    n0 = np.full(6, 200.0)
    s200, s1000, s_inf = (PW.se_pooled(d, se, n0, n) for n in (200, 1000, 1e9))
    assert s200 > s1000 > s_inf > 0
    tau2 = max(0.0, np.var(d, ddof=1) - 0.03 ** 2)
    assert abs(s_inf - math.sqrt(tau2 / 6)) < 1e-6          # the heterogeneity floor
    # no heterogeneity: pure 1/sqrt(n) and 1/sqrt(C)
    d0 = np.full(6, 0.02)
    assert abs(PW.se_pooled(d0, se, n0, 1000) - 0.03 * math.sqrt(0.2) / math.sqrt(6)) < 1e-9
    assert abs(PW.MDE_FACTOR - 2.80) < 0.01
    assert np.allclose(PW.se_cell(se, n0, 1000), 0.03 * math.sqrt(0.2))
