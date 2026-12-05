"""Top-tier gate and recommendation rule of analysis.map on small synthetic data."""

import numpy as np

from analysis import map as MP


def _draws(center, sd, b=2000, seed=0, shared=None):
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, sd, b) if shared is None else shared
    return center + noise


def test_gate_clear_loser_and_tie():
    rng = np.random.default_rng(1)
    shared = rng.normal(0, 0.02, 2000)           # same resampled items -> common noise
    pts = {"A": 0.80, "B": 0.79, "C": 0.50}
    drs = {"A": 0.80 + shared, "B": 0.79 + shared + rng.normal(0, 0.01, 2000), "C": 0.50 + shared}
    g = MP.top_tier_gate(pts, drs)
    assert g["A"]["best"] and g["A"]["in_top"]
    assert g["B"]["in_top"] and g["B"]["ci_includes_0"]       # within noise
    assert not g["C"]["in_top"] and g["C"]["p_holm"] < 0.05   # clearly worse
    assert g["C"]["lo"] > 0                                    # CI of best - C excludes 0


def test_gate_pairing_matters():
    # a tiny but perfectly paired difference is significant; the same gap with independent noise is not
    rng = np.random.default_rng(2)
    shared = rng.normal(0, 0.05, 2000)
    paired = MP.top_tier_gate({"A": 0.60, "B": 0.58}, {"A": 0.60 + shared, "B": 0.58 + shared})
    indep = MP.top_tier_gate({"A": 0.60, "B": 0.58}, {"A": 0.60 + shared, "B": 0.58 + rng.normal(0, 0.05, 2000)})
    assert not paired["B"]["in_top"]
    assert indep["B"]["in_top"]


def test_gate_holm_is_stricter_than_uncorrected():
    rng = np.random.default_rng(3)
    shared = rng.normal(0, 0.02, 2000)
    # many methods borderline-worse than the best: Holm p >= raw p
    pts = {"best": 0.70}
    drs = {"best": 0.70 + shared}
    for i in range(8):
        pts[f"m{i}"] = 0.665
        drs[f"m{i}"] = 0.665 + shared + rng.normal(0, 0.012, 2000)
    g = MP.top_tier_gate(pts, drs)
    for i in range(8):
        assert g[f"m{i}"]["p_holm"] >= g[f"m{i}"]["p_raw"] - 1e-12


def test_gate_tie_break_by_cost_and_undefined_excluded():
    z = np.zeros(500)
    g = MP.top_tier_gate({"cheap": 0.5, "dear": 0.5, "undef": None}, {"cheap": z, "dear": z, "undef": z},
                         costs={"cheap": 1.0, "dear": 9.0})
    assert g["cheap"]["best"] and g["dear"]["in_top"] and "undef" not in g   # exact tie -> both in top tier
    assert g["dear"]["p_raw"] == 1.0


def test_ni_gate_margin_and_best_always_in():
    rng = np.random.default_rng(5)
    shared = rng.normal(0, 0.01, 4000)
    pts = {"A": 0.80, "B": 0.79, "C": 0.70}
    drs = {"A": 0.80 + shared, "B": 0.79 + shared + rng.normal(0, 0.003, 4000), "C": 0.70 + shared}
    g = MP.ni_gate(pts, drs, margin=0.02)
    assert g["A"]["best"] and g["A"]["in_top"]
    assert g["B"]["in_top"]            # 0.01 below, margin 0.02
    assert not g["C"]["in_top"]        # 0.10 below
    assert g["C"]["lb"] < -0.05
    assert MP.ni_gate(pts, drs, margin=0.15)["C"]["in_top"]        # looser margin lets C in
    assert not MP.ni_gate(pts, drs, margin=0.005)["B"]["in_top"]   # tighter margin kicks B out


def test_ni_gate_weak_method_with_wide_ci_fails_where_sig_passes():
    # the failure mode that motivated the gate: big true gap, but noise so wide the difference is "not significant"
    rng = np.random.default_rng(6)
    a = 0.80 + rng.normal(0, 0.12, 4000)
    c = 0.62 + rng.normal(0, 0.12, 4000)      # independent noise -> wide CI of the gap
    pts, drs = {"A": 0.80, "C": 0.62}, {"A": a, "C": c}
    assert MP.top_tier_gate(pts, drs)["C"]["in_top"]               # significance gate: tie
    assert not MP.ni_gate(pts, drs, margin=0.02)["C"]["in_top"]    # non-inferiority: not shown within 0.02


def test_ni_gate_reselects_best_per_resample():
    # 8 equally good methods with independent noise: the fixed point-best is a lucky draw, so differences
    # against it are biased; re-selecting the best in each resample gives a (weakly) lower bound for every method
    rng = np.random.default_rng(7)
    ms = [f"m{i}" for i in range(8)]
    drs = {m: 0.6 + rng.normal(0, 0.03, 4000) for m in ms}
    pts = {m: 0.6 + 0.01 * i for i, m in enumerate(ms)}             # m7 happens to look best
    fixed = MP.ni_lower_bounds(pts, drs, reselect=False)
    resel = MP.ni_lower_bounds(pts, drs, reselect=True)
    for m in ms:
        assert resel[m]["lb"] <= fixed[m]["lb"] + 1e-12
    assert any(resel[m]["lb"] < fixed[m]["lb"] - 1e-3 for m in ms if not resel[m]["best"])
    assert resel["m7"]["best"] and fixed["m7"]["best"]
    # the best method's bound is below 0 once re-selection is on (it is not the max in every resample)
    assert resel["m7"]["lb"] < 0 and MP.ni_gate(pts, drs, 0.001)["m7"]["in_top"]


def test_ni_gate_ignores_undefined_methods_and_nan_draws():
    z = np.zeros(300)
    nan = np.full(300, np.nan)
    g = MP.ni_gate({"a": 0.5, "b": 0.5, "u": None}, {"a": z, "b": z, "u": nan}, 0.02)
    assert set(g) == {"a", "b"} and g["b"]["in_top"] and g["b"]["lb"] == 0.0


def test_low_error_flag_threshold():
    mk = lambda n, acc: {"verbalized_numeric": {"n_units": n, "n_items": n, "accuracy": acc}}  # noqa: E731
    assert MP.cell_difficulty(mk(100, 0.80))["low_err"]            # 20 errors
    assert MP.cell_difficulty(mk(200, 0.855))["n_err"] == 29 and MP.cell_difficulty(mk(200, 0.855))["low_err"]
    d = MP.cell_difficulty(mk(200, 0.85))                          # exactly 30 errors: not flagged
    assert d["n_err"] == 30 and not d["low_err"]
    assert abs(d["err_rate"] - 0.15) < 1e-12


def test_analyse_cell_flags_and_gate_keys_on_synthetic_data():
    rng = np.random.default_rng(8)
    n = 120
    correct = rng.random(n) < 0.9                                   # ~12 errors -> flagged
    good = [(f"i{i}", "", float(0.95 if c else 0.4) + rng.normal(0, .01), bool(c)) for i, c in enumerate(correct)]
    junk = [(f"i{i}", "", float(rng.random()), bool(c)) for i, c in enumerate(correct)]
    lp = {"verbalized_numeric": False, "token_logprobs": True}
    res = MP.analyse_cell({"verbalized_numeric": junk, "token_logprobs": good}, 1, lp, {}, b=300)
    assert res["diff"]["low_err"] and res["diff"]["n_err"] < MP.MIN_ERR
    for k in MP.METRICS:
        assert (k, "all", "sig") in res["gates"] and (k, "nolp", MP.gate_id("ni", k)) in res["gates"]
    ga = res["gates"][("auroc", "all", MP.gate_id("ni", "auroc"))]
    assert ga["token_logprobs"]["in_top"] and not ga["verbalized_numeric"]["in_top"]
    assert set(res["gates"][("auroc", "nolp", "sig")]) == {"verbalized_numeric"}


def test_gap_vs_difficulty_detects_trend():
    x = np.linspace(0.05, 0.6, 24)
    r = MP.gap_vs_difficulty(x, 0.3 * x + np.random.default_rng(0).normal(0, 0.01, 24), b=200)
    assert r["rho"] > 0.9 and r["lo"] > 0.5 and r["gap_high"] > r["gap_low"]


def _recs(table):
    """table: method -> list of (in_top, cost) per cell."""
    return [{"method": m, "in_top": t, "value": 0.5, "cost": c} for m, xs in table.items() for t, c in xs]


def test_rule_cheapest_with_share_and_budget_pick():
    s = MP.summarize_row(_recs({
        "cheap": [(True, 1), (True, 1), (True, 1), (False, 1)],      # 75% -> passes (>=)
        "mid": [(True, 2)] * 4,                                        # 100%
        "dear": [(True, 5)] * 4,
        "bad": [(False, 0.1)] * 4}))
    r = MP.recommend(s, 4)
    assert r["recommended"] == "cheap"                 # cheapest passing; 'bad' is cheaper but fails
    assert r["budget"] in {"mid", "dear"} and r["budget"] == "mid"   # share tie 100% -> same mean value -> cheaper


def test_rule_share_just_below_and_no_safe_default():
    s = MP.summarize_row(_recs({"a": [(True, 1), (True, 1), (False, 1)],        # 67%
                                "b": [(True, 2), (False, 2), (False, 2)]}))
    r = MP.recommend(s, 3)
    assert r["recommended"] is None
    assert r["budget"] == "a"


def test_rule_needs_run_in_half_of_cells_and_not_run_is_not_worse():
    # 'x' is top tier in its only cell (100%) but was run in 1 of 6 cells -> not eligible
    s = MP.summarize_row(_recs({"x": [(True, 0.1)], "y": [(True, 3)] * 4 + [(False, 3)] * 2}))
    r = MP.recommend(s, 6)
    assert "x" not in r["eligible"]
    assert r["recommended"] is None                    # y: 4/6 = 67%
    # y run in 4 of 6 cells (2 not run): share is over cells run -> 100%
    s2 = MP.summarize_row(_recs({"y": [(True, 3)] * 4}))
    assert MP.recommend(s2, 6)["recommended"] == "y"
    assert MP.recommend(s2, 9)["recommended"] is None  # 4 < half of 9


def test_rule_branch_restricts_methods():
    s = MP.summarize_row(_recs({"tl": [(True, 1)] * 4, "vn": [(True, 2)] * 4}))
    assert MP.recommend(s, 4)["recommended"] == "tl"
    assert MP.recommend(s, 4, allowed=["vn"])["recommended"] == "vn"
