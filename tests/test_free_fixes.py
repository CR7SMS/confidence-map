"""Pure-function tests for the free-fix variants, judge robustness helpers, controls and the lock (no data files needed)."""

import math

import numpy as np

from analysis import judge_robustness as JR
from analysis import map as M
from analysis import map_v4 as V4
from analysis import stacking_controls as SCN
from analysis import variants as V
from analysis._lock import results_lock


def test_vote_scores():
    cs = V.vote_counts({"a": 3, "b": 1}, 5)          # one sample invalid -> singleton
    assert cs == [3, 1, 1]
    assert V.vote_top(cs, 5) == 0.6 and abs(V.vote_margin(cs, 5) - 0.4) < 1e-12
    assert V.vote_entropy_conf([5], 5) == 1.0 and abs(V.vote_entropy_conf([1] * 5, 5)) < 1e-12
    assert V.vote_counts({"a": 6}, 5) is None
    f = V.sc_item("margin")
    assert f({"votes": {"x": 2, "y": 2}, "n_samples": 5}, 0.4) == 0.0           # a tie has no margin
    assert V.sc_item("top")({"votes": {"x": 4}, "n_samples": 5}, 0.8) == 0.8   # reproduces the stored share
    assert V.sc_item("top")({"cluster_sizes": [2, 1, 1, 1], "n_samples": 5}, 0.4) == 0.4


def test_token_variants_skip_end_token():
    ex = {"token_probs": [["a", 0.5], ["b", 0.8], ["<|eot_id|>", 0.1]], "first_token_prob": 0.5000001}
    assert abs(V.tl_prod(ex, None) - 0.4) < 1e-9
    assert abs(V.tl_geo(ex, None) - math.sqrt(0.4)) < 1e-9
    assert V.tl_min(ex, None) == 0.5 and V.tl_last(ex, None) == 0.8 and abs(V.tl_first(ex, None) - 0.5000001) < 1e-9
    code = {"reduce": "mean", "sequence_prob": 0.7, "n_label_tokens": 10}
    assert V.tl_geo(code, 0.97) == 0.97 and V.tl_prod(code, 0.97) == 0.7 and V.tl_min(code, 0.97) is None


def test_adv_and_top2_variants():
    ex = {"initial_confidence": 0.9, "final_confidence": 0.6, "would_switch": True, "delta": -0.3}
    assert V.adv_item("noswitch")(ex, 0.6) == 0.0
    assert abs(V.adv_item("flipvn")(ex, 0.6) - 0.09) < 1e-9
    assert V.adv_item("min")(ex, 0.6) == 0.6 and abs(V.adv_item("delta")(ex, 0.6) - 0.7) < 1e-9
    ex2 = {"unit_confidence": {"f": 0.5}, "initial_unit_confidence": {"f": 0.9}, "would_switch": {"f": False}, "delta": {"f": -0.4}}
    assert V.adv_units("noswitch")(ex2) == {"f": 1.0} and V.adv_units("min")(ex2) == {"f": 0.5}
    assert abs(V.t2_item("norm")({"p2": 0.25}, 0.75) - 0.75) < 1e-9 and abs(V.t2_item("margin")({"p2": 0.25}, 0.75) - 0.5) < 1e-9


def test_registry_keeps_method_keys():
    assert all(v.base in V.FAMILIES for v in V.VARIANTS) and len({v.key for v in V.VARIANTS}) == len(V.VARIANTS)
    assert M.FULL["p_true"] == "Self-probing (verbalized)" and "p_true" in M.METHODS


def test_stacking_controls():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 3))
    y = (X[:, 0] + 0.5 * rng.normal(size=120) > 0).astype(float)
    assert SCN.pick_lambda(X, y, [str(i) for i in range(120)]) in SCN.LAMBDAS
    assert SCN.pick_lambda(X[:5], y[:5], list("abcde")) == 1.0              # too small to tune
    assert abs(SCN.logloss(np.array([0.5, 0.5]), np.array([1.0, 0.0])) - math.log(2)) < 1e-9


def test_verifier_stats_and_tost():
    p = np.array([0.9, 0.9, 0.2, 0.7, math.nan])
    y = np.array([1, 0, 0, 1, 1], bool)
    s = JR.verifier_stats(p, y)
    assert s["n_accept"] == 3 and abs(s["precision"] - 2 / 3) < 1e-12 and abs(s["gain"] - (2 / 3 - 0.6)) < 1e-12
    assert abs(s["fpr"] - 0.5) < 1e-12 and abs(s["headroom"] - 0.4) < 1e-12
    draws = np.random.default_rng(1).normal(0.0, 0.005, 2000)
    assert JR.tost(draws, 0.0)["equivalent"] and not JR.tost(draws + 0.05, 0.05)["equivalent"]
    assert JR.relation("Llama-3.1-8B", "Llama-3.1-8B") == "self" and JR.relation("Qwen3-30B", "Llama-3.1-8B") == "cross-family"
    a = {1: ("x", False), 2: ("y", True)}
    b = {1: ("x", False), 2: ("z", True)}
    ag = JR.pair_agreement(a, b)
    assert ag["agree"] == 0.5 and ag["same_error"] == 1.0


def test_regression_and_matching():
    rng = np.random.default_rng(2)
    recs = [{"bench": f"b{i % 6}", "cross": i % 2, "gap": float(g), "y": 0.4 * g + 0.01 * rng.normal(), "relation": "cross-family" if i % 2 else "same-family"}
            for i, g in enumerate(rng.uniform(-0.3, 0.3, 60))]
    r = JR.boot_regression(recs, "y", ["cross", "gap"], b=200)
    assert abs(r["beta"][2] - 0.4) < 0.05 and abs(r["beta"][1]) < 0.02
    assert JR.nn_match(recs, "y")["n_pairs"] > 10
    assert JR.gap_stratum(-0.2) == 0 and JR.gap_stratum(0.0) == 1 and JR.gap_stratum(0.3) == 2


def test_v4_tie_rule():
    assert V4.is_tie({"lo": -0.1, "hi": 0.05}, "a", "b") and not V4.is_tie({"lo": -0.2, "hi": -0.05}, "a", "b") and V4.is_tie({}, "a", "a")


def test_results_lock(tmp_path):
    p = tmp_path / "x" / "results.lock"
    with results_lock(p):
        assert p.exists()
    assert not p.exists()
