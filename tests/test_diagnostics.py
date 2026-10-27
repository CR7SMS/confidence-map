"""analysis/diagnostics.py: pure helpers and one synthetic cell (no network, no results/ reads)."""

import math

import numpy as np

from analysis import diagnostics as D


def test_spread_and_entropy():
    s = D.spread_stats([1.0, 1.0, 1.0, 0.9])
    assert s["modal_share"] == 0.75 and s["n_distinct"] == 2
    assert math.isclose(s["entropy"], -(0.75 * math.log2(0.75) + 0.25 * math.log2(0.25)))
    assert D.spread_stats([0.5, 0.5])["entropy"] == 0.0
    assert math.isnan(D.spread_stats([])["modal_share"])


def test_vote_profiles_pool_invalid_and_handle_fields():
    assert D.vote_profile({"a": 5}, 5) == (1, 0.0)
    n, h = D.vote_profile({"a": 3}, 5)  # 2 invalid samples pooled into one answer
    assert n == 2 and math.isclose(h, D.entropy_bits([3, 2]))
    assert D.sc_vote_profiles({"votes": {"a": 4, "b": 1}, "n_samples": 5})[0][0] == 2
    per_field = D.sc_vote_profiles({"votes": {"date": {"x": 5}, "total": {"y": 3, "z": 2}}, "n_samples": 5})
    assert [p[0] for p in per_field] == [1, 2]
    assert D.sc_vote_profiles({"set_votes": {"k": 5}, "n_samples": 5}) == [(1, 0.0)]


def test_concede():
    assert D.is_concede(0.9, True) is True
    assert D.is_concede(0.1, False) is True
    assert D.is_concede(0.9, False) is False
    assert D.is_concede(None, None) is None
    st = D.concede_stats([True, False, False, True, True], [True, True, True, False, False])
    assert math.isclose(st["concede_if_correct"], 1 / 3) and st["concede_if_wrong"] == 1.0
    assert math.isclose(st["concede_selectivity"], 2 / 3) and st["concede_ratio"] > 1


def test_rank_spearman_partial():
    assert list(D.rankdata([10, 20, 20, 5])) == [2.0, 3.5, 3.5, 1.0]
    x = np.arange(10.0)
    assert math.isclose(D.spearman(x, x ** 3), 1.0)
    assert math.isclose(D.spearman(x, -x), -1.0)
    # y depends on x only through z -> partial correlation given z ~ 0
    rng = np.random.default_rng(1)
    z = rng.normal(size=200)
    xx, yy = z + 0.1 * rng.normal(size=200), z + 0.1 * rng.normal(size=200)
    assert D.spearman(xx, yy) > 0.9 and abs(D.partial_spearman(xx, yy, z)) < 0.3
    lo, hi = D.bootstrap_ci(D.spearman, [x, x ** 2], b=200)
    assert lo <= 1.0 <= hi + 1e-9
    assert 0.4 < D.detectable_rho(31) < 0.55


def test_fit_threshold_and_rules():
    diag = [0.1, 0.2, 0.8, 0.9]
    hi = [0.6, 0.6, 0.9, 0.9]  # method HI better when diag is high
    lo = [0.8, 0.8, 0.5, 0.5]
    t = D.fit_threshold(diag, hi, lo)
    assert 0.2 < t < 0.8
    assert D.apply_threshold(0.95, t, "H", "L") == "H" and D.apply_threshold(0.05, t, "H", "L") == "L"
    assert D.fit_threshold([0.1, 0.2], [0.9, 0.9], [0.1, 0.1]) == -math.inf  # always HI


def test_lomo_binary_on_synthetic_cells():
    cells = []
    for m in ["a", "b", "c", "d"]:
        for i, task in enumerate(["t1", "t2", "t3"]):
            u = 0.3 * i + 0.1  # unanimity; TL wins when unanimity is high
            cells.append({"model": m, "task": task, "d1_unanimity": u,
                          "auroc_TL": 0.6 + 0.2 * u, "auroc_SC": 0.8 - 0.2 * u})
    res = D.lomo_binary(cells, "d1_unanimity", "token_logprobs", "self_consistency")
    assert res["rule"]["hit"] == 1.0 and res["rule"]["regret"] == 0.0
    assert res["always TL"]["hit"] < 1.0


def test_cell_diagnostics_item_level():
    runs = {
        "verbalized_numeric": {"run_id": "vn", "accuracy": 0.5, "n": 4, "auroc": 0.75, "unit": "item", "task": "x"},
        "self_consistency": {"run_id": "sc", "accuracy": 0.5, "n": 4, "auroc": None, "auroc_note": "undefined: constant confidence",
                             "unit": "item", "task": "x"},
        "adversarial": {"run_id": "adv", "accuracy": 0.5, "n": 4, "auroc": 0.6, "unit": "item", "task": "x"},
    }
    y = [True, True, False, False]
    preds = {
        "vn": [{"confidence": c, "correct": k, "extra": {}} for c, k in zip([1.0, 1.0, 0.9, 1.0], y)],
        "sc": [{"confidence": 1.0, "correct": k, "extra": {"votes": {"a": 5}, "n_samples": 5}} for k in y],
        "adv": [{"confidence": c, "correct": k, "extra": {"final_confidence": c, "would_switch": s}}
                for c, k, s in zip([0.9, 0.1, 0.0, 0.8], y, [False, False, True, False])],
    }
    d = D.cell_diagnostics(runs, preds)
    assert d["accuracy"] == 0.5 and d["n_errors"] == 2
    assert d["auroc_SC"] == 0.5  # constant confidence -> 0.5
    assert d["d1_unanimity"] == 1.0 and d["d1_mean_distinct"] == 1.0
    assert d["d2_concede_if_correct"] == 0.5 and d["d2_concede_if_wrong"] == 0.5
    assert d["d3_vn_modal_share"] == 0.75
    assert math.isnan(d["auroc_TL"])
