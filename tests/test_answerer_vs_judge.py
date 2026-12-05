"""analysis.answerer_vs_judge: pure helpers (cost split, Pareto front, groups) and the paired pooled comparison on synthetic units."""

import numpy as np

from analysis import answerer_vs_judge as AV
from harness import metrics as HM


def test_split_cost_rules():
    assert AV.split_cost("llm_judge_by_llama70b", 0.09, 1.0, 0.01) == (0.01, 0.09)      # re-uses the answer call
    assert AV.split_cost("token_logprobs", 0.06, 0.0, 0.07) == (0.06, 0.0)              # confidence is a by-product
    a, c = AV.split_cost("self_consistency", 0.30, 0.0, 0.07)
    assert a == 0.07 and abs(c - 0.23) < 1e-12
    assert AV.split_cost("self_consistency", 0.05, 0.0, 0.07) == (0.07, 0.0)            # never negative


def test_pareto_front():
    pts = [(1.0, 0.2), (2.0, 0.5), (3.0, 0.4), (0.5, 0.1), (2.0, 0.5)]
    assert AV.pareto_front(pts) == [3, 0, 1, 4] or AV.pareto_front(pts) == [3, 0, 1]
    assert 2 not in AV.pareto_front(pts)       # dominated by (2.0, 0.5)


def test_groups():
    assert AV.group_of("banking77") == "short" and AV.group_of("rewardbench-flip") == "short"
    assert AV.group_of("humanevalplus") == "long" and AV.group_of("when2call") == "long" and AV.group_of("bfcl_mt") == "long"
    assert AV.in_group("sroie", "all") and not AV.in_group("sroie", "long")


def _units(n, acc, quality, seed):
    rng = np.random.default_rng(seed)
    y = rng.random(n) < acc
    conf = np.clip(0.5 + quality * (y - 0.5) + rng.normal(0, 0.15, n), 0.01, 0.99)
    return [(f"i{i}", "", float(conf[i]), bool(y[i])) for i in range(n)]


def test_point_stats_matches_harness_coverage():
    u = _units(300, 0.8, 0.8, 1)
    conf, y = [x[2] for x in u], [x[3] for x in u]
    p = AV.point_stats(conf, y)
    curve = HM.risk_coverage_curve(conf, y)
    ref = HM.coverage_at_precision(curve, 0.95)["coverage"]
    assert abs(p["cov95"] - ref) < 1e-9
    assert abs(p["acc"] - np.mean(y)) < 1e-9


def test_paired_pooled_comparison_detects_better_system():
    cells = []
    for t in range(3):
        # B: accurate and well ranked; A: much less accurate -> A - B coverage clearly negative
        us = {"B": _units(300, 0.92, 0.9, 10 + t), "A": _units(300, 0.55, 0.9, 20 + t)}
        us["A"] = [(b[0], "", a[2], a[3]) for a, b in zip(us["A"], us["B"])]      # same item ids
        dr = AV.paired_draws(us, 7 + t, b=500)
        pts = {s: AV.point_stats([x[2] for x in u], [x[3] for x in u]) for s, u in us.items()}
        cells.append({"draws": dr, "points": pts})
    r = AV.pooled_pair(cells, "cov95", "A", "B", 3)
    assert r["n"] == 3 and r["d"] < 0 and r["hi"] < 0
    assert abs(r["d"] - (r["val"] - r["ref"])) < 1e-9
    # a system absent from every cell -> None
    assert AV.pooled_pair(cells, "cov95", "Z", "B", 3) is None
