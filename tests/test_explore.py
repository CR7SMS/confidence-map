"""analysis/explore.py: pure helpers and synthetic cells (no network, no results/ reads)."""

import itertools
import math

import numpy as np

from analysis import explore as X
from harness import metrics as M


def test_auroc_matches_harness_and_handles_weights_ties_constant():
    rng = np.random.default_rng(1)
    c = np.round(rng.random(60), 1)            # heavy ties
    y = (rng.random(60) < 0.6).astype(float)
    assert math.isclose(X.auroc(c, y), M.auroc(c, y)[0], abs_tol=1e-12)
    # integer weights == duplicating units
    w = rng.integers(0, 3, 60).astype(float)
    dup_c, dup_y = np.repeat(c, w.astype(int)), np.repeat(y, w.astype(int))
    assert math.isclose(X.auroc(c, y, w), M.auroc(dup_c, dup_y)[0], abs_tol=1e-12)
    assert X.auroc(np.full(5, 0.7), [1, 0, 1, 0, 1]) == 0.5
    assert math.isnan(X.auroc([0.1, 0.2], [1, 1]))
    # batch == row by row
    W = rng.integers(0, 2, (4, 60)).astype(float)
    got = X.auroc_batch(X._sort_info(c, y), W)
    for r in range(4):
        assert math.isclose(got[r], X.auroc(c, y, W[r]), abs_tol=1e-12) or (math.isnan(got[r]))


def test_rank_correlations():
    assert X.kendall_tau_b([1, 2, 3, 4], [1, 2, 3, 4]) == 1.0
    assert X.kendall_tau_b([1, 2, 3, 4], [4, 3, 2, 1]) == -1.0
    assert math.isclose(X.kendall_tau_b([1, 2, 3], [1, 3, 2]), 1 / 3)
    # tau-b with ties: x = [1,1,2], y = [1,2,3]: concordant 2, tied-in-x 1 -> 2 / sqrt(2*3)
    assert math.isclose(X.kendall_tau_b([1, 1, 2], [1, 2, 3]), 2 / math.sqrt(6))
    assert math.isnan(X.kendall_tau_b([1, 1, 1], [1, 2, 3]))
    assert math.isclose(X.spearman([1, 2, 3, 4], [10, 20, 30, 45]), 1.0)


def test_average_precision_coverage_ece():
    assert X.average_precision([0.9, 0.8, 0.1, 0.0], [True, True, False, False]) == 1.0
    assert math.isclose(X.average_precision([0.9, 0.8], [False, True]), 0.5)
    assert math.isclose(X.average_precision([0.5, 0.5], [False, True]), 0.5)   # tied scores enter together
    conf = np.array([0.9, 0.8, 0.7, 0.6])
    y = np.array([1.0, 1.0, 0.0, 1.0])
    curve = M.risk_coverage_curve(list(conf), list(y.astype(bool)))
    for t in (0.95, 0.7):
        assert math.isclose(X.coverage_at_precision(conf, y, t), M.coverage_at_precision(curve, t)["coverage"])
    assert math.isclose(X.ece(conf, y), M.ece(conf, y))


def test_f_sf():
    assert math.isclose(X.f_sf(1.0, 10, 10), 0.5, abs_tol=1e-9)
    # F(1, d2) = t^2(d2): P(F > 4.0) with d2 = 1e6 ~ P(|Z| > 2) = 0.0455
    assert abs(X.f_sf(4.0, 1, 10**6) - 0.0455) < 1e-3


def test_sequential_ss_recovers_balanced_anova():
    rng = np.random.default_rng(0)
    A, B, R = 4, 3, 2
    a_eff, b_eff = rng.normal(size=A), rng.normal(size=B)
    obs = [{"a": i, "b": j, "r": r, "y": a_eff[i] + b_eff[j] + (0.5 if (i == 0 and j == 0) else 0.0)}
           for i in range(A) for j in range(B) for r in range(R)]
    y = np.array([o["y"] for o in obs])
    rows = X.sequential_ss(y, [("a", [o["a"] for o in obs]), ("b", [o["b"] for o in obs]),
                               ("a×b", [(o["a"], o["b"]) for o in obs])])
    d = {r["term"]: r for r in rows}
    assert [d[t]["df"] for t in ("a", "b", "a×b", "residual")] == [3, 2, 6, 12]
    assert math.isclose(sum(r["ss"] for r in rows), float(((y - y.mean()) ** 2).sum()))
    assert d["residual"]["ss"] < 1e-12 and d["a×b"]["ss"] > 0
    # order independence in a balanced design
    rows2 = X.sequential_ss(y, [("b", [o["b"] for o in obs]), ("a", [o["a"] for o in obs])])
    assert math.isclose({r["term"]: r for r in rows2}["a"]["ss"], d["a"]["ss"])
    # noise SS: a pure-noise matrix projected onto a term gives about df * variance
    E = rng.normal(scale=0.1, size=(4000, len(y)))
    rn = X.sequential_ss(y, [("a", [o["a"] for o in obs])], noise=E)
    assert abs(rn[0]["noise_ss"] / (3 * 0.01) - 1) < 0.1


def test_perfect_matchings_and_helpers():
    ms = list(X.perfect_matchings(list("abcdefgh")))
    assert len(ms) == 105 and all(len(m) == 4 for m in ms)
    assert len({frozenset(frozenset(p) for p in m) for m in ms}) == 105
    assert X.jaccard({1, 2}, {2, 3}) == 1 / 3
    rng = np.random.default_rng(0)
    assert set(X.flag_lowest(np.array([0.5, 0.1, 0.9, 0.2]), 2, rng)) == {1, 3}
    picks = X.pick_with_ties(np.array([[0.1, 0.9, 0.2], [np.nan, np.nan, np.nan]]), rng)
    assert picks[0] == 1 and 0 <= picks[1] < 3


def _synthetic_cells(seed=0):
    """Two models × the 8 paired benchmarks + flips, 10 methods. Method quality
    depends on task type only (+ noise), so within-type agreement > across."""
    rng = np.random.default_rng(seed)
    cells = {}
    type_skill = {t: rng.normal(size=len(X.METHODS)) for t in X.TYPES}
    for v in X.VARIANTS:
        if X.TYPE_OF[X.BENCH_OF[v]] == "tool":
            continue
        n = 60
        items = [f"{X.BENCH_OF[v]}-{i}" for i in range(n)]
        for model in ("Llama-8B", "Llama-70B", "Qwen-235B"):
            y = rng.random(n) < 0.7
            per = {}
            for mi, m in enumerate(X.METHODS):
                s = type_skill[X.TYPE_OF[X.BENCH_OF[v]]][mi]
                conf = 1 / (1 + np.exp(-(s * (y - 0.5) * 2 + rng.normal(size=n))))
                per[m] = [(items[i], "", float(conf[i]), bool(y[i])) for i in range(n)]
            cells[(v, model)] = X.make_cell(v, model, per)
    return cells


def test_sections_run_on_synthetic_cells():
    cells = _synthetic_cells()
    boot = X.bootstrap_aurocs(cells, b=30, seed=0)
    k = ("banking77", "Llama-8B")
    assert boot[k].shape == (30, 10)
    md1, r1 = X.section1(cells, boot)
    assert "method×benchmark(type)" in md1 and 0 < r1["share_method"] < 1
    # structure is type-driven: method×type should beat method×benchmark(type) per df
    assert r1["ms_mt"] > r1["ms_mb"]
    md2, r2, pairs = X.section2(cells, boot, b_split=20)
    assert r2["core"]["tau"]["a"] > r2["core"]["tau"]["b"]
    assert {p["cat"] for p in pairs} == {"a", "b", "c", "d"}
    md3, r3, rows = X.section3(cells, b=50)
    assert 100 not in r3                                  # k >= n items is skipped (60 items per cell)
    assert r3[50]["regret_mean"] <= r3[10]["regret_mean"] + 0.02
    assert all(0 <= r["p_ok"] <= 1 for r in rows)
    X.section4(cells, pairs)
    X.section5(cells, n_perm=5)
    X.section6(cells)
    X.section7(cells, stacking_csv=X.Path("does-not-exist.csv"))


def test_label_budget_regret_zero_when_one_method_dominates():
    n = 40
    y = np.array([i % 3 != 0 for i in range(n)])
    good = [(str(i), "", float(y[i]) * 0.5 + 0.25, bool(y[i])) for i in range(n)]       # perfect
    bad = [(str(i), "", 0.5 + 0.001 * i, bool(y[i])) for i in range(n)]               # ~random
    c = X.make_cell("banking77", "Llama-8B", {"verbalized_numeric": good, "token_logprobs": bad})
    res = {r["k"]: r for r in X.label_budget(c, ks=(10, 25), b=200, defaults={"tl": "token_logprobs"})}
    assert res[25]["regret_mean"] < 0.01 and res["tl"]["regret_mean"] > 0.3
    assert res[25]["heldout_pick"] <= res[25]["heldout_tl"]


def test_error_overlap_identical_methods_overlap_fully():
    n = 50
    rng = np.random.default_rng(3)
    y = rng.random(n) < 0.6
    conf = np.where(y, 0.8, 0.2) + rng.normal(scale=0.01, size=n)
    u = [(str(i), "", float(conf[i]), bool(y[i])) for i in range(n)]
    c = X.make_cell("banking77", "Llama-8B", {"verbalized_numeric": u, "p_true": list(u)})
    s = X.error_overlap(c, rng)[("verbalized_numeric", "p_true")]
    assert s["jaccard"] == 1.0 and s["recall_a"] == 1.0 and math.isclose(s["conf_rho"], 1.0)


def test_cell_layout_structured_units():
    per = {"verbalized_numeric": [("r1", "date", 0.9, True), ("r1", "total", math.nan, False), ("r2", "date", 0.1, False)],
           "token_logprobs": [("r1", "date", 0.4, True), ("r2", "total", 0.3, True)]}
    c = X.make_cell("sroie", "Llama-8B", per)
    assert c.conf.shape == (2, 2, 2) and c.slots == ["date", "total"]
    conf, y, ii = c.flat(0)
    assert len(conf) == 2 and list(ii) == [0, 1]           # nan confidence dropped
    assert c.bench == "sroie" and c.ttype == "extraction"
    assert list(itertools.chain(*[c.items])) == ["r1", "r2"]
