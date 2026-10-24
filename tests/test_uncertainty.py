import math

import numpy as np
import pytest

from analysis import uncertainty as U
from harness import metrics as M


def _data(n=120, seed=1, missing=0):
    rng = np.random.default_rng(seed)
    y = rng.random(n) < 0.7
    conf = np.round(np.clip(0.5 + 0.25 * y + rng.normal(0, 0.2, n), 0, 1), 1)  # coarse -> many ties
    conf = conf.tolist()
    for i in range(missing):
        conf[i * 7] = None
    return conf, y.tolist()


def _ref(conf, y):
    have = [i for i, v in enumerate(conf) if v is not None]
    c, yy = [conf[i] for i in have], [y[i] for i in have]
    curve = M.risk_coverage_curve(conf, y)
    return {"auroc": M.auroc(c, yy)[0], "ece": M.ece(c, yy),
            "cov95": M.coverage_at_precision(curve, 0.95)["coverage"],
            "cov90": M.coverage_at_precision(curve, 0.90)["coverage"]}


@pytest.mark.parametrize("missing", [0, 5])
def test_point_metrics_equal_harness_metrics(missing):
    conf, y = _data(missing=missing)
    p, ref = U.point_metrics(conf, y), _ref(conf, y)
    for k in ref:
        assert math.isclose(p[k], ref[k], abs_tol=1e-12), k


def test_weights_equal_physical_resample():
    conf, y = _data(missing=3)
    rng = np.random.default_rng(5)
    for _ in range(5):
        idx = rng.integers(0, len(y), len(y))
        w = np.bincount(idx, minlength=len(y))[None, :]
        got = U.weighted_metrics(conf, y, w)
        ref = _ref([conf[i] for i in idx], [y[i] for i in idx])
        for k in ref:
            assert math.isclose(got[k][0], ref[k], abs_tol=1e-12), k


def test_undefined_auroc_is_nan():
    w = np.ones((1, 3))
    assert np.isnan(U.weighted_metrics([0.9, 0.8, 0.7], [1, 1, 1], w)["auroc"][0])  # one class
    assert np.isnan(U.weighted_metrics([0.7, 0.7, 0.7], [1, 0, 1], w)["auroc"][0])  # constant
    # the only wrong unit not drawn -> undefined in that draw
    assert np.isnan(U.weighted_metrics([0.9, 0.8, 0.2], [1, 1, 0], np.array([[2, 1, 0]]))["auroc"][0])


def test_bootstrap_reproducible():
    conf, y = _data()
    cl = list(range(len(y)))
    meths = {"a": (cl, conf, y), "b": (cl, [None if c is None else round(1 - c, 1) for c in conf], y)}
    r1, r2 = U.bootstrap_row(meths, b=300, seed=3), U.bootstrap_row(meths, b=300, seed=3)
    assert r1["cells"]["a"]["auroc"] == r2["cells"]["a"]["auroc"]
    assert r1["diffs"] == r2["diffs"] and r1["p_best"] == r2["p_best"]
    r3 = U.bootstrap_row(meths, b=300, seed=4)
    assert r3["cells"]["a"]["auroc"]["lo"] != r1["cells"]["a"]["auroc"]["lo"]
    assert np.array_equal(U.cluster_draws(50, 10, 7), U.cluster_draws(50, 10, 7))


def test_cluster_draws_and_unit_weights():
    k = U.cluster_draws(40, 200, 0)
    assert k.shape == (200, 40) and (k.sum(1) == 40).all()
    clusters = ["r1"] * 4 + ["r2"] * 4 + ["r3"] * 2
    w = U.unit_weights(clusters, ["r1", "r2", "r3"], U.cluster_draws(3, 50, 0))
    # every unit of a cluster carries the same weight, and whole clusters come and go together
    assert (w[:, :4] == w[:, [0]]).all() and (w[:, 4:8] == w[:, [4]]).all() and (w[:, 8:] == w[:, [8]]).all()
    s = U.stratified_draws(["a"] * 5 + ["b"] * 3, 100, 0)
    assert (s[:, :5].sum(1) == 5).all() and (s[:, 5:].sum(1) == 3).all()


def test_clustering_widens_ci_for_duplicated_units():
    # 4 identical copies of each of 60 items: a unit-level bootstrap would pretend
    # n = 240; clustering by item must give the same CI as the 60 items alone
    conf, y = _data(n=60, seed=2)
    items = list(range(60))
    one = U.bootstrap_row({"m": (items, conf, y)}, b=1000, seed=0)["cells"]["m"]["auroc"]
    dup = U.bootstrap_row({"m": ([i for i in items for _ in range(4)], [c for c in conf for _ in range(4)],
                                 [v for v in y for _ in range(4)])}, b=1000, seed=0)["cells"]["m"]["auroc"]
    naive = U.bootstrap_row({"m": (list(range(240)), [c for c in conf for _ in range(4)],
                                   [v for v in y for _ in range(4)])}, b=1000, seed=0)["cells"]["m"]["auroc"]
    assert math.isclose(dup["lo"], one["lo"], abs_tol=1e-9) and math.isclose(dup["hi"], one["hi"], abs_tol=1e-9)
    assert (naive["hi"] - naive["lo"]) < 0.7 * (dup["hi"] - dup["lo"])


def test_bootstrap_row_best_tie_and_common_subset():
    rng = np.random.default_rng(0)
    n = 300
    y = (rng.random(n) < 0.6).tolist()
    good = (np.array(y) * 0.6 + rng.random(n) * 0.4).tolist()      # strong ranker
    noise = rng.random(n).tolist()                                    # chance
    good2 = [g + 1e-3 * r for g, r in zip(good, rng.random(n))]       # same signal: tied
    cl = list(range(n))
    res = U.bootstrap_row({"good": (cl, good, y), "good2": (cl, good2, y), "noise": (cl, noise, y),
                           "part": (cl[:150], good[:150], y[:150])}, b=500, seed=1)
    assert res["best"] in ("good", "good2")
    other = "good2" if res["best"] == "good" else "good"
    assert res["diffs"][other]["tied"] and not res["diffs"]["noise"]["tied"]
    assert res["diffs"]["part"]["on_common_subset"] and res["diffs"]["part"]["n_common_clusters"] == 150
    assert math.isclose(sum(v for v in res["p_best"].values()), 1.0)
    assert res["p_best"]["noise"] == 0.0


# --------------------------------------------------------------------------- DeLong

def _delong_bruteforce(a, b, y):
    """DeLong et al. (1988) directly from the psi kernel, O(m*n)."""
    y = np.asarray(y, bool)
    out = []
    for s in (np.asarray(a, float), np.asarray(b, float)):
        x, z = s[y], s[~y]
        psi = (x[:, None] > z[None, :]) + 0.5 * (x[:, None] == z[None, :])
        out.append((psi.mean(), psi.mean(1), psi.mean(0)))
    (aa, a10, a01), (bb, b10, b01) = out
    s10, s01 = np.cov(np.vstack([a10, b10])), np.cov(np.vstack([a01, b01]))
    s = s10 / y.sum() + s01 / (~y).sum()
    return aa, bb, s[0, 0] + s[1, 1] - 2 * s[0, 1]


def test_delong_paired_matches_bruteforce_and_auroc():
    rng = np.random.default_rng(3)
    y = rng.random(150) < 0.65
    a = np.round(y * 0.4 + rng.random(150), 1)
    b = np.round(y * 0.2 + rng.random(150), 1)
    r = U.delong_paired(a, b, y)
    aa, bb, var = _delong_bruteforce(a, b, y)
    assert math.isclose(r["auc_a"], aa) and math.isclose(r["auc_b"], bb)
    assert math.isclose(r["auc_a"], M.auroc(a, y)[0]) and math.isclose(r["auc_b"], M.auroc(b, y)[0])
    assert math.isclose(r["se"] ** 2, var, rel_tol=1e-10)
    assert math.isclose(r["p"], math.erfc(abs(r["z"]) / math.sqrt(2)))


def test_delong_identical_scores_and_known_separation():
    y = [1, 1, 1, 0, 0, 0]
    r = U.delong_paired([0.9, 0.8, 0.7, 0.3, 0.2, 0.1], [0.9, 0.8, 0.7, 0.3, 0.2, 0.1], y)
    assert r["diff"] == 0 and r["p"] == 1.0
    # hand example: a separates perfectly (AUC 1), b gets 6 of 9 pairs right (AUC 2/3)
    r = U.delong_paired([0.9, 0.8, 0.7, 0.3, 0.2, 0.1], [0.9, 0.2, 0.7, 0.3, 0.8, 0.1], y)
    assert math.isclose(r["auc_a"], 1.0) and math.isclose(r["auc_b"], 6 / 9)


def test_delong_clustered_agrees_with_paired_on_singletons():
    rng = np.random.default_rng(4)
    n = 400
    y = rng.random(n) < 0.7
    a, b = y * 0.5 + rng.random(n), y * 0.3 + rng.random(n)
    cl = list(range(n))
    p = U.delong_paired(a, b, y)
    c = U.delong_clustered((cl, a.tolist(), y.tolist()), (cl, b.tolist(), y.tolist()))
    assert math.isclose(p["diff"], c["diff"], abs_tol=1e-12)
    assert math.isclose(p["se"], c["se"], rel_tol=0.02)
    assert U.delong_test((cl, a.tolist(), y.tolist()), (cl, b.tolist(), y.tolist()))["test"] == "DeLong (paired)"


def test_delong_se_close_to_bootstrap_and_null_calibrated():
    rng = np.random.default_rng(6)
    n = 300
    y = (rng.random(n) < 0.7).tolist()
    a = (np.array(y) * 0.4 + rng.random(n)).tolist()
    b = (np.array(y) * 0.4 + rng.random(n)).tolist()
    cl = list(range(n))
    d = U.delong_test((cl, a, y), (cl, b, y))
    k = U.cluster_draws(n, 2000, 0)
    da = U.weighted_metrics(a, y, k)["auroc"] - U.weighted_metrics(b, y, k)["auroc"]
    assert math.isclose(d["se"], np.std(da), rel_tol=0.15)
    # under H0 (same signal), p < 0.05 about 5% of the time
    rej = 0
    for s in range(200):
        r = np.random.default_rng(100 + s)
        yy = r.random(200) < 0.7
        rej += U.delong_paired(yy * 0.4 + r.random(200), yy * 0.4 + r.random(200), yy)["p"] < 0.05
    assert 2 <= rej <= 20


def test_holm():
    assert np.allclose(U.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    assert U.holm([0.5]) == [0.5]
    assert U.holm([0.9, 0.8]) == [1.0, 1.0]  # capped at 1, monotone


def test_order_effect_and_arm_draws():
    conf, y = _data(n=80)
    cl = list(range(80))
    e = U.order_effect((cl, conf, y), (cl, conf, y), b=200, seed=0)
    assert e["point"] == 0 and e["lo"] == 0 and e["hi"] == 0  # same pairs, same scores -> exactly 0
    recs = {s: [{"confidence": c, "correct": v} for c, v in zip(conf[s * 40:(s + 1) * 40], y[s * 40:(s + 1) * 40])]
            for s in range(2)}
    d = U.arm_draws(recs, 100, 0, cluster_by_subset=False)
    assert math.isclose(d["point"]["ece"], M.ece(conf, y))
    assert d["ece"].shape == (100,)
