"""Pre-registered held-out test 2 analysis (analysis/heldout2_prereg.py) on synthetic data. No network, no results/."""

import numpy as np
import pandas as pd

from analysis import heldout2_prereg as H

M3 = [H.GPT, H.SONNET, H.Q235]


def synth(n=300, tasks=("t1", "t2"), accs=(0.80, 0.81, 0.79), seed=0):
    rng = np.random.default_rng(seed)
    c = {}
    idx = pd.Index([str(i) for i in range(n)], name="item_id")
    for t in tasks:
        gold = rng.integers(0, 2, n)
        hard = rng.random(n)                       # shared item difficulty -> correlated errors
        for m, acc in zip(M3, accs):
            correct = rng.random(n) < np.clip(acc + 0.3 * (0.5 - hard), 0, 1)
            ans = np.where(correct, gold, 1 - gold).astype(object)
            conf = np.clip(np.where(correct, 0.85, 0.65) + rng.normal(0, 0.12, n), 0.01, 0.99)
            c[(m, H.VN, t)] = pd.DataFrame({"answer": ans, "confidence": conf, "correct": correct}, index=idx)
            sj = np.clip(np.where(correct, 0.8, 0.5) + rng.normal(0, 0.2, n), 0.01, 0.99)
            c[(m, H.SJ, t)] = pd.DataFrame({"answer": ans, "confidence": sj, "correct": correct}, index=idx)
            if m != H.SONNET:
                tl = np.clip(conf + rng.normal(0, 0.1, n), 0.01, 0.99)
                c[(m, H.TL, t)] = pd.DataFrame({"answer": ans, "confidence": tl, "correct": correct}, index=idx)
    return c


def test_constants_and_frozen_complete():
    assert H.OPUS not in H.MODELS6 and len(H.MODELS6) == 6
    assert not set(H.HELDOUT2) & set(H.EXISTING9) and len(H.HELDOUT2) == len(set(H.HELDOUT2)) == 12
    from tasks import TASKS
    assert set(H.HELDOUT2) <= set(TASKS)
    for m in H.MODELS6:
        f = H.FROZEN[m]
        assert f["keys"][0] == "VN" and set(f["keys"]) <= set(H.SELF_KEYS)
        assert len(f["self"]) == len(f["keys"]) + 1 and len(f["peer"]) == len(f["keys"]) + 2
        assert f["peer"][-1] > 0   # the peer enters with a positive weight
    assert H.FROZEN[H.GPT]["keys"] == ["VN", "TL", "SJ"] and H.FROZEN[H.SONNET]["keys"] == ["VN", "SJ"]


def test_zone_of():
    assert H.zone_of(0) == "peer" and H.zone_of(1.99) == "peer" and H.zone_of(-1.99) == "peer"
    assert H.zone_of(2.0) == "other" and H.zone_of(-2.0) == "weaker" and H.zone_of(-10.0) == "weaker"
    assert H.zone_of(-10.01) == "other" and H.zone_of(5) == "other"


def test_fit_logistic_raw_scale_and_weights():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(4000, 2)) * [1.0, 3.0] + [0.5, -1.0]
    y = rng.random(4000) < 1 / (1 + np.exp(-(0.3 + 1.0 * X[:, 0] - 0.5 * X[:, 1])))
    b = H.fit_logistic(X, y, l2=0.0)
    np.testing.assert_allclose(b, [0.3, 1.0, -0.5], atol=0.15)
    # duplicating rows == weight 2 (unpenalised; weights are rescaled to mean 1, which only rescales the penalty)
    b1 = H.fit_logistic(np.vstack([X, X[:100]]), np.r_[y, y[:100]], l2=0.0)
    w = np.ones(4000)
    w[:100] = 2
    np.testing.assert_allclose(b1, H.fit_logistic(X, y, w, l2=0.0), atol=1e-6)
    np.testing.assert_allclose(H.eta(b, X), b[0] + X @ b[1:])


def test_build_unit_conversion_and_missing():
    c = synth()
    c[(H.SONNET, H.VN, "t1")].iloc[:5, c[(H.SONNET, H.VN, "t1")].columns.get_loc("answer")] = None
    own = {(m, "t1"): H.own_signals(c, m, "t1") for m in M3}
    u = H.build_unit(own, H.GPT, H.SONNET, "t1")
    assert u["keys"] == ["VN", "TL", "SJ"] and len(u["y"]) == 295          # B's missing answers dropped
    a, b = own[(H.GPT, "t1")].iloc[5:], own[(H.SONNET, "t1")].iloc[5:]
    pB = np.where(a["ans"].to_numpy() == b["ans"].to_numpy(), b["VN"], 1 - b["VN"])
    np.testing.assert_allclose(u["pB"], pB)
    np.testing.assert_allclose(u["p"], H.logit(pB))
    u2 = H.build_unit(own, H.SONNET, H.GPT, "t1")
    assert u2["keys"] == ["VN", "SJ"]
    # a self signal missing on > 15% of items is dropped, not the items
    c[(H.GPT, H.SJ, "t1")] = c[(H.GPT, H.SJ, "t1")].iloc[:200]
    own2 = {(m, "t1"): H.own_signals(c, m, "t1") for m in M3}
    assert H.build_unit(own2, H.GPT, H.Q235, "t1")["keys"] == ["VN", "TL"]


def test_frozen_scores_and_omitted_term():
    c = synth()
    own = {(m, "t1"): H.own_signals(c, m, "t1") for m in M3}
    u = H.build_unit(own, H.GPT, H.Q235, "t1")
    s0, s1, miss = H.frozen_scores(u, H.FROZEN)
    f = H.FROZEN[H.GPT]
    np.testing.assert_allclose(s0, u["X"] @ np.array(f["self"][1:]))
    np.testing.assert_allclose(s1, u["X"] @ np.array(f["peer"][1:-1]) + f["peer"][-1] * u["p"])
    assert miss == []
    u2 = {**u, "keys": ["VN", "TL"], "X": u["X"][:, :2]}
    assert H.frozen_scores(u2, H.FROZEN)[2] == ["SJ"]


def test_records_and_pooled():
    c = synth()
    units, T, res = H.run(c, tasks=["t1", "t2"], models=M3, nb=100)
    assert len(units) == 2 * 6
    assert set(T["zone"]) <= {"peer", "weaker"} and (T["nh"] >= H.MIN_HALVES).all()
    assert {"d_a", "d_b", "d_a_aurc", "d_b_aurc", "pc_vs_vn"} <= set(T.columns)
    assert T["cell"].str.count(r"\|").eq(2).all()
    assert set(res) == {"H1", "H2", "secondary", "aurc", "by_dataset_d_b", "by_answerer_d_b"}
    assert res["secondary"]["sens_H1_without_pubmedqa"]["est"] == res["H1"]["est"]   # no pubmedqa in synth data
    assert res["H1"]["verdict"].startswith(("CONFIRMED", "NOT CONFIRMED", "INCONCLUSIVE"))
    if not res["H1"]["verdict"].startswith("CONFIRMED"):
        assert res["H2"]["verdict"].startswith("NOT TESTED")
    assert "H1 (primary" in H.render(res, T)


def test_records_threshold():
    rows = [{"t": "x", "A": "a", "B": "b", "seed": s, "fold": 0, "zone": "peer" if s < 12 else "other", "gap": 0.0,
             "auc_peer_a": 0.8, "auc_self_a": 0.7} for s in range(20)]
    T = H.records(rows)
    assert len(T) == 1 and T.loc[0, "nh"] == 12 and abs(T.loc[0, "d_a"] - 0.1) < 1e-12
    assert len(H.records(rows[:9] + rows[12:])) == 0


def test_cluster_bootstrap_and_decision_rule():
    W = H.cluster_weights(["d1", "d1", "d2"], ["m1", "m2", "m1"], nb=500)
    assert W.shape == (500, 3) and np.allclose(W.mean(0), 1, atol=0.15)
    T = pd.DataFrame({"t": ["d1", "d1", "d2", "d2", "d3"], "A": ["m1", "m2", "m1", "m3", "m2"],
                      "cell": ["d1|m1|m2", "d1|m1|m2", "d2|m1|m3", "d2|m1|m3", "d3|m2|m4"],
                      "x": [0.05, 0.04, 0.03, 0.06, 0.05]})
    r = H.pooled(T, "x", nb=500)
    assert abs(r["est"] - 0.046) < 1e-12 and r["p_one_sided"] < 0.01 and r["lo"] > 0
    assert r["n_cells"] == 3 and r["n_datasets"] == 3 and H.enough(r)
    T2 = T.assign(x=-T["x"])
    assert H.pooled(T2, "x", nb=500)["p_one_sided"] > 0.99
    assert not H.enough(H.pooled(T.iloc[:2], "x", nb=50))
