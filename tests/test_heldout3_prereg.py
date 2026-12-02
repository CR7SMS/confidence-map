"""Pre-registered held-out test 3 analysis (analysis/heldout3_prereg.py) on synthetic data. No network, no results/."""

import numpy as np
import pandas as pd
import pytest

from analysis import heldout2_prereg as H2
from analysis import heldout3_prereg as H3

M3 = [H2.GPT, H2.SONNET, H2.Q235]


def synth(n=300, tasks=("t1", "t2"), accs=(0.80, 0.81, 0.79), seed=0):
    rng = np.random.default_rng(seed)
    c = {}
    idx = pd.Index([str(i) for i in range(n)], name="item_id")
    for t in tasks:
        gold = rng.integers(0, 2, n)
        hard = rng.random(n)
        for m, acc in zip(M3, accs):
            correct = rng.random(n) < np.clip(acc + 0.3 * (0.5 - hard), 0, 1)
            ans = np.where(correct, gold, 1 - gold).astype(object)
            conf = np.clip(np.where(correct, 0.85, 0.65) + rng.normal(0, 0.12, n), 0.01, 0.99)
            c[(m, H2.VN, t)] = pd.DataFrame({"answer": ans, "confidence": conf, "correct": correct}, index=idx)
            sj = np.clip(np.where(correct, 0.8, 0.5) + rng.normal(0, 0.2, n), 0.01, 0.99)
            c[(m, H2.SJ, t)] = pd.DataFrame({"answer": ans, "confidence": sj, "correct": correct}, index=idx)
            if m != H2.SONNET:
                tl = np.clip(conf + rng.normal(0, 0.1, n), 0.01, 0.99)
                c[(m, H2.TL, t)] = pd.DataFrame({"answer": ans, "confidence": tl, "correct": correct}, index=idx)
    return c


def test_constants():
    from tasks import TASKS
    assert len(H3.HELDOUT3) == len(set(H3.HELDOUT3)) == 12 and set(H3.HELDOUT3) <= set(TASKS)
    assert not set(H3.HELDOUT3) & (set(H2.HELDOUT2) | set(H2.EXISTING9))
    assert H3.MODELS6 == H2.MODELS6 and H2.OPUS not in H3.MODELS6
    assert H3.FROZEN is H2.FROZEN and H3.PRIMARY == "d_a"
    assert (H3.ALPHA, H3.NB, H3.SEED, H3.MIN_CELLS, H3.MIN_DATASETS) == (0.05, 2000, 0, 3, 2)
    assert (H2.PEER_MAX, H2.WEAK_LO, H2.N_SPLITS, H2.MIN_HALVES, H2.L2, H2.MAX_MISSING) == (2.0, -10.0, 20, 10, 1.0, 0.15)
    H3.check_frozen()   # the imported frozen weights are the registered ones


def test_check_frozen_detects_edit(monkeypatch):
    bad = {m: dict(f) for m, f in H2.FROZEN.items()}
    bad[H2.GPT] = {**bad[H2.GPT], "peer": [0.0] * 5}
    monkeypatch.setattr(H3, "FROZEN", bad)
    with pytest.raises(SystemExit):
        H3.check_frozen()


def test_run_on_synthetic():
    units, T, res = H3.run(synth(), tasks=["t1", "t2"], models=M3, nb=100)
    assert len(units) == 2 * 6
    assert {"d_a", "d_b", "d_a_aurc", "pc_vs_vn"} <= set(T.columns)
    assert set(res) == {"primary", "descriptive", "by_dataset", "by_answerer"}
    assert set(res["descriptive"]) == {"version_b_frozen", "aurc_version_a", "weaker_zone_version_a",
                                       "peer_check_minus_vn"}
    pr = res["primary"]
    assert pr["verdict"] in ("CONFIRMED", "NOT CONFIRMED", "INCONCLUSIVE")
    Z = T[T["zone"] == "peer"]
    if len(Z):
        assert abs(pr["est"] - Z["d_a"].mean()) < 1e-12 and pr["n_records"] == len(Z)
    # the primary equals test 2's pooled version-(a) contrast on the same records
    r2 = H2.pooled(Z, "d_a", 100)
    assert (pr["est"], pr["p_one_sided"]) == (r2["est"], r2["p_one_sided"]) or len(Z) == 0
    md = H3.render(res, T)
    assert "Primary (version a, cross-fitted)" in md and "Descriptive only" in md


def _T(x, ds=("d1", "d1", "d2", "d2", "d3"), cells=("d1|m1|m2", "d1|m1|m2", "d2|m1|m3", "d2|m1|m3", "d3|m2|m4")):
    n = len(x)
    return pd.DataFrame({"t": list(ds)[:n], "A": ["m1", "m2", "m1", "m3", "m2"][:n], "B": ["m2", "m1", "m3", "m1", "m4"][:n],
                         "zone": ["peer"] * n, "cell": list(cells)[:n], "nh": [40] * n, "d_a": list(x)})


def test_decision_rule():
    assert H3.decide(_T([0.05, 0.04, 0.03, 0.06, 0.05]), nb=500)["primary"]["verdict"] == "CONFIRMED"
    assert H3.decide(_T([-0.05, -0.04, -0.03, -0.06, -0.05]), nb=500)["primary"]["verdict"] == "NOT CONFIRMED"
    assert H3.decide(_T([0.05, 0.04]), nb=100)["primary"]["verdict"] == "INCONCLUSIVE"         # 1 cell, 1 dataset
    # descriptive version b never changes the verdict
    T = _T([0.05, 0.04, 0.03, 0.06, 0.05]).assign(d_b=-0.1)
    r = H3.decide(T, nb=500)
    assert r["primary"]["verdict"] == "CONFIRMED" and r["descriptive"]["version_b_frozen"]["est"] < 0


def test_empty_records():
    r = H3.decide(pd.DataFrame(), nb=50)
    assert r["primary"]["verdict"] == "INCONCLUSIVE" and r["primary"]["n_records"] == 0
    assert "INCONCLUSIVE" in H3.render(r, pd.DataFrame())


def test_main_refuses_without_results(monkeypatch, tmp_path):
    monkeypatch.setattr(H2, "load", lambda tasks: {})
    monkeypatch.setattr(H3, "RESULTS_MD", tmp_path / "r.md")
    with pytest.raises(SystemExit):
        H3.main([])
    assert not (tmp_path / "r.md").exists()
