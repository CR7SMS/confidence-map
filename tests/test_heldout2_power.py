"""Power-check helpers (analysis/heldout2_power.py) on synthetic inputs. No network, no results/."""

import numpy as np
import pandas as pd

from analysis import heldout2_power as W
from analysis import heldout2_prereg as H


def test_plan_sizes():
    p = W.plan(6)
    assert [t for t, _ in p] == W.PLAN_ORDER[:6] and sum(n for _, n in p) == 5680
    assert dict(W.plan(6, 2.0))["bbh_binary"] == 1187 and dict(W.plan(6, 2.0))["csqa2"] == 2000
    p12 = W.plan(W.FINAL_D)
    assert [t for t, _ in p12] == W.PLAN_ORDER
    assert sorted(t for t, _ in p12) == sorted(H.HELDOUT2) and sum(n for _, n in p12) == 11396
    assert len(W.plan(13)) == 13 and W.plan(13)[-1] == ("extra0", 1000)


def test_reml_recovers_components():
    rng = np.random.default_rng(0)
    g = np.repeat(np.arange(12), 15)
    y = 0.03 + rng.normal(0, 0.05, 12)[g] + rng.normal(0, 0.02, len(g))
    r = W.reml(y, {"g": g.tolist()})
    assert abs(np.sqrt(r["g"]) - 0.05) < 0.03 and abs(np.sqrt(r["resid"]) - 0.02) < 0.005
    assert set(r["blup"]["g"]) == set(range(12))


def test_sim_records_peer_zone():
    rng = np.random.default_rng(0)
    recs = W.sim_records(np.array([80.0, 80.5, 70.0]), ["a", "b", "c"], 1000, 1.0, rng)
    s = set(recs)   # a pair can have records in both zones (halves on either side of the boundary)
    assert ("a", "b", "peer") in s and ("b", "a", "peer") in s
    assert not any(A == "c" for A, _, _ in s)       # B 10 points stronger: never admitted
    assert ("a", "c", "peer") not in s


def test_simulate_runs_and_size_small():
    acc = pd.DataFrame({t: {m: 80.0 + i for i, m in enumerate(H.MODELS6)} for t in H.EXISTING9})
    comps = {"t": 1e-4, "A": 1e-4, "cell": 0.0, "resid": 1e-3}
    r = W.simulate(acc, H.MODELS6, W.plan(3), "all9", comps, (0.0, 0.05), 1.0, sims=20, nb=200)
    assert r["records"] > 0 and 0 <= r["power"][0.0] <= 0.3 and r["power"][0.05] >= r["power"][0.0]
