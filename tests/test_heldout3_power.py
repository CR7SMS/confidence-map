"""Power-check helpers for held-out test 3 (analysis/heldout3_power.py) on synthetic inputs. No network, no results/."""

import numpy as np
import pandas as pd

from analysis import heldout2_prereg as H2
from analysis import heldout3_power as W3
from analysis import heldout3_prereg as H3


def test_plan_matches_design():
    p = W3.plan()
    assert [t for t, _ in p] == H3.HELDOUT3 and sum(n for _, n in p) == 11842
    assert dict(p)["equibench"] == 974 and dict(p)["scitab"] == 868
    assert set(W3.SCENARIOS) == {"test2", "hard", "wide", "all9"} and W3.DELTAS == (0.0, 0.02, 0.03, 0.031)


def test_simulate_runs_and_size_small():
    tpl = ["a", "b"]
    acc = pd.DataFrame({t: {m: 80.0 + i for i, m in enumerate(H2.MODELS6)} for t in tpl})
    comps = {"t": 1e-4, "A": 1e-4, "cell": 0.0, "resid": 1e-3}
    r = W3.simulate(acc, H2.MODELS6, W3.plan()[:3], tpl, False, comps, (0.0, 0.05), 1.0, sims=20, nb=200)
    assert r["records"] > 0 and 0 <= r["power"][0.0] <= 0.3 and r["power"][0.05] >= r["power"][0.0]
    rw = W3.simulate(acc, H2.MODELS6, W3.plan()[:3], tpl, True, comps, (0.0,), 1.0, sims=20, nb=200)
    assert 0 <= rw["power"][0.0] <= 0.3                              # runs with the wide spread too


def test_replay_cells():
    acc = pd.DataFrame({"a": {m: v for m, v in zip(H2.MODELS6, [80, 80.3, 60, 61, 95, 70])}})
    e = W3.replay_cells(acc, H2.MODELS6, ["a"], {"a": 1000}, 1.0, sims=20)
    assert 1.0 <= e <= 3.0          # (80, 80.3) and (60, 61) are peer pairs; nothing else is near
    assert np.isfinite(e)
