"""Pre-registered held-out analysis (analysis/heldout_prereg.py) on synthetic cells. No network, no results/."""

import numpy as np
import pandas as pd
import pytest

from analysis import heldout_prereg as H

MODELS = ["gpt-4.1", "claude-sonnet-5-5", "claude-opus-5-5"]


def synth(n=200, seed=0, accs=(0.80, 0.81, 0.70)):
    rng = np.random.default_rng(seed)
    gold = rng.integers(0, 2, n)
    c = {}
    for m, acc in zip(MODELS, accs):
        correct = rng.random(n) < acc
        ans = np.where(correct, gold, 1 - gold)
        conf = np.clip(np.where(correct, 0.8, 0.6) + rng.normal(0, 0.15, n), 0, 1)
        idx = pd.Index([str(i) for i in range(n)], name="item_id")
        c[(m, H.VN, "paws")] = pd.DataFrame({"answer": ans.astype(object), "confidence": conf, "correct": correct}, index=idx)
        if m == "gpt-4.1":
            tl = np.clip(conf + rng.normal(0, 0.1, n), 0, 1)
            c[(m, H.TL, "paws")] = pd.DataFrame({"answer": ans.astype(object), "confidence": tl, "correct": correct}, index=idx)
    return c


def test_frozen_weights_complete_and_monotone():
    w = [H.FROZEN_W[b] for _, _, b in H.BINS5]
    assert all(0 <= x <= 1 for x in w) and w == sorted(w)


def test_cells_and_selfs():
    cells_ = H.build_cells(synth(), tasks=["paws"], models=MODELS)
    assert len(cells_) == 3 and all(len(c["ids"]) == 200 for c in cells_)
    g = next(c for c in cells_ if "gpt-4.1" in c["order"])
    assert set(g["selfs"]["gpt-4.1"]) == {"VN", "TL", "TL+VN"}
    np.testing.assert_allclose(g["selfs"]["gpt-4.1"]["TL+VN"], (g["selfs"]["gpt-4.1"]["TL"] + g["conf"]["gpt-4.1"]) / 2)


def test_answerer_on_calibration_half_and_tie_break():
    cells_ = H.build_cells(synth(), tasks=["paws"], models=MODELS)
    cl = cells_[0]
    a, b = cl["order"]
    idx = np.arange(len(cl["ids"]))
    A = H.choose_answerer(cl, idx)
    assert cl["y"][A].mean() >= cl["y"][[m for m in (a, b) if m != A][0]].mean()
    cl2 = {**cl, "y": {a: np.ones(4, bool), b: np.ones(4, bool)}}
    assert H.choose_answerer(cl2, np.arange(4)) == min((a, b), key=list(H.P.MODELS).index)


def test_scores_definition():
    cells_ = H.build_cells(synth(), tasks=["paws"], models=MODELS)
    cl = cells_[0]
    A, B = cl["order"]
    sc = H.scores(cl, A, 0.65)
    pB = np.where(cl["ans"][A] == cl["ans"][B], cl["conf"][B], 1 - cl["conf"][B])
    np.testing.assert_allclose(sc["s"], (cl["conf"][A] + pB) / 2)
    np.testing.assert_allclose(sc["s_w"], 0.65 * cl["conf"][A] + 0.35 * pB)


def test_end_to_end_small():
    cells_ = H.build_cells(synth(), tasks=["paws"], models=MODELS)
    recs = H.records(cells_)
    assert len(recs) == 3 * H.N_SPLITS * 2
    assert all(r["w"] == H.FROZEN_W[r["bin"]] for r in recs)
    df, D = H.evaluate(recs, cells_, nb=50)
    assert D["s_vs_VN"].shape == (len(df), 50)
    res = H.decide(df, D)
    assert set(res) == {"H1", "H2", "H3", "secondary", "aurc", "bins"}
    assert res["H1"]["verdict"].startswith(("CONFIRMED", "NOT CONFIRMED", "INCONCLUSIVE"))
    T = H.per_cell_bh(cells_, nb=50)
    assert len(T) == 3 and T["q"].between(0, 1).all()
    assert "H1" in H.render(res, T, df)
