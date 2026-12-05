import numpy as np
import pandas as pd

from analysis import explore_all as X
from analysis import review_checks as R


def test_cluster_weights_shape_and_totals():
    ds = ["a", "a", "b", "b"]
    ms = ["m1", "m2", "m1", "m2"]
    W = X.cluster_weights(ds, ms, nb=50, seed=1)
    assert W.shape == (50, 4)
    # each draw: dataset counts sum to 2, model counts sum to 2 -> total weight over the 2x2 grid is 2*2
    assert np.allclose(W.sum(1), 4.0)


def test_boot_summary_constant_shift():
    W = X.cluster_weights(["a", "b", "c"], ["x", "y", "z"], nb=200)
    d = X.boot_summary(np.array([0.1, 0.1, 0.1]), W)
    assert abs(d["est"] - 0.1) < 1e-12 and abs(d["lo"] - 0.1) < 1e-12 and d["p"] <= 0.01


def test_rank_pct_ties_and_nan():
    r = X.rank_pct([0.2, 0.2, np.nan, 0.9])
    assert np.isnan(r[2])
    assert r[0] == r[1] == 1.5 / 3 and r[3] == 1.0


def test_auc_matrix_matches_review_checks():
    rng = np.random.default_rng(0)
    y = rng.random(200) < 0.7
    S = np.column_stack([rng.random(200) + y * 0.3, np.round(rng.random(200), 1)])
    a = X.auc_matrix(S, y)
    assert np.allclose(a, [R.auroc(S[:, 0], y), R.auroc(S[:, 1], y)])


def test_tie_share():
    s = np.array([0.9, 0.9, 0.5, 0.9])
    y = np.array([True, True, False, False])
    # pairs: (0,2) (0,3) (1,2) (1,3): ties are (0,3), (1,3)
    assert X.tie_share(s, y) == 0.5


def test_jury_and_error_type():
    peers = {"a": np.array([0.2, 0.8]), "b": np.array([0.4, 1.0])}
    assert np.allclose(X.jury(peers, ["a", "b"]), [0.3, 0.9])
    assert X.error_type(6, 6) == "shared by all"
    assert X.error_type(4, 6) == "shared by majority"
    assert X.error_type(3, 6) == "shared by minority"
    assert X.error_type(0, 6) == "unique to A"


def test_verdict_rules():
    d = {"est": 0.05, "lo": 0.02, "hi": 0.08, "p": 0.001}
    assert X.verdict(d, {"est": 0.04, "lo": 0.01, "hi": 0.07}, 0.01) == "robust"
    assert X.verdict(d, {"est": 0.01, "lo": -0.01, "hi": 0.03}, 0.01) == "suggestive"
    assert X.verdict(d, {"est": -0.02, "lo": -0.04, "hi": 0.0}, 0.01) == "not replicated"
    assert X.verdict(d, None, 0.01) == "suggestive (no validation)"
    assert X.verdict(d, {"est": 0.04, "lo": 0.01, "hi": 0.07}, 0.2) == "noise"


def test_strength_rank_leaves_out_dataset():
    acc = pd.DataFrame({t: [0.9, 0.8] for t in X.ALL9}, index=["m1", "m2"])
    acc.loc["m2", "sst2"] = 1.0   # only sst2 favours m2: must not matter when ranking for sst2
    assert X.strength_rank(acc, "sst2") == ["m1", "m2"]
