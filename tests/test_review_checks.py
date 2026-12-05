"""Core helpers of analysis.review_checks: AUROC, AURC, ECE, selective accuracy, cross-fit split, weight fit."""
import itertools

import numpy as np

from analysis import review_checks as R


def _auroc_brute(s, y):
    pos = [a for a, t in zip(s, y) if t]
    neg = [a for a, t in zip(s, y) if not t]
    tot = sum(1.0 if p > n else 0.5 if p == n else 0.0 for p, n in itertools.product(pos, neg))
    return tot / (len(pos) * len(neg))


def test_auroc_matches_bruteforce_with_ties_and_nan():
    rng = np.random.default_rng(1)
    s = rng.integers(0, 5, 60).astype(float)
    y = rng.random(60) < 0.6
    assert np.isclose(R.auroc(s, y), _auroc_brute(s, y))
    s2 = s.copy()
    s2[:5] = np.nan
    assert np.isclose(R.auroc(s2, y), _auroc_brute(s[5:], y[5:]))
    assert np.isnan(R.auroc([0.1, 0.2], [True, True]))
    assert R.auroc([0.9, 0.1], [True, False]) == 1.0


def test_aurc_perfect_and_ties():
    # perfect ranking: errors last -> risk 0 until the errors come in
    assert np.isclose(R.aurc([0.9, 0.8, 0.2], [1, 1, 0]), np.mean([0, 0, 1 / 3]))
    assert R.aurc([0.5] * 4, [1, 1, 0, 0]) == 0.5


def test_ece_and_brier():
    assert R.ece([0.9] * 10, [1] * 9 + [0]) < 1e-12
    assert np.isclose(R.ece([1.0, 1.0], [0, 0]), 1.0)
    # 15 bins: 0.05 and 0.10 share bin 0 (width 1/15), so their errors pool
    assert np.isclose(R.ece([0.05, 0.10], [0, 0], n_bins=15), 0.075)
    assert np.isclose(R.brier([1.0, 0.0], [1, 1]), 0.5)


def test_selective_accuracy_fractional_ties():
    assert R.selective_accuracy([0.9, 0.8, 0.1, 0.0], [1, 1, 0, 0], 0.5) == 1.0
    # all tied -> overall accuracy at any coverage
    assert np.isclose(R.selective_accuracy([0.5] * 4, [1, 0, 0, 0], 0.5), 0.25)
    # top item + half of a two-item tie group with accuracy .5
    assert np.isclose(R.selective_accuracy([0.9, 0.5, 0.5, 0.1], [1, 1, 0, 0], 0.5), (1 + 0.5) / 2)


def test_crossfit_splits_disjoint_cover_reproducible():
    sp = R.crossfit_splits(101, range(3))
    assert len(sp) == 3
    for f1, f2 in sp:
        assert len(np.intersect1d(f1, f2)) == 0
        assert np.array_equal(np.sort(np.r_[f1, f2]), np.arange(101))
        assert abs(len(f1) - len(f2)) <= 1
    assert np.array_equal(R.crossfit_splits(101, [0])[0][0], sp[0][0])
    assert not np.array_equal(sp[0][0], sp[1][0])


def test_fit_weight_picks_informative_signal():
    rng = np.random.default_rng(0)
    y = rng.random(400) < 0.7
    good = y + rng.normal(0, 0.3, 400)
    noise = rng.random(400)
    w, a = R.fit_weight(good, noise, y)
    assert w >= 0.9 and a > 0.9
    w2, _ = R.fit_weight(noise, good, y)
    assert w2 <= 0.1
    # identical signals: every w ties -> 0.5
    assert R.fit_weight(good, good, y)[0] == 0.5


def test_peer_p_and_on_answer():
    pb = R.peer_p(np.array(["pos", "neg", None], object), np.array(["pos", "pos", "pos"], object), [0.8, 0.7, 0.6])
    assert np.allclose(pb, [0.8, 0.3, 0.4])
    oa = R.on_answer([0.9, 0.9, 0.9], np.array(["a", "b", None], object), np.array(["a", "a", "a"], object))
    assert np.allclose(oa[:2], [0.9, 0.1]) and np.isnan(oa[2])


def test_bin_of_edges():
    assert R.bin_of(0.0) == "0-1" and R.bin_of(1.0) == "1-2" and R.bin_of(9.999) == "5-10" and R.bin_of(10.0) == ">10"


def test_bh_adjust_matches_hand_computation():
    p = np.array([0.01, 0.04, 0.03, 0.005, np.nan])
    q = R.bh_adjust(p)
    # sorted p: .005 .01 .03 .04 (m = 4): raw p*m/rank = .02 .02 .04 .04, already monotone
    assert np.allclose(q[[3, 0, 2, 1]], [0.02, 0.02, 0.04, 0.04]) and np.isnan(q[4])
    # monotonicity step: p = .04, .041 with m = 2 -> .08, .041 -> min from the top -> .041, .041
    assert np.allclose(R.bh_adjust([0.04, 0.041]), [0.041, 0.041])
    assert np.all(R.bh_adjust([0.9, 0.95, 1.0]) <= 1.0)
    assert np.isnan(R.bh_adjust([np.nan])).all()


def test_boot_p_two_sided():
    assert R.boot_p_two_sided(np.ones(999)) == 2 / 1000
    assert np.isclose(R.boot_p_two_sided(np.r_[-np.ones(500), np.ones(500)]), 1.0)
    assert np.isnan(R.boot_p_two_sided([]))


def test_boot_dist_paired_and_labels():
    rng = np.random.default_rng(3)
    y = rng.random(300) < 0.7
    good = y + rng.normal(0, 0.5, 300)
    noise = rng.random(300)
    d, draws = R.boot_dist(noise, y, good, b=200)
    assert d > 0.2 and len(draws) == 200 and (draws > 0).mean() > 0.99
    d0, dr0 = R.boot_dist(good, y, good, b=50)
    assert d0 == 0 and np.allclose(dr0, 0)


def test_using_bins_restores_and_rebins():
    old = list(R.BIN_NAMES)
    with R.using_bins([(0, 2, "a"), (2, np.inf, "b")]):
        assert R.bin_of(1.5) == "a" and R.bin_of(3) == "b" and R.BIN_NAMES == ["a", "b"]
    assert R.BIN_NAMES == old and R.bin_of(1.5) == "1-2"
    assert R.bin_of(3.0, [(0, 5, "x"), (5, np.inf, "y")]) == "x"
