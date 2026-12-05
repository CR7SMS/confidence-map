import numpy as np
import pandas as pd

from analysis import combo_explore as C
from analysis import explore_all as E
from analysis import explore_round2 as X
from analysis import review_checks as R


def test_convert_agreement_flip_and_missing():
    x = np.array([0.9, 0.8, 0.7, 0.6])
    ans_b = np.array(["pos", "neg", None, "pos"], object)
    ans_a = np.array(["pos", "pos", "pos", None], object)
    out = X.convert(x, ans_b, ans_a)
    assert np.isclose(out[0], 0.9) and np.isclose(out[1], 0.2)
    assert np.isnan(out[2]) and np.isnan(out[3])


def test_convert_two_step_equals_direct_on_binary():
    rng = np.random.default_rng(0)
    labs = np.array(["yes", "no"], object)
    meth_ans = labs[rng.integers(0, 2, 50)]
    b_vn = labs[rng.integers(0, 2, 50)]
    a_vn = labs[rng.integers(0, 2, 50)]
    c = rng.random(50)
    two = X.convert(R.on_answer(c, meth_ans, b_vn), b_vn, a_vn)
    assert np.allclose(two, R.on_answer(c, meth_ans, a_vn))


def test_zone_of_boundaries():
    assert X.zone_of(0.0) == "peer" and X.zone_of(1.99) == "peer" and X.zone_of(-1.99) == "peer"
    assert X.zone_of(2.0) == "edge" and X.zone_of(2.2) == "stronger"
    assert X.zone_of(-2.0) == "weaker" and X.zone_of(-10.0) == "weaker"
    assert X.zone_of(-10.2) == "much weaker"


def test_auc_cols_matches_auc_matrix_with_ties():
    rng = np.random.default_rng(1)
    y = rng.random(300) < 0.8
    S = np.column_stack([np.round(rng.random(300), 1) + 0.2 * y, rng.random(300) + 0.1 * y,
                         np.full(300, 0.5), np.round(rng.random(300) * 3)])
    assert np.allclose(X.auc_cols(S, y), E.auc_matrix(S, y))
    assert np.isnan(X.auc_cols(S, np.ones(300, bool))).all()


def test_fit_lr_batch_matches_fit_logistic():
    rng = np.random.default_rng(2)
    n = 400
    y = rng.random(n) < 0.75
    Xs = np.stack([np.column_stack([rng.normal(size=n) + y * k, rng.normal(size=n)]) for k in (0.5, 1.0, 2.0)])
    beta, mu, sd = X.fit_lr_batch(Xs, y)
    for k in range(3):
        m = C.fit_logistic(Xs[k], y)
        assert np.allclose(beta[k], m["beta"], atol=1e-6)
        eta = X.eta_lr(beta, mu, sd, Xs)[k]
        assert np.allclose(1 / (1 + np.exp(-eta)), C.predict_logistic(m, Xs[k]), atol=1e-8)


def test_boot_many_matches_boot_summary_point_and_ci():
    rng = np.random.default_rng(3)
    ds = list("aabbccdd")
    ms = list("xyxyxyxy")
    W = E.cluster_weights(ds, ms, nb=500, seed=0)
    x = rng.normal(0.02, 0.01, 8)
    x[3] = np.nan
    b = X.boot_many(x[:, None], W).iloc[0]
    ref = E.boot_summary(x, W)
    assert np.isclose(b["est"], ref["est"]) and np.isclose(b["lo"], ref["lo"]) and np.isclose(b["hi"], ref["hi"])
    assert b["n"] == 7 and b["p"] < 0.05


def test_norm_p():
    assert np.isclose(X.norm_p(0.0, 1.0), 1.0)
    assert np.isclose(X.norm_p(1.96, 1.0), 0.05, atol=1e-3)


def test_verdict2_rules():
    d = {"est": 0.05, "lo": 0.02, "hi": 0.08, "p": 0.001}
    assert X.verdict2(d, {"est": 0.04, "lo": 0.01, "hi": 0.07}, 0.01) == "robust"
    assert X.verdict2(d, {"est": 0.01, "lo": -0.01, "hi": 0.03}, 0.01) == "suggestive"
    assert X.verdict2(d, {"est": -0.02, "lo": -0.04, "hi": 0.0}, 0.01) == "not replicated"
    assert X.verdict2(d, None, 0.01) == "suggestive (no validation)"
    assert X.verdict2(d, {"est": 0.04, "lo": 0.01, "hi": 0.07}, 0.2) == "null"


def test_names_and_flags():
    assert X.members_of("avg:a.VN+b.SJ") == ["a.VN", "b.SJ"]
    assert X.is_cross("avg:a.VN+b.SJ") and not X.is_cross("lr:a.VN+a.SJ") and X.is_cross("b.VN")
    assert X.is_cross("lr:ALL") and not X.is_cross("lr:SELF")
    assert X.val_evaluable("lr:a.VN+a.TL+b.SJ") and not X.val_evaluable("avg:a.ADV+b.VN")


def test_cand_specs_counts_and_quad():
    keys = ["a.VN", "a.SJ", "b.VN", "b.SJ"]
    nl, ln = X.cand_specs(keys)
    names = [s[0] for s in nl + ln]
    assert len(names) == len(set(names))
    # singles 4; pairs 6 and triples 4 -> avg+rnk each; quad avg/rnk
    assert len(nl) == 4 + 2 * (6 + 4) + 2
    assert "lr:a.VN+a.SJ+b.VN+b.SJ" in names and "lr:SELF" in names and "lr:SELF+b.SJ" in names
    assert "avg:a.SJ+b.SJ" in names and "lr:a.VN+b.VN" in names


def _toy_unit(n=400, seed=4):
    rng = np.random.default_rng(seed)
    y = rng.random(n) < 0.8
    sig = {"a.VN": np.clip(0.7 + 0.1 * y + rng.normal(0, 0.1, n), 0, 1),
           "a.SJ": np.clip(0.6 + 0.2 * y + rng.normal(0, 0.15, n), 0, 1),
           "b.VN": np.clip(0.5 + 0.3 * y + rng.normal(0, 0.2, n), 0, 1),
           "b.SJ": np.clip(0.5 + 0.1 * y + rng.normal(0, 0.2, n), 0, 1)}
    yb = np.where(rng.random(n) < 0.9, y, ~y)
    return {"kind": "pair", "t": "sst2", "A": X.GPT, "B": X.Q235, "set": "disc", "n_all": n, "gap_full": 0.0,
            "y": y, "yb": yb, "sig": sig}


def test_half_eval_baselines_are_selected_on_cal():
    u = _toy_unit()
    prep = X.prepare(u["sig"])
    f1, f2 = R.crossfit_splits(len(u["y"]), [0])[0]
    h = X.half_eval(prep, u["y"], f1, f2, keep=["avg:a.SJ+b.SJ", "SS"])
    names = prep["names"]
    assert h["BS_pick"] in ("a.VN", "a.SJ")
    assert all(m.startswith("a.") for m in X.members_of(h["SS_pick"]))
    assert X.is_cross(h["SELC_pick"])
    # reported AUROC of a non-learned candidate = its evaluation-half AUROC
    j = names.index("avg:a.SJ+b.SJ")
    assert np.isclose(h["auc"][j], R.auroc(u["sig"]["a.SJ"][f2] / 2 + u["sig"]["b.SJ"][f2] / 2, u["y"][f2]))
    assert np.isclose(R.auroc(h["scores"]["SS"], u["y"][f2]), h["SS"])


def test_eval_pair_zones_and_records():
    u = _toy_unit()
    r = X.eval_pair(u, n_splits=3)
    assert sum(z["nh"] for z in r["zones"].values()) == 6
    for z in r["zones"].values():
        assert len(z["auc"]) == len(r["names"])
        assert set(z["base"]) == {"BS", "SS", "SELC", "SELX", "SSv", "SELCv"}


def test_cheap_baselines_only_use_validation_signals():
    u = _toy_unit()
    u["sig"]["a.ADV"] = np.clip(u["sig"]["a.SJ"] + 0.05, 0, 1)
    prep = X.prepare(u["sig"])
    f1, f2 = R.crossfit_splits(len(u["y"]), [1])[0]
    h = X.half_eval(prep, u["y"], f1, f2)
    assert "ADV" not in h["SSv_pick"] and "ADV" not in h["SELCv_pick"]
    assert X.val_evaluable("avg:a.SJ+b.SJ") and not X.val_evaluable("lr:SELF+b.VN")


def test_mp_candidates_juror_order_and_means():
    rng = np.random.default_rng(5)
    n = 200
    y = rng.random(n) < 0.8
    unit = {"y": y, "sig": {"a.VN": rng.random(n), "a.SJ": rng.random(n)},
            "jur": {"m1": {"VN": rng.random(n), "SJ": rng.random(n)}, "m2": {"VN": rng.random(n)}}}
    out = X.mp_candidates(unit, ["m2", "m1"], np.arange(100))
    assert np.allclose(out["mp1:VN"], unit["jur"]["m2"]["VN"])
    assert np.allclose(out["mp:VN"], (unit["jur"]["m1"]["VN"] + unit["jur"]["m2"]["VN"]) / 2)
    assert np.allclose(out["mp1:SJ"], unit["jur"]["m1"]["SJ"])     # strongest juror WITH an SJ
    assert "lr:a.VN+a.SJ+jurVN+jurSJ" in out
