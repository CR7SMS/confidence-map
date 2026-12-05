"""analysis/knn.py + the kNN / single_call / new-task paths of analysis/stacking.py.
No network, no model download: a stub (hashed bag-of-words) embedder."""

import json
import math
import zlib

import numpy as np
import pytest

from analysis import knn as K
from analysis import stacking as S


def stub_embed(texts, dim=64):
    """Hashed bag-of-words: texts sharing words are close."""
    out = np.zeros((len(texts), dim))
    for i, t in enumerate(texts):
        for w in str(t).lower().split():
            out[i, zlib.crc32(w.encode()) % dim] += 1.0
        out[i, -1] += 1e-3
    return K.normalise(out)


def _units(E, y, items, groups=None, ans=None):
    n = len(y)
    return K.Units(K.normalise(np.asarray(E, float)), np.asarray(y, bool), np.asarray(items, str),
                   np.asarray(groups if groups is not None else [""] * n, str),
                   np.asarray(ans if ans is not None else [None] * n, object))


def _clusters(n=60, seed=0):
    """Two well-separated clusters: cluster 0 always right, cluster 1 always wrong."""
    rng = np.random.default_rng(seed)
    c = np.arange(n) % 2
    E = np.where(c[:, None] == 0, [5.0, 0, 0], [0, 5.0, 0]) + rng.normal(scale=0.5, size=(n, 3))
    return _units(E, c == 0, [f"i{j}" for j in range(n)]), c


def test_auroc_matches_definition():
    assert K.auroc(np.array([0.1, 0.4, 0.35, 0.8]), np.array([0, 0, 1, 1], bool)) == 0.75
    assert K.auroc(np.array([1, 1, 1.0]), np.array([1, 0, 1], bool)) == 0.5
    assert math.isnan(K.auroc(np.array([0.2, 0.3]), np.array([1, 1], bool)))


def test_knn_and_trust_separate_clusters_and_select_from_grid():
    u, c = _clusters()
    folds = K.inner_folds(u.items, 5, 0)
    for kind in ("knn", "trust"):
        s = K.oof(u, folds, kind)
        assert K.auroc(s, u.y) > 0.95
        p = K.select_param(u, kind)
        assert p in (K.TRUST_GRID if kind == "trust" else K.KNN_GRID)


def test_never_uses_own_item_or_other_group():
    # two units of the same item: their own label must not leak through the duplicate
    E = [[1, 0], [1, 0], [0, 1], [0, 1]]
    u = _units(E, [True, True, False, False], ["a", "a", "b", "c"])
    t = u.take([0])
    s = K.score_all(t, u, "knn", [(1, False)])[(1, False)]
    # nearest valid neighbour is a wrong unit of another item (the identical 'a' twin is excluded)
    assert s[0] < 0.5
    g = _units(E, [True, True, False, False], ["a", "x", "b", "c"], groups=["f1", "f2", "f1", "f1"])
    s = K.score_all(g.take([0]), g, "knn", [(1, False)])[(1, False)]
    assert s[0] < 0.5  # the identical unit 'x' is in another group (SROIE field)


def test_knnans_restricts_to_same_answer_and_falls_back():
    E = [[1, 0], [1, 0.01], [1, 0.02], [0, 1]]
    u = _units(E, [True, False, True, True], ["a", "b", "c", "d"], ans=["L1", "L2", "L1", "L3"])
    s_same = K.score_all(u.take([0]), u, "knnans", [(1, False)])[(1, False)]
    s_plain = K.score_all(u.take([0]), u, "knn", [(1, False)])[(1, False)]
    assert s_same[0] > 0.5 > s_plain[0]  # nearest overall (b) was wrong; nearest with the same answer (c) right
    v = _units(E, [True, False, True, True], ["a", "b", "c", "d"], ans=["Lx", "L2", "L1", "L3"])
    assert np.allclose(K.score_all(v.take([0]), v, "knnans", [(1, False)])[(1, False)],
                       K.score_all(v.take([0]), v, "knn", [(1, False)])[(1, False)])  # no same answer: fallback


def test_oof_fold_scores_do_not_depend_on_own_labels():
    u, _ = _clusters(80, seed=3)
    folds = K.inner_folds(u.items, 5, 1)
    a = K.oof(u, folds, "knn")
    y2 = u.y.copy()
    y2[folds == 2] = ~y2[folds == 2]  # flip the labels of fold 2 only
    b = K.oof(K.Units(u.E, y2, u.items, u.groups, u.ans), folds, "knn")
    assert np.allclose(a[folds == 2], b[folds == 2])


def test_oof_external_excludes_fold_items():
    E = [[1, 0], [0, 1]]
    u = _units(E, [True, False], ["a", "b"])
    pool = _units([[1, 0], [1, 0.1], [0, 1]], [False, True, True], ["a", "z", "b"])  # 'a' is the same item, other model
    s = K.oof_external(u, np.array([0, 1]), pool, "knn")
    assert s[0] > 0.5  # pool's wrong 'a' is excluded, nearest left is right 'z'


def test_learning_curve_rows():
    u, _ = _clusters(120, seed=2)
    rows = K.learning_curve(u, (10, 25, 60, 500), reps=3, test_items=20, refs={"tl": u.y.astype(float)})
    assert [r["h"] for r in rows] == [10, 25, 60]
    assert rows[-1]["auroc"] > 0.9 and rows[-1]["ref_tl"] == 1.0


def test_cached_embedder_uses_disk_cache(tmp_path, monkeypatch):
    calls = []

    def fake_load(self):
        self._model = lambda xs: (calls.append(list(xs)), stub_embed(xs))[1]
    monkeypatch.setattr(K.CachedEmbedder, "_load_model", fake_load)
    e = K.CachedEmbedder("stub/model", cache_dir=tmp_path)
    v = e(["a b", "c d", "a b"])
    assert v.shape[0] == 3 and np.allclose(v[0], v[2]) and len(calls) == 1 and sorted(calls[0]) == ["a b", "c d"]
    e2 = K.CachedEmbedder("stub/model", cache_dir=tmp_path)
    v2 = e2(["c d"])
    assert len(calls) == 1 and np.allclose(v2[0], v[1])  # served from data cache, no model call
    assert not list(tmp_path.glob("*.jsonl"))


# --------------------------------------------------------------------------- stacking integration

BIG, SMALL = "deepinfra/meta-llama/Llama-3.3-70B-Instruct-Turbo", "deepinfra/meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo"


def _rec(item, answer, conf, correct, inp, extra=None, usage=None, gold="g"):
    return {"item_id": item, "answer": answer, "confidence": conf, "correct": correct, "gold": gold, "input": inp,
            "extra": extra or {}, "usage": usage or {"n_calls": 1, "input_tokens": 100, "output_tokens": 10}}


def _label_fixture(task="banking77", n=60, single_call=True):
    """Items about 'card' are answered right, items about 'transfer' wrong."""
    preds, sel = {}, {}
    items = [f"i{j}" for j in range(n)]
    topic = ["card lost stolen" if j % 2 == 0 else "transfer pending money" for j in range(n)]

    def add(model, method, recs):
        rid = f"{model}-{method}-{task}"
        sel[(S.MODELS[model], task, method)] = {"run_id": rid, "auroc": 0.7, "auroc_note": None}
        preds[rid] = recs
    for model in (BIG, SMALL):
        ok = [j % 2 == 0 for j in range(n)]
        ans = ["lost_card" if o else "wrong" for o in ok]
        add(model, "verbalized_numeric",
            [_rec(i, a, 0.9, o, f"{t} please help {j}") for j, (i, a, o, t) in enumerate(zip(items, ans, ok, topic))])
        add(model, "token_logprobs",
            [_rec(i, a, 0.6 + 0.001 * j, o, "") for j, (i, a, o) in enumerate(zip(items, ans, ok))])
        if single_call:
            add(model, "single_call",
                [_rec(i, a, 0.5 + 0.004 * j, o, "", extra={"conf_tl": 0.5 + 0.004 * j, "conf_vn": 0.9,
                                                             "conf_vc": 0.9, "level": "High"})
                 for j, (i, a, o) in enumerate(zip(items, ans, ok))])
    return sel, preds


def test_attach_knn_features_and_tiers(monkeypatch):
    monkeypatch.setattr(S, "EXEC_CACHES", {})
    sel, preds = _label_fixture()
    cells = S.build_cells(sel, preds)
    info = S.attach_knn(cells, stub_embed)
    c = cells[("Llama-3.3-70B", "banking77")]
    for f in ("knn_in", "knn_ia", "trust_in", "trust_ia", "knnans_in", "knnx_in", "knnx_ia"):
        assert f in c.feats and len(c.feats[f]) == len(c.correct)
    assert K.auroc(c.feats["knn_in"], c.y) > 0.95  # the topic separates right from wrong
    assert info["embed_s"] >= 0
    # single_call signals: found in extra["confidences"] and extra["verbalized_categorical"]
    assert {"s1_tl", "s1_vn", "s1_vc"} <= set(c.feats) and c.notes["s1_signals"] == ["tl", "vc", "vn"]
    assert np.allclose(c.feats["s1_vc"], 0.9) and np.allclose(c.feats["s1_agree"], 1)
    assert S.tier_applies(c, "T0-single") and S.tier_applies(c, "T0+kNN")
    assert S.tier_cost(cells, c, "T0-single")["calls"] == 1
    assert S.tier_cost(cells, c, "T0-1call+kNN")["calls"] == 1
    st = S.run_stacking(cells)
    for scheme in S.SCHEMES:
        for tier in ("T0+kNN", "T0-1call+kNN", "H-kNN", "T0-single", "T0-single+kNN"):
            p = st[(scheme, tier, "Llama-3.3-70B", "banking77")]
            assert len(p) == len(c.correct) and all(v is None or 0 <= v <= 1 for v in p)
    assert K.auroc(np.array(st[("within", "H-kNN", "Llama-3.3-70B", "banking77")]), c.y) > 0.9
    rows = []
    txt = S.section_single_native(cells, sel, preds, rows)
    assert "own answer" in txt and len(rows) == 2 and rows[0]["n_units"] == 60 and rows[0]["auroc_tl"] is not None
    assert "single_call" not in S.TIERS["T3"][1]  # T3 does not pay for a call whose signals it does not use


def test_within_fold_knn_override_is_leak_free(monkeypatch):
    monkeypatch.setattr(S, "EXEC_CACHES", {})
    sel, preds = _label_fixture(single_call=False)
    cells = S.build_cells(sel, preds)
    S.attach_knn(cells, stub_embed)
    c = cells[("Llama-3.3-70B", "banking77")]
    te = S._unit_folds(c) == 0
    a = S.knn_fold_override(c, ["knn_in", "trust_ia"], te)
    # flip the test fold's labels: no kNN value (train or test rows) may change
    for mode in ("in", "ia"):
        u = c.knn_units[mode]
        y2 = u.y.copy()
        y2[te] = ~y2[te]
        c.knn_units[mode] = K.Units(u.E, y2, u.items, u.groups, u.ans)
    c._kcache.clear()
    b = S.knn_fold_override(c, ["knn_in", "trust_ia"], te)
    for f in a:
        assert np.allclose(a[f], b[f], equal_nan=True)
    assert not S.tier_applies(c, "T0-single") and S.tier_applies(c, "T0+kNN")
    assert ("within", "T0-single", "Llama-3.3-70B", "banking77") not in S.run_stacking(cells)


def test_single_call_signal_layouts():
    f = S.single_call_signals
    # methods/single_call.py layout: conf_* item-level, unit_conf_* per unit (None = no tokens for the unit)
    r = f({"extra": {"conf_tl": 0.42, "conf_vn": 0.8, "conf_vc": 0.6, "level": "Medium", "tl_n_tokens": 3,
                     "unit_confidence": {"total": 0.5}, "unit_conf_tl": {"total": 0.5, "date": None},
                     "unit_conf_vn": {"total": 0.9}, "unit_conf_vc": {"total": 0.6}}})
    assert r == {"tl": (0.42, {"total": 0.5}), "vn": (0.8, {"total": 0.9}), "vc": (0.6, {"total": 0.6})}
    assert f({"extra": {"tl_confidence": 0.7, "vn_confidence": 0.8}}) == {"tl": (0.7, {}), "vn": (0.8, {})}
    r = f({"extra": {"unit_confidences": {"token_logprobs": {"total": 0.4}, "verbalized": {"total": 0.9}}}})
    assert r == {"tl": (None, {"total": 0.4}), "vn": (None, {"total": 0.9})}
    r = f({"extra": {"signals": {"vc": {"confidence": "low", "unit_confidence": {"0": "High"}}}}})
    assert r == {"vc": (0.3, {"0": 0.9})}
    assert f({"extra": {}}) == {}


def test_discover_tasks_and_generic_kinds(monkeypatch):
    monkeypatch.setattr(S, "TASKS", list(S.D.TASKS))
    monkeypatch.setattr(S, "FAMILY", dict(S.FAMILY))
    rows = []
    for v, t, models in (("newjudge", "newjudge", (BIG, SMALL)), ("newjudge-flip", "newjudge", (BIG, SMALL)),
                         ("solo", "solo", (BIG,)), ("bfcl_mt", "bfcl_multiturn", (BIG, SMALL))):
        for m in models:
            rows.append({"variant": v, "task": t, "method": "verbalized_numeric", "model": m,
                         "label_subsampled": False, "n_requested": 200})
    assert S.discover_tasks(rows) == ["newjudge", "newjudge-flip"]
    assert "newjudge" in S.TASKS and "solo" not in S.TASKS and "bfcl_mt" not in S.TASKS
    assert S.FAMILY["newjudge-flip"] == "newjudge" and S.VARIANT_TASK["newjudge-flip"] == "newjudge"
    monkeypatch.setattr(S, "_KIND_CACHE", {})
    assert S.kind_of("newjudge") == "label"  # no registry task -> label equality


class _FakeExtract:
    """Minimal StructuredTask-like task: two fields, exact match."""

    def grade_units(self, answer, gold):
        g = json.loads(gold)
        a = json.loads(answer) if answer else {}
        return [{"unit": f, "key": f, "group": f, "correct": a.get(f) == g[f], "value": a.get(f)} for f in ("x", "y")]


def test_new_extraction_task_units_kind(monkeypatch):
    monkeypatch.setattr(S, "EXEC_CACHES", {})
    monkeypatch.setattr(S, "TASKS", list(S.D.TASKS) + ["newextract"])
    monkeypatch.setattr(S, "_KIND_CACHE", {})
    monkeypatch.setattr(S, "task_obj_of", lambda t: _FakeExtract())
    assert S.kind_of("newextract") == "units"
    preds, sel = {}, {}
    n = 30
    gold = json.dumps({"x": "1", "y": "2"})

    def add(model, method, recs):
        rid = f"{model}-{method}"
        sel[(S.MODELS[model], "newextract", method)] = {"run_id": rid, "auroc": 0.7, "auroc_note": None}
        preds[rid] = recs
    for model in (BIG, SMALL):
        recs, sc = [], []
        for j in range(n):
            a = {"x": "1", "y": "2" if j % 3 else "9"}
            recs.append(_rec(f"d{j}", json.dumps(a), None, j % 3 != 0, f"doc {'alpha' if j % 3 else 'beta'} {j}",
                             extra={"unit_confidence": {"x": 0.9, "y": 0.5 + 0.01 * j}}, gold=gold))
            sc.append(_rec(f"d{j}", json.dumps(a), None, True, "", gold=gold,
                           extra={"samples": [json.dumps(a)] * 3 + [json.dumps({"x": "1", "y": "0"})] * 2,
                                  "n_samples": 5, "unit_confidence": {"x": 1.0, "y": 0.6}}))
        add(model, "verbalized_numeric", recs)
        add(model, "self_consistency", sc)
        add(model, "single_call", [_rec(r["item_id"], r["answer"], 0.3, r["correct"], "", gold=gold,
                                        extra={"conf_tl": 0.3, "unit_conf_tl": {"x": 0.95, "y": 0.4},
                                               "unit_conf_vn": {"x": 0.9, "y": 0.8}}) for r in recs])
    cells = S.build_cells(sel, preds)
    c = cells[("Llama-3.3-70B", "newextract")]
    assert np.allclose(c.feats["s1_tl"], [0.95, 0.4] * n) and np.allclose(c.feats["s1_vn"], [0.9, 0.8] * n)
    assert "s1_vc" not in c.feats and S.tier_applies(c, "T0-single")
    assert len(c.correct) == 2 * n and c.unit[:2] == ["x", "y"]
    assert np.allclose(c.feats["sc"], [1.0, 0.6] * n)  # x: 5/5 samples agree; y: 3/5
    assert list(c.feats["x_Llama-3.1-8B"]) == [1.0] * (2 * n)
    assert c.group[:2] == ["x", "y"] and c.text["ia"][1].startswith("y = ")
    S.attach_knn(cells, stub_embed)
    assert "knn_in" in c.feats
    # y-field errors are on 'beta' documents: kNN within the y group finds them
    ymask = np.array([u == "y" for u in c.unit])
    assert K.auroc(c.feats["knn_in"][ymask], c.y[ymask]) > 0.9
