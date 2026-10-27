"""analysis/stacking.py: pure helpers and a synthetic two-model cell (no network, no results/ reads)."""

import json
import math

import numpy as np

from analysis import stacking as S


def test_read_jsonl_tolerates_torn_lines(tmp_path):
    p = tmp_path / "x.jsonl"
    p.write_text('{"a": 1}\n\n{"a": 2}\n{"a": 3, "b"', encoding="utf-8")  # torn trailing line
    assert S.read_jsonl_tolerant(p) == [{"a": 1}, {"a": 2}]


def test_exec_signatures_and_code_agreement():
    from tasks.humanevalplus import SIG, SIG_KIND, ExecCache
    k1, k2 = ExecCache.key(SIG_KIND, "t", "a"), ExecCache.key(SIG_KIND, "t", "b")
    rows = [{"key": k1, "kind": SIG_KIND, "status": "ok", "stdout": SIG + "f" * 64},
            {"key": k2, "kind": SIG_KIND, "status": "timeout", "stdout": ""},
            {"key": "zz", "kind": "test", "status": "ok", "stdout": "__CM_PASS__"}]
    sigs = S.exec_signatures(rows)
    assert sigs == {k1: "f" * 64, k2: "RUN_FAILED"}
    assert S.code_sig(sigs, "t", "a") == "f" * 64 and S.code_sig(sigs, "t", "c") is None
    assert S.agree_code("x", None, "x", None) is True          # same text
    assert S.agree_code("x", "s1", "y", "s1") is True          # same behaviour
    assert S.agree_code("x", "s1", "y", "s2") is False
    assert S.agree_code("x", None, "y", "s2") is None          # undecidable without running code
    assert S.agree_code(None, None, "y", "s2") is False


def test_aligned_and_ranks():
    assert S.aligned(True, 0.8) == 0.8 and S.aligned(False, 0.8) == -0.8
    assert S.aligned(False, None) == -0.5 and math.isnan(S.aligned(None, 0.9))
    r = S.pct_rank(np.array([3.0, 1.0, np.nan, 1.0]))
    assert r[1] == r[3] == 0.25 and r[0] == 1.0 and math.isnan(r[2])  # tied pair shares mean rank 1.5 of 3


def test_logreg_learns_direction_and_handles_one_class():
    rng = np.random.default_rng(0)
    x = rng.normal(size=400)
    y = (x + 0.5 * rng.normal(size=400) > 0).astype(float)
    w = S.fit_logreg(np.column_stack([x, rng.normal(size=400)]), y)
    assert w[1] > 1.0 and abs(w[2]) < 0.5
    p = S.predict_logreg(w, np.array([[2.0, 0.0], [-2.0, 0.0]]))
    assert p[0] > 0.8 > 0.2 > p[1]
    w1 = S.fit_logreg(np.ones((5, 2)), np.ones(5))
    assert S.predict_logreg(w1, np.zeros((1, 2)))[0] > 0.99


def test_item_folds_are_item_disjoint_and_balanced():
    f = S.item_folds(["a", "b", "c", "d", "e", "a", "b"], k=5, seed=1)
    assert sorted(f) == list("abcde") and sorted(f.values()) == [0, 1, 2, 3, 4]
    assert S.item_folds(list("abcde"), 5, 1) == f


def test_dominated_uses_common_models():
    pts = [{"name": "cheap_good", "usd": 1.0, "auroc": 0.8}, {"name": "pricey_bad", "usd": 2.0, "auroc": 0.7},
           {"name": "pricey_best", "usd": 3.0, "auroc": 0.9}, {"name": "tie", "usd": 1.0, "auroc": 0.8}]
    assert S.dominated(pts) == {"pricey_bad"}
    # per-model: q looks cheaper only because it lacks the expensive model; on common models it is not
    p = {"name": "p", "_per": {"m1": (0.8, 0, 1.0, 1), "m2": (0.8, 0, 10.0, 1)}}
    q = {"name": "q", "_per": {"m1": (0.7, 0, 2.0, 1)}}
    assert S.dominated([p, q]) == {"q"}


def test_binary_summary():
    s = S.binary_summary([1, 1, 0, None], [True, False, False, True])
    assert s["agree_share"] == 0.5 and s["agree_acc"] == 0.5 and s["disagree_acc"] == 0.0
    assert s["coverage_known"] == 0.75


def _rec(item, answer, conf, correct, extra=None, usage=None):
    return {"item_id": item, "answer": answer, "confidence": conf, "correct": correct, "gold": "g",
            "extra": extra or {}, "usage": usage or {"n_calls": 1, "input_tokens": 100, "output_tokens": 10}}


def test_build_cells_label_task_synthetic(monkeypatch):
    monkeypatch.setattr(S, "EXEC_CACHES", {})
    big, small = "deepinfra/meta-llama/Llama-3.3-70B-Instruct-Turbo", "deepinfra/meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo"
    items = [f"i{j}" for j in range(6)]
    gold = ["a", "b", "c", "a", "b", "c"]
    ans_big = ["a", "b", "c", "a", "x", "y"]          # wrong on i4, i5
    ans_small = ["a", "b", "z", "a", "x", "w"]        # agrees with big on i0, i1, i3, i4
    preds, sel = {}, {}

    def add(model, method, recs):
        rid = f"{model}-{method}"
        sel[(S.MODELS[model], "banking77", method)] = {"run_id": rid, "auroc": 0.7, "auroc_note": None}
        preds[rid] = recs
    for model, ans in ((big, ans_big), (small, ans_small)):
        add(model, "verbalized_numeric",
            [_rec(i, a, 0.9, a == g) for i, a, g in zip(items, ans, gold)])
        add(model, "token_logprobs",  # disagrees with VN on i5 only
            [_rec(i, a if i != "i5" else "q", 0.6, a == g) for i, a, g in zip(items, ans, gold)])
        add(model, "self_consistency",
            [_rec(i, a, 0.6, a == g, {"samples": [a, a, a, "q", None], "n_samples": 5},
                  {"n_calls": 5, "input_tokens": 500, "output_tokens": 50}) for i, a, g in zip(items, ans, gold)])
        add(model, "p_true",
            [_rec(i, a, 0.5, a == g, usage={"n_calls": 1, "n_calls_reused": 1, "input_tokens": 50,
                                            "output_tokens": 5}) for i, a, g in zip(items, ans, gold)])
    cells = S.build_cells(sel, preds)
    c = cells[("Llama-3.3-70B", "banking77")]
    assert c.correct == [True, True, True, True, False, False] and c.n_errors == 2
    assert list(c.feats["x_Llama-3.1-8B"]) == [1, 1, 0, 1, 1, 0]
    assert c.notes["cheap_checker"] == "Llama-3.1-8B" and list(c.feats["x_cheap"]) == list(c.feats["x_vote"])
    assert list(c.feats["tl"]) == [0.6] * 5 + [-0.6] and list(c.feats["tl_agree"]) == [1] * 5 + [0]
    assert np.allclose(c.feats["sc"], 0.6)  # 3 of 5 samples agree with the VN answer
    assert c.cost["self_consistency"]["calls"] == 5
    # cheap checker for the small model = the only other model
    assert cells[("Llama-3.1-8B", "banking77")].notes["cheap_checker"] == "Llama-3.3-70B"
    # tier cost: VN + TL + VC (absent) + checker VN call
    tc = S.tier_cost(cells, c, "T1-xmodel")
    assert tc["calls"] == 3
    assert math.isclose(S.method_cost(c, "p_true")["calls"], 2)
    # stacking runs and returns one confidence per unit
    st = S.stack_within(c, ["vn", "tl", "x_cheap"])
    assert len(st) == 6 and all(0 <= v <= 1 for v in st)
    assert S.stack_within(c, ["vn"]) == [0.5] * 6  # one constant feature: used as is
    lomo = S.stack_transfer([cells[("Llama-3.1-8B", "banking77")]], c, ["tl", "x_cheap"], item_disjoint=True)
    assert len(lomo) == 6


def test_bfcl_units_and_sc_share():
    from tasks.bfcl import call_key
    call = {"name": "f", "arguments": {"x": "New York"}}
    k = call_key(call)
    samples = [json.dumps([call]), json.dumps([{"name": "f", "arguments": {"x": "new york"}}]),
               json.dumps([{"name": "g", "arguments": {}}]), None, None]
    share, fb = S.sc_share("calls", {"extra": {"samples": samples, "n_samples": 5}}, k, None, None, None, {})
    assert share == 0.4 and not fb  # BFCL standardization makes the first two equivalent
    share, _ = S.sc_share("fields", {"extra": {"votes": {"total": {"9.00": 3}}, "n_samples": 5}}, "9.00", "total",
                          None, None, {})
    assert share == 0.6
