import math

import numpy as np

from analysis.aggregate import aggregate_by_k, fmt_summary, pick_runs, summarize
from analysis.confusability import mean_pairwise_cosine
from harness import metrics as M
from methods.self_consistency import majority_vote
from methods.token_logprobs import sequence_prob
from methods.verbalized_categorical import parse_level
from tasks.base import Item
from tasks.intent import balanced_order


# ---------------------------------------------------------------- methods

def test_majority_vote_basic_tie_and_invalid():
    assert majority_vote(["a", "a", "b", "a", "c"])[:3] == ("a", 0.6, False)
    # tie a/b (2 each): first appearance wins, agreement 2/5, tie flagged
    ans, conf, tie, votes = majority_vote(["b", "a", "a", "b", None])
    assert ans == "b" and conf == 0.4 and tie and votes == {"b": 2, "a": 2}
    # invalid answers count in the denominator but cannot win
    assert majority_vote([None, None, "a", None, None])[:2] == ("a", 0.2)
    assert majority_vote([None, None])[:2] == (None, 0.0)


def test_parse_level():
    assert parse_level("High")[:2] == (0.9, "High")
    assert parse_level(" medium. ")[:2] == (0.6, "Medium")
    assert parse_level("LOW")[0] == 0.3
    assert parse_level("very high")[0] is None and parse_level(None)[2] == "confidence missing"


def test_sequence_prob():
    lp = [{"logprob": math.log(0.5)}, {"logprob": math.log(0.8)}]
    assert math.isclose(sequence_prob(lp), 0.4)


# ---------------------------------------------------------------- metrics

def test_accuracy_by_confidence_value():
    rows = M.accuracy_by_confidence_value([0.9, 0.9, 0.6, 0.3], [1, 0, 1, 0])
    assert rows == [{"confidence": 0.9, "n": 2, "accuracy": 0.5},
                    {"confidence": 0.6, "n": 1, "accuracy": 1.0},
                    {"confidence": 0.3, "n": 1, "accuracy": 0.0}]
    assert M.accuracy_by_confidence_value(list(np.linspace(0, 1, 20)), [1] * 20) is None


def test_isotonic_is_monotone_and_pools_violators():
    f = M.isotonic_fit([0.1, 0.2, 0.3, 0.4], [0, 1, 0, 1])
    out = f([0.1, 0.2, 0.3, 0.4])
    assert list(out) == [0.0, 0.5, 0.5, 1.0]
    assert f([0.0])[0] == 0.0 and f([0.35])[0] == 0.5 and f([0.99])[0] == 1.0  # step function


def test_platt_maps_overconfident_scores_down():
    conf = [0.99] * 50 + [0.6] * 50
    correct = [1] * 35 + [0] * 15 + [1] * 10 + [0] * 40  # 70% at .99, 20% at .6
    f = M.platt_fit(conf, correct)
    hi, lo = f([0.99, 0.6])
    assert 0.6 < hi < 0.8 and 0.1 < lo < 0.3 and f.params["a"] > 0


def test_crossfit_keeps_none_and_never_uses_own_label():
    conf = [0.9, None, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3]
    correct = [1, 0, 1, 1, 0, 1, 0, 0]
    cal, note = M.crossfit_calibrate(conf, correct, "isotonic", folds=2, seed=0)
    assert note is None and cal[1] is None and all(0 <= c <= 1 for c in cal if c is not None)
    assert M.crossfit_calibrate([0.5, 0.6], [1, 0], "platt")[0] is None  # too few items


def test_calibration_fixes_ece_of_overconfident_scores():
    rng = np.random.default_rng(0)
    conf = list(rng.choice([0.95, 1.0], 400))
    correct = list((rng.random(400) < np.where(np.array(conf) == 1.0, 0.85, 0.6)).astype(int))
    raw = M.ece(conf, correct)
    cal = M.calibrated_metrics([{"correct": y, "confidence": c} for c, y in zip(conf, correct)])
    assert cal["platt"]["ece"] < raw / 2 and cal["isotonic"]["ece"] < raw / 2


def test_compute_all_has_new_fields():
    recs = [{"correct": c, "confidence": p, "parse_ok": True, "answer": a,
             "usage": {"n_calls": 1, "n_calls_reused": 1, "input_tokens": 10, "output_tokens": 5, "latency_s": 0.5}}
            for c, p, a in [(1, 0.9, "x"), (0, 0.6, None), (1, 0.9, "y"), (0, 0.3, "z")]]
    m = M.compute_all(recs)
    assert m["invalid_rate"] == 0.25 and m["cost"]["avg_calls_total"] == 2
    assert m["accuracy_by_confidence_value"][0] == {"confidence": 0.9, "n": 2, "accuracy": 1.0}
    assert "platt" in m["calibrated"]


# ---------------------------------------------------------------- aggregation

def _row(variant, k, sub, n, nreq, auroc, complete=True, method="vn", model="g", task="banking77"):
    return {"task": task, "variant": variant, "k": k, "subset_id": sub, "method": method, "model": model,
            "n": n, "n_requested": nreq, "complete": complete, "auroc": auroc}


def test_summarize_and_fmt():
    s = summarize([0.5, None, 0.7])
    assert s == {"mean": 0.6, "min": 0.5, "max": 0.7, "n": 2}
    assert summarize([None])["mean"] is None
    assert fmt_summary(s) == "0.600 [0.500–0.700]" and fmt_summary(summarize([0.5])) == "0.500"
    assert fmt_summary(s, pct=True) == "60% [50%–70%]"


def test_pick_runs_prefers_most_items_within_cap():
    rows = [_row("b-k5-s0", 5, 0, 50, 50, 0.7), _row("b-k5-s0", 5, 0, 100, 100, 0.8),
            _row("b-k5-s0", 5, 0, 200, 200, 0.9), _row("b-k5-s0", 5, 0, 60, 100, 0.5, complete=False)]
    picked = pick_runs(rows, n_cap=100)
    assert len(picked) == 1 and picked[0]["auroc"] == 0.8
    assert pick_runs(rows, n_exact=200)[0]["auroc"] == 0.9


def test_aggregate_by_k_groups_subsets():
    rows = [_row("b-k5-s0", 5, 0, 100, 100, 0.6), _row("b-k5-s1", 5, 1, 100, 100, 0.8),
            _row("b-k5-s2", 5, 2, 90, 100, None, complete=False), _row("b", 77, None, 100, 100, 0.7)]
    agg = aggregate_by_k(rows, ["auroc"])
    assert [a["k"] for a in agg] == [5, 77]
    a5 = agg[0]
    assert a5["n_subsets"] == 3 and not a5["all_complete"]
    assert math.isclose(a5["auroc"]["mean"], 0.7) and a5["auroc"]["n"] == 2  # None excluded
    assert a5["items_per_subset"] == {"mean": 290 / 3, "min": 90.0, "max": 100.0, "n": 3}


# ---------------------------------------------------------------- tasks / confusability

def test_balanced_order_round_robin_and_nested():
    items = [Item(id=str(i), input="", gold=g) for i, g in enumerate("aaaabbbbcc")]
    order = balanced_order(items, seed=0)
    assert sorted(i.id for i in order) == sorted(i.id for i in items)
    assert len({i.gold for i in order[:3]}) == 3  # first round has one item per label
    assert [i.gold for i in order[6:]] == [g for g in [i.gold for i in order[6:]] if g != "c"]  # c exhausted
    assert balanced_order(items, seed=0)[:5] == order[:5]


def test_label_subsets_are_seeded_and_valid():
    from tasks import get_task
    t = get_task("banking77", k=5, subset=1)
    assert t.labels == get_task("banking77", k=5, subset=1).labels and len(t.labels) == 5
    assert t.labels != get_task("banking77", k=5, subset=0).labels
    assert t.variant == "banking77-k5-s1" and get_task("banking77", k=77).variant == "banking77"
    items = t.load_items(20, 0)
    assert all(it.gold in t.labels for it in items)
    other = next(lab for lab in t.all_labels if lab not in t.labels)
    assert t.normalize_answer(other) is None  # valid full-set label, but not in the subset
    p = t.build_prompt(items[0])
    assert "exactly one of the following 5 intent labels" in p and other not in p


def test_full_banking77_prompt_unchanged():
    from tasks import get_task
    t = get_task("banking77")
    p = t.build_prompt(Item(id="0", input="hi", gold="x"))
    assert p.startswith("You are a customer-support intent classifier for a bank.\n"
                        "Classify the customer message into exactly one of the following 77 intent labels.")
    assert p.endswith('Customer message:\n"""hi"""')


def test_aggregate_by_k_extra_keys_split_selection():
    rows = [{**_row("b-k10-easy-s0", 10, 0, 100, 100, 0.6), "selection": "easy"},
            {**_row("b-k10-hard-s0", 10, 0, 100, 100, 0.8), "selection": "hard"},
            {**_row("b-k10-s0", 10, 0, 100, 100, 0.7), "selection": "random"}]
    assert len(aggregate_by_k(rows, ["auroc"])) == 1
    agg = aggregate_by_k(rows, ["auroc"], extra_keys=("selection",))
    assert [a["selection"] for a in agg] == ["easy", "hard", "random"]
    assert agg[1]["auroc"]["mean"] == 0.8


def test_easy_hard_selection_greedy():
    from itertools import combinations as comb

    from analysis import label_sets as LS
    labs = list("abcdef")
    conf = {frozenset("ab"): 0.5, frozenset("bc"): 0.4, frozenset("ac"): 0.3, frozenset("de"): 0.01}
    scores = {frozenset(p): {"score": conf.get(frozenset(p), 0.0), "rate": conf.get(frozenset(p), 0.0),
                             "errors": int(frozenset(p) in conf), "cosine": 0.0} for p in comb(labs, 2)}
    assert LS.select_hard(labs, 3, scores, []) == ["a", "b", "c"]
    # the second hard subset must not reuse a seed pair already inside an earlier subset
    assert LS.select_hard(labs, 2, scores, [["a", "b", "c"]]) == ["d", "e"]
    easy = LS.select_easy(labs, 3, scores, "seed")
    assert all(scores[frozenset(p)]["score"] == 0 for p in comb(easy, 2))
    frozen = {"pair_confusion": {"a|b": 0.5}}
    assert math.isclose(LS.mean_pair_confusion(["a", "b", "c"], frozen), 0.5 / 3)


def test_easy_hard_task_variant_and_holdout():
    from analysis.label_sets import path_for
    from tasks import get_task
    if not path_for("banking77").exists():
        return
    t = get_task("banking77", k=10, subset=0, selection="hard")
    assert t.variant == "banking77-k10-hard-s0" and t.k == 10
    hold = t._label_set["holdout_item_ids"]
    items = t.load_items(100, 0)
    assert len(items) == 100 and not any(it.id in hold for it in items)
    assert all(it.gold in t.labels for it in items)
    assert get_task("banking77", k=10, subset=0).variant == "banking77-k10-s0"  # random unchanged


def test_mean_pairwise_cosine():
    v = [np.array([1.0, 0]), np.array([0, 1.0]), np.array([1.0, 1.0])]
    assert math.isclose(mean_pairwise_cosine(v), (0 + 2 * (1 / math.sqrt(2))) / 3)
    assert mean_pairwise_cosine(v[:1]) is None


def test_bare_403_is_transient_but_real_403_is_not():
    from models.base import TransientError, classify_error
    assert isinstance(classify_error(Exception('Error code: 403')), TransientError)
    e = Exception("Error code: 403 - {'error': {'message': 'You are not allowed to request logprobs'}}")
    assert classify_error(e) is e

