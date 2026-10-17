import math

from harness import metrics as M
from methods.base import extract_json_object
from methods.verbalized_numeric import parse_confidence


def test_accuracy_and_brier():
    assert M.accuracy([1, 0, 1, 1]) == 0.75
    assert math.isclose(M.brier([1.0, 0.0], [1, 0]), 0.0)
    assert math.isclose(M.brier([0.5, 0.5], [1, 0]), 0.25)


def test_auroc_perfect_inverse_and_ties():
    assert M.auroc([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0])[0] == 1.0
    assert M.auroc([0.1, 0.2, 0.8, 0.9], [1, 1, 0, 0])[0] == 0.0
    # one tie between a correct and an incorrect item counts 0.5
    assert math.isclose(M.auroc([0.9, 0.5, 0.5, 0.1], [1, 1, 0, 0])[0], (1 + 1 + 0.5 + 1) / 4)


def test_auroc_undefined_cases():
    v, note = M.auroc([0.9, 0.8], [1, 1])
    assert v is None and "one class" in note
    v, note = M.auroc([0.7, 0.7, 0.7], [1, 0, 1])
    assert v is None and "constant" in note


def test_ece_perfect_and_overconfident():
    # 10 items at 0.8 confidence, 8 correct -> perfectly calibrated
    assert math.isclose(M.ece([0.8] * 10, [1] * 8 + [0] * 2), 0.0, abs_tol=1e-12)
    # all 0.95, half correct -> ECE 0.45
    assert math.isclose(M.ece([0.95] * 4, [1, 0, 1, 0]), 0.45)
    # 1.0 lands in the last bin, not out of range
    rows = M.bucket_table([1.0, 0.0], [1, 0], 10, "uniform")
    assert [r["bucket"] for r in rows] == [0, 9]


def test_quantile_buckets_keep_ties_together():
    conf = [0.9] * 6 + [0.5, 0.6, 0.7, 0.8]
    rows = M.bucket_table(conf, [1] * 10, 10, "quantile")
    assert sum(r["n"] for r in rows) == 10
    assert rows[-1]["n"] == 6 and rows[-1]["lo"] == rows[-1]["hi"] == 0.9


def test_monotonicity():
    rows = [{"accuracy": a} for a in (0.2, 0.5, 0.4, 0.9)]
    assert M.monotonicity(rows) == {"monotonic": False, "n_inversions": 1, "n_buckets": 4}


def test_risk_coverage():
    conf = [0.99, 0.95, 0.9, 0.6, None]
    correct = [1, 1, 0, 1, 0]
    curve = M.risk_coverage_curve(conf, correct)
    assert [p["threshold"] for p in curve] == [0.99, 0.95, 0.9, 0.6]
    c95 = M.coverage_at_precision(curve, 0.95)
    assert c95["coverage"] == 2 / 5 and c95["threshold"] == 0.95  # None counts in denominator
    c70 = M.coverage_at_precision(curve, 0.70)
    assert c70["coverage"] == 4 / 5 and c70["threshold"] == 0.6
    none = M.coverage_at_precision(M.risk_coverage_curve([0.9], [0]), 0.95)
    assert none["coverage"] == 0.0 and none["threshold"] is None


def test_compute_all_all_correct():
    recs = [{"correct": True, "confidence": 0.9, "parse_ok": True, "answer": "x",
             "usage": {"n_calls": 1, "input_tokens": 10, "output_tokens": 5, "latency_s": 0.5}}] * 3
    m = M.compute_all(recs)
    assert m["accuracy"] == 1.0 and m["auroc"] is None
    assert m["coverage_at_precision"][0]["coverage"] == 1.0


def test_parse_confidence():
    assert parse_confidence(87) == (0.87, None)
    assert parse_confidence("87%") == (0.87, None)
    assert parse_confidence(0.87)[0] == 0.87 and parse_confidence(0.87)[1] is not None
    assert parse_confidence(150)[0] == 1.0
    assert parse_confidence(None)[0] is None
    assert parse_confidence("high")[0] is None


def test_extract_json_object():
    assert extract_json_object('```json\n{"label": "a", "confidence": 90}\n```') == {"label": "a", "confidence": 90}
    assert extract_json_object('Sure! {"label": "a"} done') == {"label": "a"}
    assert extract_json_object("no json") is None
