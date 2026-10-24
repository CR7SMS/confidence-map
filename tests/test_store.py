import pytest

from harness import metrics as M
from harness import store
from harness.migrate_results import diff


def _run(run_id="banking77-k5-s0__vn__m__v1__n4_seed0", conf=(0.9, 0.6, 0.9, 0.3), extra=True, **meta_kw):
    meta = {"run_id": run_id, "task": "banking77", "agent_type": "classifier", "method": "vn", "model": "m",
            "prompt_version": "v1", "seed": 0, "n_requested": len(conf), "complete": True, "temperature": 0.0,
            "method_options": {}, "variant": "banking77-k5-s0", "k": 5, "n_labels_dataset": 77, "subset_id": 0,
            "label_subsampled": True, "label_selection": "random", "labels": ["a", "b", "c", "d", "e"],
            "model_versions": ["m-1"], "usd": None, "generated_at": "2026-10-17T00:00:00+00:00", **meta_kw}
    recs = []
    for i, c in enumerate(conf):
        r = {"key": f"banking77-k5-s0|vn|m|{i}|v1", "task": "banking77", "task_variant": "banking77-k5-s0",
             "method": "vn", "model": "m", "item_id": str(i), "prompt_version": "v1", "input": f"msg {i} ünï",
             "gold": "a", "answer": "a" if i % 2 == 0 else None, "raw_answer": "a" if i % 2 == 0 else "zz",
             "confidence": c, "correct": i % 2 == 0, "parse_ok": i % 2 == 0,
             "parse_errors": [] if i % 2 == 0 else ["answer not a valid option: 'zz'"],
             "raw": [f'{{"label": "a", "confidence": {round(c * 100)}}}'],
             "usage": {"n_calls": 1, "input_tokens": 10, "output_tokens": 5, "latency_s": 0.25},
             "client": {"provider": "x"}, "timestamp": "2026-10-17T00:00:00+00:00"}
        if extra:
            r["extra"] = {"votes": {"a": 1}}
        recs.append(r)
    return meta, M.compute_all(recs), recs


def test_round_trip_both_tables(tmp_path):
    meta, m, recs = _run()
    store.save_run(meta, m, recs, tmp_path)
    assert store.load_predictions(tmp_path)[meta["run_id"]] == recs  # same records, same order
    (d,) = store.load_runs(tmp_path)
    assert diff(d["metrics"], m) == [] and diff(d["meta"], {**meta, "label_set_stats": None, "task_config": None}) == []  # absent -> None
    row = store.load_run_rows(tmp_path)[0]
    assert row["cov_at_p95"] == m["coverage_at_precision"][0]["coverage"] and row["calls"] == 4
    assert row["selection"] == "random" and row["subset"] == 0 and row["n"] == 4 and row["usd"] is None


def test_upsert_replaces_rows_and_delete(tmp_path):
    a = _run("a__vn__m__v1__n4_seed0")
    b = _run("b__vn__m__v1__n4_seed0")
    store.save_runs([a, b], tmp_path)
    a2 = _run("a__vn__m__v1__n4_seed0", conf=(0.5, 0.5))  # re-run with fewer items
    store.save_run(*a2, results_dir=tmp_path)
    preds = store.load_predictions(tmp_path)
    assert {k: len(v) for k, v in preds.items()} == {"a__vn__m__v1__n4_seed0": 2, "b__vn__m__v1__n4_seed0": 4}
    assert [r["meta"]["run_id"] for r in store.load_runs(tmp_path)] == ["a__vn__m__v1__n4_seed0",
                                                                         "b__vn__m__v1__n4_seed0"]
    store.delete_runs(["a__vn__m__v1__n4_seed0"], tmp_path)
    assert list(store.load_predictions(tmp_path)) == ["b__vn__m__v1__n4_seed0"]
    assert len(store.load_run_rows(tmp_path)) == 1


def test_old_records_and_calibration_notes(tmp_path):
    meta, m, recs = _run(extra=False, label_set_stats={"k": 5, "pairs_with_errors": 0})
    m["calibrated"] = {"folds": 2, "seed": 0, "platt": {"note": "too few scored items"},
                       "isotonic": {"note": "too few scored items"}}
    m["auroc"], m["auroc_note"] = None, "undefined: constant confidence"
    store.save_run(meta, m, recs, tmp_path)
    assert store.load_predictions(tmp_path)[meta["run_id"]] == recs  # no "extra" key comes back
    (d,) = store.load_runs(tmp_path)
    assert d["metrics"]["calibrated"]["platt"] == {"note": "too few scored items"}
    assert d["metrics"]["auroc"] is None and d["metrics"]["auroc_note"] == "undefined: constant confidence"
    assert d["meta"]["label_set_stats"] == {"k": 5, "pairs_with_errors": 0}


def test_unknown_fields_are_rejected(tmp_path):
    meta, m, recs = _run()
    with pytest.raises(ValueError, match="no column"):
        store.save_run({**meta, "new_meta": 1}, m, recs, tmp_path)
    with pytest.raises(ValueError, match="no column"):
        store.save_run(meta, m, [{**recs[0], "surprise": 1}], tmp_path)


def test_diff_tolerance():
    assert diff({"a": [1.0, {"b": 0.1 + 0.2}]}, {"a": [1, {"b": 0.3}]}) == []
    assert diff({"a": True}, {"a": 1}) and diff({"a": 0.3}, {"a": 0.3001}) and diff({"a": 1}, {"b": 1})
