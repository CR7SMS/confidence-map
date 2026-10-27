"""The two results tables (all runs in one place, no per-run folders).

- results/predictions.parquet: one row per (run, item). Run-identifying
  columns (RUN_COLS) followed by the per-item record fields that run.py
  builds. Nested fields (raw, usage, extra, client, parse_errors, raw_answer)
  are stored as JSON text. Row order within a run is the run's item order
  (the cross-fitted calibration depends on it).
- results/runs.csv: one row per run: run metadata (META_COLS), a few
  headline columns derived for reading (DERIVED_COLS, ignored on load), and
  every field of metrics.compute_all(): scalars as columns, `cost.*` and
  `buckets_*_monotonicity.*` flattened with a dot, everything else
  (bucket tables, curves, histogram, calibrated) as JSON text.

save_runs() upserts by run_id: re-saving a run replaces its rows in both
tables. load_runs() returns {"meta": ..., "metrics": ...} per run, the same
shape as the old results/<run_id>/metrics.json.
"""

from __future__ import annotations

import csv
import json
import os
import re
from pathlib import Path
from typing import Any, Iterable

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
SCRATCH_DIR = RESULTS_DIR / "_scratch"  # gitignored; per-run reports rendered on demand
PREDICTIONS = "predictions.parquet"
RUNS = "runs.csv"

# ---------------------------------------------------------------- predictions

RUN_COLS = ["run_id", "task", "variant", "k", "selection", "subset", "method", "method_config", "model",
            "prompt_version", "n", "seed"]
# per-item record fields (run.py), minus those already in RUN_COLS (task, method, model,
# prompt_version are identical; task_variant == variant)
ITEM_COLS = ["key", "item_id", "input", "gold", "answer", "raw_answer", "confidence", "correct", "parse_ok",
             "parse_errors", "raw", "usage", "extra", "client", "timestamp"]
JSON_ITEM_COLS = {"raw_answer", "parse_errors", "raw", "usage", "extra", "client"}
RECORD_ORDER = ["key", "task", "task_variant", "method", "model", "item_id", "prompt_version", "input", "gold",
                "answer", "raw_answer", "confidence", "correct", "parse_ok", "parse_errors", "raw", "usage", "extra",
                "client", "timestamp"]

_INT = {"k", "subset", "n", "seed"}
_FLOAT = {"confidence"}
_BOOL = {"correct", "parse_ok"}
SCHEMA = pa.schema([(c, pa.int64() if c in _INT else pa.float64() if c in _FLOAT else pa.bool_() if c in _BOOL
                     else pa.string()) for c in RUN_COLS + ITEM_COLS])


def _dumps(v: Any) -> str:
    return json.dumps(v, ensure_ascii=False)


def run_columns(meta: dict) -> dict[str, Any]:
    """The run-identifying prediction columns for a run's metadata."""
    return {"run_id": meta["run_id"], "task": meta["task"], "variant": meta.get("variant") or meta["task"],
            "k": meta.get("k"), "selection": meta.get("label_selection") or "random",
            "subset": meta.get("subset_id"), "method": meta["method"],
            "method_config": _dumps(meta.get("method_options") or {}), "model": meta["model"],
            "prompt_version": meta["prompt_version"], "n": meta["n_requested"], "seed": meta["seed"]}


def prediction_rows(meta: dict, records: list[dict]) -> list[dict]:
    rc = run_columns(meta)
    rows = []
    for rec in records:
        for c in ("task", "method", "model", "prompt_version"):
            if rec.get(c, rc[c]) != rc[c]:
                raise ValueError(f"{meta['run_id']}: record {c}={rec.get(c)!r} != run {rc[c]!r}")
        if rec.get("task_variant", rc["variant"]) != rc["variant"]:
            raise ValueError(f"{meta['run_id']}: record task_variant {rec['task_variant']!r} != {rc['variant']!r}")
        unknown = set(rec) - set(RECORD_ORDER)
        if unknown:
            raise ValueError(f"{meta['run_id']}: record fields {sorted(unknown)} have no column in {PREDICTIONS}")
        for c in ("gold", "answer"):
            if rec.get(c) is not None and not isinstance(rec[c], str):
                raise ValueError(f"{meta['run_id']}: non-string {c} {rec[c]!r}; give it a JSON column first")
        row = dict(rc)
        for c in ITEM_COLS:
            v = rec.get(c)
            row[c] = (None if v is None else _dumps(v)) if c in JSON_ITEM_COLS else v
        rows.append(row)
    return rows


def record_from_row(row: dict) -> dict:
    """Inverse of prediction_rows(): the record as run.py / metrics.compute_all() see it."""
    rec = {c: row[c] for c in ("task", "method", "model", "prompt_version")}
    rec["task_variant"] = row["variant"]
    for c in ITEM_COLS:
        v = row[c]
        rec[c] = (None if v is None else json.loads(v)) if c in JSON_ITEM_COLS else v
    if rec["extra"] is None:  # old pilot records had no extra field
        del rec["extra"]
    return {c: rec[c] for c in RECORD_ORDER if c in rec}


def _write_parquet(table: pa.Table, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    pq.write_table(table, tmp, compression="zstd")
    os.replace(tmp, path)


def load_prediction_rows(results_dir: Path = RESULTS_DIR, run_id: str | None = None) -> list[dict]:
    path = Path(results_dir) / PREDICTIONS
    if not path.exists():
        return []
    t = pq.read_table(path, filters=None if run_id is None else [("run_id", "=", run_id)])
    return t.to_pylist()


def load_predictions(results_dir: Path = RESULTS_DIR, run_id: str | None = None) -> dict[str, list[dict]]:
    """run_id -> records (in item order)."""
    out: dict[str, list[dict]] = {}
    for row in load_prediction_rows(results_dir, run_id):
        out.setdefault(row["run_id"], []).append(record_from_row(row))
    return out


# ---------------------------------------------------------------- runs

# metrics.json "meta" key -> runs.csv column (others keep their name)
META_RENAME = {"subset_id": "subset", "label_selection": "selection", "method_options": "method_config",
               "n_requested": "n", "generated_at": "timestamp"}
META_COLS = ["run_id", "task", "variant", "agent_type", "k", "selection", "subset", "n_labels_dataset",
             "label_subsampled", "method", "method_config", "model", "prompt_version", "seed", "n", "complete",
             "temperature", "model_versions", "labels", "label_set_stats", "usd", "timestamp",
             "task_config"]  # task_config: non-intent task settings (e.g. RewardBench sampling/length filter)
METRIC_RENAME = {"n": "n_scored"}
# headline columns for people reading the CSV (recomputed on save, ignored on load)
DERIVED_COLS = ["cov_at_p95", "thr_at_p95", "cov_at_p90", "thr_at_p90", "ece_platt", "ece_isotonic", "calls"]
FLATTEN = ("cost", "buckets_uniform_monotonicity", "buckets_quantile_monotonicity")
STR_COLS = {"run_id", "task", "variant", "agent_type", "selection", "method", "model", "prompt_version",
            "timestamp", "auroc_note", "unit"}
_INT_RE = re.compile(r"-?\d+")


def _cov(cov_list, t):
    for c in cov_list or []:
        if abs(c["target_precision"] - t) < 1e-9:
            return c
    return {}


def run_row(meta: dict, m: dict) -> dict[str, Any]:
    """Flatten one run (metadata + compute_all() metrics) into a runs.csv row."""
    row: dict[str, Any] = {}
    for k, v in meta.items():
        if META_RENAME.get(k, k) not in META_COLS:
            raise ValueError(f"meta key {k!r} has no column in {RUNS}; add it to store.META_COLS")
        row[META_RENAME.get(k, k)] = v
    row["selection"] = row.get("selection") or "random"
    row["method_config"] = row.get("method_config") or {}
    cal = m.get("calibrated") or {}
    row.update({
        "cov_at_p95": _cov(m["coverage_at_precision"], 0.95).get("coverage"),
        "thr_at_p95": _cov(m["coverage_at_precision"], 0.95).get("threshold"),
        "cov_at_p90": _cov(m["coverage_at_precision"], 0.90).get("coverage"),
        "thr_at_p90": _cov(m["coverage_at_precision"], 0.90).get("threshold"),
        "ece_platt": (cal.get("platt") or {}).get("ece"),
        "ece_isotonic": (cal.get("isotonic") or {}).get("ece"),
        # cost is per item; structured tasks score n units over n_items items
        "calls": (round(m["cost"]["avg_calls"] * (m.get("n_items") or m["n"]))
                  if m["cost"].get("avg_calls") is not None else None),
    })
    for k, v in m.items():
        if k in FLATTEN and isinstance(v, dict):
            for k2, v2 in v.items():
                row[f"{k}.{k2}"] = v2
        else:
            row[METRIC_RENAME.get(k, k)] = v
    return row


def _cell(v: Any) -> Any:
    if isinstance(v, (dict, list)):
        return _dumps(v)
    return "" if v is None else v


def _parse(col: str, s: str) -> Any:
    if s == "":
        return None
    if col in STR_COLS:
        return s
    if s in ("True", "False"):
        return s == "True"
    if s[0] in "[{":
        return json.loads(s)
    if _INT_RE.fullmatch(s):
        return int(s)
    try:
        return float(s)
    except ValueError:
        return s


def split_row(row: dict[str, Any]) -> dict:
    """Inverse of run_row(): {"meta": ..., "metrics": ...} like the old metrics.json."""
    inv_meta = {v: k for k, v in META_RENAME.items()}
    inv_metric = {v: k for k, v in METRIC_RENAME.items()}
    meta, m = {}, {}
    for col, v in row.items():
        if col in DERIVED_COLS:
            continue
        if col in META_COLS:
            meta[inv_meta.get(col, col)] = v
        elif "." in col:
            top, sub = col.split(".", 1)
            m.setdefault(top, {})[sub] = v
        else:
            m[inv_metric.get(col, col)] = v
    return {"meta": meta, "metrics": m}


def load_run_rows(results_dir: Path = RESULTS_DIR) -> list[dict[str, Any]]:
    path = Path(results_dir) / RUNS
    if not path.exists():
        return []
    # large-n runs have JSON cells (e.g. risk_coverage_curve) over csv's default 128 KiB field limit
    csv.field_size_limit(2**31 - 1)
    with path.open(newline="", encoding="utf-8") as f:
        return [{c: _parse(c, v) for c, v in r.items()} for r in csv.DictReader(f)]


def load_runs(results_dir: Path = RESULTS_DIR) -> list[dict]:
    """All runs as {"meta", "metrics"}, sorted by run_id."""
    return [split_row(r) for r in load_run_rows(results_dir)]


def _write_runs(rows: list[dict], path: Path) -> None:
    cols = list(META_COLS) + list(DERIVED_COLS)
    for r in rows:
        cols += [c for c in r if c not in cols]
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows({c: _cell(r.get(c)) for c in cols} for r in rows)
    os.replace(tmp, path)


# ---------------------------------------------------------------- upsert / delete

def save_runs(runs: Iterable[tuple[dict, dict, list[dict]]], results_dir: Path = RESULTS_DIR) -> None:
    """Upsert (meta, metrics, records) per run: rows of a run_id already in the
    tables are replaced. Both tables are kept sorted by run_id."""
    runs = list(runs)
    if not runs:
        return
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    ids = [meta["run_id"] for meta, _, _ in runs]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate run_id in one save")
    # predictions
    new = pa.Table.from_pylist([row for meta, _, recs in runs for row in prediction_rows(meta, recs)], schema=SCHEMA)
    path = results_dir / PREDICTIONS
    if path.exists():
        old = pq.read_table(path).cast(SCHEMA)
        old = old.filter(pc.invert(pc.is_in(old["run_id"], value_set=pa.array(ids, pa.string()))))
        new = pa.concat_tables([old, new])
    rid = new["run_id"].to_pylist()
    _write_parquet(new.take(sorted(range(new.num_rows), key=rid.__getitem__)), path)  # stable: keeps item order
    # runs
    keep = {r["run_id"]: r for r in load_run_rows(results_dir) if r["run_id"] not in ids}
    keep.update({meta["run_id"]: run_row(meta, m) for meta, m, _ in runs})
    _write_runs([keep[k] for k in sorted(keep)], results_dir / RUNS)


def save_run(meta: dict, metrics: dict, records: list[dict], results_dir: Path = RESULTS_DIR) -> None:
    save_runs([(meta, metrics, records)], results_dir)


def delete_runs(run_ids: Iterable[str], results_dir: Path = RESULTS_DIR) -> None:
    ids = set(run_ids)
    results_dir = Path(results_dir)
    path = results_dir / PREDICTIONS
    if path.exists():
        t = pq.read_table(path)
        _write_parquet(t.filter(pc.invert(pc.is_in(t["run_id"], value_set=pa.array(sorted(ids), pa.string())))), path)
    rows = [r for r in load_run_rows(results_dir) if r["run_id"] not in ids]
    _write_runs(rows, results_dir / RUNS)
