"""One-time migration: old per-run folders results/<run_id>/ (predictions.jsonl,
metrics.json, report.md, *.png) -> results/predictions.parquet + results/runs.csv.

    python -m harness.migrate_results            # convert + verify (old folders kept)
    python -m harness.migrate_results --delete   # convert + verify, then remove the old folders

Verification, per run, against the old files:
1. rows in predictions.parquet == non-empty lines in predictions.jsonl;
2. records read back from the parquet == the jsonl records (old pilot records
   had no task_variant / extra; those may differ only by being filled in);
3. metrics.compute_all() on the read-back records == metrics.json "metrics"
   (floats within REL_TOL);
4. the runs.csv row read back == metrics.json ("meta" with the defaults the
   tables apply, and "metrics"), floats within REL_TOL.
Folders are deleted only if every run passes. No API calls.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path

from harness import metrics, store

REL_TOL = 1e-9
ABS_TOL = 1e-12


def diff(a, b, path="") -> list[str]:
    """Differences between two JSON-like values (floats compared with tolerance)."""
    if isinstance(a, bool) or isinstance(b, bool):
        return [] if a is b or a == b and type(a) is type(b) else [f"{path}: {a!r} != {b!r}"]
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return [] if math.isclose(a, b, rel_tol=REL_TOL, abs_tol=ABS_TOL) else [f"{path}: {a!r} != {b!r}"]
    if isinstance(a, dict) and isinstance(b, dict):
        out = [f"{path}.{k}: missing on one side" for k in sorted(set(a) ^ set(b), key=str)]
        for k in a.keys() & b.keys():
            out += diff(a[k], b[k], f"{path}.{k}")
        return out
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{path}: length {len(a)} != {len(b)}"]
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in diff(x, y, f"{path}[{i}]")]
    return [] if a == b else [f"{path}: {a!r} != {b!r}"]


def old_run_dirs(results_dir: Path) -> list[Path]:
    return sorted(p.parent for p in results_dir.glob("*/metrics.json"))


def read_old(run_dir: Path) -> tuple[dict, dict, list[dict], int]:
    d = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    lines = [ln for ln in (run_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    return d["meta"], d["metrics"], [json.loads(ln) for ln in lines], len(lines)


def expected_meta(meta: dict) -> dict:
    """Old meta with the defaults the tables fill in (missing keys -> None)."""
    inv = {v: k for k, v in store.META_RENAME.items()}
    out = {inv.get(c, c): meta.get(inv.get(c, c)) for c in store.META_COLS}
    out["label_selection"] = meta.get("label_selection") or "random"
    out["method_options"] = meta.get("method_options") or {}
    return out


def verify(results_dir: Path, old: dict[str, tuple]) -> list[str]:
    preds = store.load_predictions(results_dir)
    runs = {d["meta"]["run_id"]: d for d in store.load_runs(results_dir)}
    problems = []
    extra_runs = (set(preds) | set(runs)) - set(old)
    if extra_runs:
        problems.append(f"runs in the tables but not in the old folders: {sorted(extra_runs)}")
    n_rows = 0
    for rid, (meta, m_old, recs_old, n_lines) in old.items():
        recs = preds.get(rid, [])
        n_rows += len(recs)
        if len(recs) != n_lines:
            problems.append(f"{rid}: {len(recs)} parquet rows != {n_lines} jsonl lines")
            continue
        for i, (r_new, r_old) in enumerate(zip(recs, recs_old)):
            r_new = {k: v for k, v in r_new.items() if k in r_old or k not in ("task_variant", "extra")}
            problems += [f"{rid} record {i}{d}" for d in diff(r_new, r_old)]
        problems += [f"{rid} recomputed metrics{d}" for d in diff(metrics.compute_all(recs), m_old)]
        if rid not in runs:
            problems.append(f"{rid}: missing from {store.RUNS}")
            continue
        problems += [f"{rid} runs.csv metrics{d}" for d in diff(runs[rid]["metrics"], m_old)]
        problems += [f"{rid} runs.csv meta{d}" for d in diff(runs[rid]["meta"], expected_meta(meta))]
    print(f"verified {len(old)} runs, {n_rows} prediction rows, {len(problems)} problems")
    return problems


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results-dir", type=Path, default=store.RESULTS_DIR)
    p.add_argument("--delete", action="store_true", help="remove the old run folders after verification passes")
    a = p.parse_args(argv)
    dirs = old_run_dirs(a.results_dir)
    if not dirs:
        print(f"no old run folders (*/metrics.json) in {a.results_dir}")
        return 0
    old = {}
    for d in dirs:
        meta, m, recs, n_lines = read_old(d)
        if meta["run_id"] != d.name:
            print(f"ERROR: {d} has run_id {meta['run_id']!r}")
            return 1
        old[d.name] = (meta, m, recs, n_lines)
    print(f"converting {len(old)} run folders, {sum(v[3] for v in old.values())} prediction lines")
    store.save_runs((meta, m, recs) for meta, m, recs, _ in old.values())
    problems = verify(a.results_dir, old)
    for line in problems[:50]:
        print("  " + line)
    if problems:
        print("VERIFICATION FAILED; old folders kept.")
        return 1
    print("verification passed")
    if a.delete:
        for d in dirs:
            shutil.rmtree(d)
        print(f"removed {len(dirs)} old run folders")
    return 0


if __name__ == "__main__":
    sys.exit(main())
