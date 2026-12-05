"""Fill the missing behaviour signatures of cached code programs (no model calls).

    python -m analysis.code_signatures [--dry-run]

Behaviour signatures (hash of a program's outputs on the problem's test inputs) exist in the exec caches
(cache/humanevalplus_exec/exec.jsonl, cache/mbppplus_exec/exec.jsonl) only for programs that were also a
self-consistency sample: the verbalized_numeric (VN) program of a cell was never signature-run unless it
happened to coincide with a sample. For Qwen3-30B that leaves 68/163 HumanEval+ and 98/199 MBPP+ VN programs
without a signature, so the stacking code falls back to SC's own confidence for them.

This module runs those programs through the repo's existing sandbox (tasks/sandbox.py, via the task's
`behaviour`, which applies the static screen first and appends to the same exec cache). Programs that fail the
static screen are NOT executed (they stay without a signature and are reported). Nothing but the exec caches is
written; the cache is append-only and keyed by hash(kind, task_id, code), so a re-run is a no-op.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from types import SimpleNamespace

from analysis import explore as E
from analysis import map as M
from analysis import stacking as ST
from analysis._lock import results_lock

CODE_TASKS = ("humanevalplus", "mbppplus")


def collect_programs(sel: list[dict] | None = None) -> dict[tuple[str, str, str], set[tuple[str, str]]]:
    """(task, model, kind) -> {(item_id, code)} for the VN answers and the SC samples of the map's code runs."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    if sel is None:
        sel = M.select_runs(E.load_run_rows())
    want = {r["run_id"]: r for r in sel if r["variant"] in CODE_TASKS and r["method"] in ("verbalized_numeric", "self_consistency")}
    ids = pa.array(sorted(want), pa.string())
    out: dict[tuple[str, str, str], set[tuple[str, str]]] = defaultdict(set)
    pf = pq.ParquetFile(E.RESULTS_DIR / "predictions.parquet")
    for b in pf.iter_batches(batch_size=4096, columns=["run_id", "item_id", "answer", "extra"]):
        b = b.filter(pc.is_in(b.column("run_id"), value_set=ids))
        for rid, it, ans, ex in zip(*(b.column(c).to_pylist() for c in ("run_id", "item_id", "answer", "extra"))):
            r = want[rid]
            if r["method"] == "verbalized_numeric":
                progs = [ans]
                kind = "vn"
            else:
                progs = [s for s in ((json.loads(ex) if ex else {}).get("samples") or []) if isinstance(s, str)]
                kind = "sc"
            for p in progs:
                if p:
                    out[(r["variant"], r["model"], kind)].add((str(it), p))
    return out


def load_sigs() -> dict[str, dict[str, str]]:
    return {t: ST.exec_signatures(ST.read_jsonl_tolerant(p)) for t, p in ST.EXEC_CACHES.items()}


def missing(progs, sigs) -> dict[tuple[str, str, str], list[tuple[str, str]]]:
    from tasks.humanevalplus import SIG_KIND, ExecCache
    return {k: sorted(p for p in v if ExecCache.key(SIG_KIND, p[0], p[1]) not in sigs[k[0]]) for k, v in progs.items()}


def fill(todo: dict[tuple[str, str, str], list[tuple[str, str]]]) -> dict[str, Counter]:
    """Run every missing program once through the sandbox (task.behaviour). Returns status counts per task."""
    from tasks import get_task
    stats: dict[str, Counter] = defaultdict(Counter)
    tasks = {}
    for (t, _m, _k), progs in todo.items():
        if not progs:
            continue
        task = tasks.setdefault(t, get_task(t))
        for it, code in progs:
            sig = task.behaviour(SimpleNamespace(id=it), code)     # static screen, then sandbox, appended to the exec cache
            stats[t]["unsafe_not_run" if sig is None else ("run_failed" if sig == "RUN_FAILED" else "signature")] += 1
    return stats


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    progs = collect_programs()
    sigs = load_sigs()
    todo = missing(progs, sigs)
    for k in sorted(todo):
        print(f"{k[0]:14s} {k[1].split('/', 1)[1]:45s} {k[2]}: {len(progs[k])} programs, {len(todo[k])} without signature")
    if args.dry_run:
        return
    with results_lock():
        stats = fill(todo)
    print("filled:", {t: dict(c) for t, c in stats.items()})
    sigs = load_sigs()
    after = missing(progs, sigs)
    print("still without signature:", {f"{k[0]}/{k[1].split('/', 1)[1]}/{k[2]}": len(v) for k, v in after.items() if v})


if __name__ == "__main__":
    sys.exit(main())
