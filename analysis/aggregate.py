"""Pure helpers that turn per-run rows (one dict per run in results/runs.csv)
into the matrices. No I/O; unit-tested in tests/test_new_methods_and_aggregation.py.

Row keys used: task, variant, method, model, k, subset_id, n_requested, n,
complete, label_subsampled, plus whatever metric columns are aggregated.
"""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np


def summarize(values: Iterable[float | None]) -> dict[str, Any]:
    """mean / min / max / count over non-None values (None if none)."""
    v = [float(x) for x in values if x is not None]
    if not v:
        return {"mean": None, "min": None, "max": None, "n": 0}
    return {"mean": float(np.mean(v)), "min": min(v), "max": max(v), "n": len(v)}


def pick_runs(rows: list[dict], n_cap: int | None = None, n_exact: int | None = None) -> list[dict]:
    """One run per (variant, method, model): among runs with n_requested ==
    n_exact (if given) or <= n_cap (if given), the one with the most scored
    items (ties: complete first, then larger n_requested)."""
    best: dict[tuple, dict] = {}
    for r in rows:
        nreq = r["n_requested"]
        if n_exact is not None and nreq != n_exact:
            continue
        if n_cap is not None and nreq > n_cap:
            continue
        key = (r["variant"], r["method"], r["model"])
        rank = (r["n"], bool(r["complete"]), nreq)
        if key not in best or rank > best[key][0]:
            best[key] = (rank, r)
    return [v[1] for v in best.values()]


# (method, prompt_version) -> the version that replaces it in the matrices when both exist for the same
# (variant, model): single-turn BFCL was first scored with the paper's verbatim trajectory prompts
# (bc1, one confidence per request broadcast to its calls); bc2 = task-adapted prompts rated per call.
SUPERSEDED = {("p_true_bc", "bc1"): "bc2", ("verbalized_bc", "bc1"): "bc2"}


def drop_superseded(rows: list[dict]) -> list[dict]:
    """Drop runs whose (method, prompt_version) is superseded by a version
    present for the same (variant, model, method). Rows stay in runs.csv."""
    have = {(r["variant"], r["model"], r["method"], r["prompt_version"]) for r in rows}
    return [r for r in rows if not ((new := SUPERSEDED.get((r["method"], r["prompt_version"])))
                                    and (r["variant"], r["model"], r["method"], new) in have)]


def aggregate_by_k(rows: list[dict], metric_keys: list[str], extra_keys: tuple[str, ...] = ()) -> list[dict]:
    """Group runs by (task, method, model, k, *extra_keys) and summarize each
    metric over label subsets. Returns one dict per group, sorted by group key.
    extra_keys: e.g. ("selection",) to keep easy / hard / random subsets apart."""
    keys = ("task", "method", "model", "k") + tuple(extra_keys)
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        groups.setdefault(tuple(r.get(c) for c in keys), []).append(r)
    out = []
    for gk, rs in sorted(groups.items(), key=lambda kv: tuple(str(x) if not isinstance(x, int) else f"{x:09d}"
                                                              for x in kv[0])):
        d = {**dict(zip(keys, gk)), "n_subsets": len(rs),
             "items_per_subset": summarize(r["n"] for r in rs),
             "all_complete": all(r["complete"] for r in rs)}
        for m in metric_keys:
            d[m] = summarize(r.get(m) for r in rs)
        out.append(d)
    return out


def fmt_summary(s: dict, pct: bool = False, nd: int = 3) -> str:
    """'mean [min-max]' (just the mean if there is one value)."""
    if s["mean"] is None:
        return "n/a"
    f = (lambda x: f"{100 * x:.0f}%") if pct else (lambda x: f"{x:.{nd}f}")
    if s["n"] == 1 or s["min"] == s["max"]:
        return f(s["mean"])
    return f"{f(s['mean'])} [{f(s['min'])}–{f(s['max'])}]"
