"""Free scoring variants of the confidence methods, derived from cached data only (no API calls).

The method-fidelity audit (reports/method_fidelity_audit.md) lists readouts of the stored outputs that the literature
treats as equally standard as the ones the map uses. They are registered here as ANALYSIS-LEVEL variants (the method
KEYS in methods/ and the caches are untouched): variant key = "<base method>@<variant>", e.g. "token_logprobs@min".

    TL   token_logprobs@geo / @min / @first / @last / @prod   aggregation over the answer tokens
    SC   self_consistency@margin / @entropy                    vote margin / vote entropy of the 5 samples
    ADV  adversarial@noswitch / @flipvn / @min / @delta        1 - would_switch, ... (exploratory method)
    T2   verbalized_top2@norm / @margin                        p1/(p1+p2), p1-p2

A variant REPLACES the base method's confidence on the same items with the same answer (so correctness, the item set,
the cost and the bootstrap clusters are those of the base run). Where a variant cannot be computed for a run (the
needed field was not stored, e.g. per-token probabilities of code programs, or field-level tasks) the run keeps its
base confidence ("fallback"; counted in `coverage`). `build()` rebuilds the map's cells exactly (same runs, same
seeds, same item bootstraps) with every variant added; `cached_build()` pickles it under results/_scratch/.
"""

from __future__ import annotations

import json
import math
import pickle
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from analysis import explore as E
from analysis import map as M
from analysis import uncertainty as U
from analysis.diagnostics import MODELS as DIAG_MODELS
from models.openai_compat import TRAILING_SPECIAL

ROOT = M.ROOT
SCRATCH = ROOT / "results" / "_scratch"
MIN_AVAIL = 0.9        # a variant is used for a run only if it is computable for >= 90% of the run's rows


# =========================================================================== variant functions (pure)

def _num(x: Any) -> float | None:
    if x is None or isinstance(x, bool):
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(v) else v


def answer_token_probs(ex: Mapping) -> list[float] | None:
    """Per-token probabilities of the answer, without the trailing end-of-turn token (older cached records keep it)."""
    tp = ex.get("token_probs")
    if not tp:
        return None
    ps = [float(p) for t, p in tp if t not in TRAILING_SPECIAL]
    return ps or None


def tl_geo(ex, conf):
    ps = answer_token_probs(ex)
    if ps:
        return float(math.exp(sum(math.log(max(p, 1e-12)) for p in ps) / len(ps)))
    if ex.get("reduce") == "mean":                 # code / trajectories: the stored confidence already is the geometric mean
        return _num(conf)
    return None


def tl_prod(ex, conf):
    ps = answer_token_probs(ex)
    if ps:
        return float(math.exp(sum(math.log(max(p, 1e-12)) for p in ps)))
    return _num(ex.get("sequence_prob")) if ex.get("reduce") == "mean" and ex.get("n_label_tokens") else None


def tl_min(ex, conf):
    ps = answer_token_probs(ex)
    if ps:
        return float(min(ps))
    return _num(ex.get("min_message_mean_prob"))    # bfcl_mt: the weakest call message


def tl_first(ex, conf):
    v = _num(ex.get("first_token_prob"))
    if v is not None:
        return v
    ps = answer_token_probs(ex)
    return ps[0] if ps else None


def tl_last(ex, conf):
    ps = answer_token_probs(ex)
    return ps[-1] if ps else None


def vote_counts(votes: Mapping | None, n: int | None, sizes: Sequence[int] | None = None) -> list[int] | None:
    """Cluster sizes of the n samples, descending; samples that formed no valid cluster count as singletons."""
    n = int(n or 5)
    if sizes is not None:
        cs = [int(s) for s in sizes]
    elif isinstance(votes, Mapping) and votes and all(isinstance(v, (int, float)) for v in votes.values()):
        cs = [int(v) for v in votes.values()]
    else:
        return None
    cs = sorted(cs, reverse=True)
    rest = n - sum(cs)
    if rest < 0:
        return None
    return sorted(cs + [1] * rest, reverse=True)


def vote_top(cs: Sequence[int], n: int) -> float:
    return cs[0] / n


def vote_margin(cs: Sequence[int], n: int) -> float:
    return (cs[0] - (cs[1] if len(cs) > 1 else 0)) / n


def vote_entropy_conf(cs: Sequence[int], n: int) -> float:
    """1 - H(cluster shares)/ln(n): 1 = unanimous, 0 = every sample different (rank-equivalent to -entropy)."""
    p = np.asarray(cs, float) / n
    h = float(-(p * np.log(p)).sum())
    return 1.0 - h / math.log(n) if n > 1 else 1.0


def sc_item(kind: str):
    fn = {"top": vote_top, "margin": vote_margin, "entropy": vote_entropy_conf}[kind]

    def f(ex, conf):
        n = int(ex.get("n_samples") or 5)
        cs = vote_counts(ex.get("votes"), n, ex.get("cluster_sizes"))
        return None if cs is None else float(fn(cs, n))
    return f


def sc_units(kind: str):
    """Field-level SC (SROIE): votes[field] = {value: count}; only used when the top-share reproduces the stored
    per-field confidence (false for BC5CDR, whose votes are per-concept)."""
    fn = {"top": vote_top, "margin": vote_margin, "entropy": vote_entropy_conf}[kind]

    def f(ex):
        votes, uc, n = ex.get("votes"), ex.get("unit_confidence") or {}, int(ex.get("n_samples") or 5)
        if not isinstance(votes, Mapping) or not uc:
            return None
        out = {}
        for k in uc:
            cs = vote_counts(votes.get(k), n)
            if cs is None or abs(cs[0] / n - float(uc[k])) > 1e-6:
                return None
            out[k] = float(fn(cs, n))
        return out
    return f


def _adv_score(kind: str, initial, final, switch, delta):
    initial, final, delta = _num(initial), _num(final), _num(delta)
    if kind == "noswitch":
        return None if switch is None else (0.0 if switch else 1.0)
    if kind == "flipvn":
        return None if switch is None or initial is None else 0.9 * (0.0 if switch else 1.0) + 0.1 * initial
    if kind == "min":
        return None if initial is None or final is None else min(initial, final)
    if kind == "delta":
        d = delta if delta is not None else (None if initial is None or final is None else final - initial)
        return None if d is None else min(1.0, max(0.0, 1.0 + d))
    raise KeyError(kind)


def adv_item(kind: str):
    def f(ex, conf):
        return _adv_score(kind, ex.get("initial_confidence"), ex.get("final_confidence", conf), ex.get("would_switch"), ex.get("delta"))
    return f


def adv_units(kind: str):
    def f(ex):
        uc, ini, ws, dl = ex.get("unit_confidence") or {}, ex.get("initial_unit_confidence"), ex.get("would_switch"), ex.get("delta")
        if not uc or not isinstance(ini, Mapping) or not isinstance(ws, Mapping):
            return None
        out = {}
        for k in uc:
            v = _adv_score(kind, ini.get(k), uc[k], ws.get(k), (dl or {}).get(k) if isinstance(dl, Mapping) else None)
            if v is None:
                return None
            out[k] = v
        return out
    return f


def t2_item(kind: str):
    def f(ex, conf):
        p1, p2 = _num(conf), _num(ex.get("p2"))
        if p1 is None:
            return None
        p2 = 0.0 if p2 is None else p2
        if kind == "norm":
            return None if p1 + p2 <= 0 else p1 / (p1 + p2)
        return min(1.0, max(0.0, p1 - p2))
    return f


@dataclass(frozen=True)
class Variant:
    key: str
    base: str
    short: str
    label: str
    what: str
    item_fn: Callable | None = None
    unit_fn: Callable | None = None


def _v(base, short, label, what, item_fn=None, unit_fn=None):
    return Variant(f"{base}@{short}", base, short, label, what, item_fn, unit_fn)


VARIANTS: list[Variant] = [
    _v("token_logprobs", "geo", "TL: geometric-mean token prob.", "exp(mean log-prob) over the answer tokens (length-normalised)", tl_geo),
    _v("token_logprobs", "min", "TL: minimum token prob.", "weakest answer token (bfcl_mt: weakest call message)", tl_min),
    _v("token_logprobs", "first", "TL: first-token prob.", "probability of the first answer token", tl_first),
    _v("token_logprobs", "last", "TL: last-token prob.", "probability of the last answer token", tl_last),
    _v("token_logprobs", "prod", "TL: answer-token product", "product over the answer tokens only, WITHOUT the end-of-turn token that older Llama records include in the stored score; for code the un-normalised product", tl_prod),
    _v("self_consistency", "margin", "SC: vote margin", "(top cluster - second cluster) / N", sc_item("margin"), sc_units("margin")),
    _v("self_consistency", "entropy", "SC: vote entropy", "1 - H(cluster shares)/ln N (discrete semantic entropy on N=5)", sc_item("entropy"), sc_units("entropy")),
    _v("adversarial", "noswitch", "ADV: 1 - would_switch", "1 if the model would not switch after the critique, else 0", adv_item("noswitch"), adv_units("noswitch")),
    _v("adversarial", "flipvn", "ADV: flip, VN tie-break", "0.9 x (1 - would_switch) + 0.1 x initial (VN) confidence", adv_item("flipvn"), adv_units("flipvn")),
    _v("adversarial", "min", "ADV: min(initial, final)", "the lower of the first and the re-rated confidence", adv_item("min"), adv_units("min")),
    _v("adversarial", "delta", "ADV: delta", "1 + (final - initial confidence): how little the critique moved it", adv_item("delta"), adv_units("delta")),
    _v("verbalized_top2", "norm", "T2: p1/(p1+p2)", "first guess's share of the two stated probabilities", t2_item("norm")),
    _v("verbalized_top2", "margin", "T2: p1 - p2", "gap between the two stated probabilities", t2_item("margin")),
]
VKEY = {v.key: v for v in VARIANTS}
FAMILIES = ["token_logprobs", "self_consistency", "adversarial", "verbalized_top2"]
FAMILY_SHORT = {"token_logprobs": "TL", "self_consistency": "SC", "adversarial": "ADV", "verbalized_top2": "T2"}


# =========================================================================== data

def load_records(sel: Sequence[dict], path: Path | None = None, batch_size: int = 4096) -> dict[str, list[dict]]:
    """run_id -> [{item_id, confidence, correct, answer, gold, extra (parsed)}] in file order (the order E.load_units uses)."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    path = path or E.RESULTS_DIR / "predictions.parquet"
    want = {r["run_id"] for r in sel}
    out: dict[str, list[dict]] = {rid: [] for rid in want}
    ids = pa.array(sorted(want), pa.string())
    pf = pq.ParquetFile(path)
    cols = ["run_id", "item_id", "confidence", "correct", "answer", "gold", "extra"]
    for batch in pf.iter_batches(batch_size=batch_size, columns=cols):
        batch = batch.filter(pc.is_in(batch.column("run_id"), value_set=ids))
        if batch.num_rows == 0:
            continue
        c = {k: batch.column(k).to_pylist() for k in cols}
        for i in range(batch.num_rows):
            out[c["run_id"][i]].append({"item_id": c["item_id"][i], "confidence": c["confidence"][i], "correct": c["correct"][i],
                                        "answer": c["answer"][i], "gold": c["gold"][i],
                                        "extra": json.loads(c["extra"][i]) if c["extra"][i] else {}})
    return out


def variant_units(v: Variant, run_row: Mapping, recs: Sequence[dict], base_units: Sequence[tuple], task_obj=None
                  ) -> tuple[list[tuple], dict[str, Any]]:
    """The variant's units for one run, aligned with the base units. Returns (units, coverage info). If the variant
    is computable for < MIN_AVAIL of the rows the base units are returned unchanged (info["used"] False)."""
    n_rows = len(recs)
    if run_row["unit"] == "item":
        assert len(recs) == len(base_units)
        vals, ok = [], 0
        for r, bu in zip(recs, base_units):
            x = v.item_fn(r["extra"], r["confidence"]) if v.item_fn else None
            if x is not None and not math.isnan(bu[2]):
                ok += 1
            vals.append(x)
        scored = sum(not math.isnan(bu[2]) for bu in base_units)
        avail = ok / scored if scored else 0.0
        info = {"n_rows": n_rows, "n_scored": scored, "n_variant": ok, "avail": avail, "used": avail >= MIN_AVAIL}
        if not info["used"]:
            return list(base_units), info
        out = []
        for bu, x in zip(base_units, vals):
            out.append(bu if (x is None or math.isnan(bu[2])) else (bu[0], bu[1], float(x), bu[3]))
        return out, info
    # field-level runs: replace extra["unit_confidence"] and regrade through the task's own units()
    ok = 0
    out: list[tuple] = []
    for r in recs:
        new = v.unit_fn(r["extra"]) if v.unit_fn else None
        ex = dict(r["extra"])
        if new is not None:
            ok += 1
            ex["unit_confidence"] = new
        rec = {"item_id": r["item_id"], "answer": r["answer"], "gold": r["gold"], "extra": ex}
        for u in task_obj.units(rec):
            c = u["confidence"]
            out.append((u["item_id"], str(u["unit"]), math.nan if c is None else float(c), bool(u["correct"])))
    avail = ok / n_rows if n_rows else 0.0
    info = {"n_rows": n_rows, "n_scored": n_rows, "n_variant": ok, "avail": avail, "used": avail >= MIN_AVAIL}
    if not info["used"]:
        return list(base_units), info
    assert len(out) == len(base_units)
    return out, info


def analyse_lite(units: Mapping[str, list], seed: int, b: int = M.B) -> dict[str, Any]:
    """Points and bootstrap draws of cov95 / auroc for every method of a cell (same logic as map.analyse_cell, no gates)."""
    clusters = {m: [u[0] for u in us] for m, us in units.items()}
    universe = sorted(set().union(*[set(c) for c in clusters.values()]), key=str)
    counts = U.cluster_draws(len(universe), b, seed)
    pts: dict[str, dict] = {k: {} for k in M.METRICS}
    drs: dict[str, dict] = {k: {} for k in M.METRICS}
    for m, us in units.items():
        conf = [None if math.isnan(u[2]) else u[2] for u in us]
        y = [bool(u[3]) for u in us]
        w = U.unit_weights(clusters[m], universe, counts)
        dr = U.weighted_metrics(conf, y, w)
        pt = U.point_metrics(conf, y)
        have = np.array([c for c in conf if c is not None], float)
        yh = np.array([v for c, v in zip(conf, y) if c is not None], bool)
        if have.size and np.unique(have).size == 1:
            pt["auroc"] = 0.5 if (yh.any() and (~yh).any()) else None
            dr["auroc"] = np.where(dr["n_errors"] > 0, 0.5, np.nan)
        if not have.size:
            pt["auroc"] = None
        for k in M.METRICS:
            pts[k][m], drs[k][m] = pt[k], dr[k]
    return {"points": pts, "draws": drs, "n_clusters": len(universe)}


def build(b: int = M.B, extra_units: Callable | None = None, verbose: bool = True) -> dict[str, Any]:
    """The map's cells (same selection, order, seeds) with every variant added as an extra method.

    cell = {task, row, model, size, methods (base), variants (keys), cost, points, draws, coverage {variant: info}, diff}.
    extra_units(cell_key, runs, units) may return {name: units} to add further methods to a cell (e.g. code SC)."""
    from tasks import get_task
    t0 = time.time()
    rows = E.load_run_rows()
    sel = M.select_runs(rows)
    units = E.load_units(sel)
    rc = M.run_costs(sel)
    base_methods = {v.base for v in VARIANTS}
    recs = load_records([r for r in sel if r["method"] in base_methods])
    by: dict[tuple[str, str], dict[str, dict]] = {}
    for r in sel:
        by.setdefault((r["variant"], r["model"]), {})[r["method"]] = r
    keys = sorted(by, key=lambda k: (M.TASK_ORDER.index(k[0]), M.MODEL_ORDER.index(DIAG_MODELS[k[1]])))
    lp = M.needs_logprobs()
    tasks: dict[str, Any] = {}
    cells = []
    for i, key in enumerate(keys):
        variant, mfull = key
        runs = by[key]
        nval = {m: sum(not math.isnan(u[2]) for u in units[r["run_id"]]) for m, r in runs.items()}
        top = max(nval.values())
        keep = {m: r for m, r in runs.items() if nval[m] >= 0.8 * top}
        if len(keep) < 2:
            continue
        cost = M.method_costs(keep, rc)
        allu = {m: units[r["run_id"]] for m, r in keep.items()}
        cov: dict[str, dict] = {}
        for v in VARIANTS:
            if v.base not in keep:
                continue
            r = keep[v.base]
            task_obj = None
            if r["unit"] != "item":
                task_obj = tasks.setdefault(r["task"], get_task(r["task"]))
            vu, info = variant_units(v, r, recs[r["run_id"]], units[r["run_id"]], task_obj)
            allu[v.key] = vu
            cov[v.key] = info
            cost[v.key] = cost[v.base]
        if extra_units is not None:
            for name, us in (extra_units(key, keep, units) or {}).items():
                allu[name] = us
                cost[name] = cost.get("self_consistency", math.nan)
        res = analyse_lite(allu, M.SEED + i, b)
        info = {m: {"n_units": len(allu[m]), "n_items": len({u[0] for u in allu[m]}),
                     "accuracy": U.point_metrics([None if math.isnan(u[2]) else u[2] for u in allu[m]], [u[3] for u in allu[m]])["accuracy"]}
                for m in keep}
        cells.append({"task": variant, "row": M.ROW_OF[variant], "model": DIAG_MODELS[mfull], "size": M.SIZE_OF[DIAG_MODELS[mfull]],
                      "methods": list(keep), "variants": [k for k in allu if k not in keep], "cost": cost, "coverage": cov,
                      "units": allu, "diff": M.cell_difficulty(info), **res})
    if verbose:
        print(f"variants.build: {len(cells)} cells, {sum(len(c['variants']) for c in cells)} variant runs, {time.time() - t0:.0f}s")
    return {"cells": cells, "lp": lp, "seconds": time.time() - t0}


def cached_build(refresh: bool = False, extra_units: Callable | None = None, tag: str = "variants",
                 extra_deps: Sequence[Path] = ()) -> dict[str, Any]:
    """build() pickled in results/_scratch/ (gitignored); stale when the inputs or the given modules are newer."""
    SCRATCH.mkdir(parents=True, exist_ok=True)
    p = SCRATCH / f"{tag}_build.pkl"
    deps = [E.RESULTS_DIR / "predictions.parquet", E.RESULTS_DIR / "runs.csv", Path(__file__), *extra_deps]
    stamp = max(d.stat().st_mtime for d in deps)
    if not refresh and p.exists() and p.stat().st_mtime > stamp:
        with p.open("rb") as f:
            return pickle.load(f)
    data = build(extra_units=extra_units)
    with p.open("wb") as f:
        pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
    return data
