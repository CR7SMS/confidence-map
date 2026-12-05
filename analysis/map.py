"""The practitioner map: for each task type, which confidence method to use.

    python -m analysis.map [--gate pool|cellni|sig]

Built only from the stored results (no API calls; read-only on results/ and
cache/). Deterministic (fixed seeds).

GATES (default "pool", the row-level test; the two per-cell gates below are kept for comparison)
- "pool": per task-type row, the mean paired difference (m - reference) of the metric pooled over the row's
  cells with a two-stage cluster bootstrap (cells, then items within cells; analysis.map_pool). Reference =
  the row's best method by pooled mean (fixed from the point estimates), once for all methods and once for
  the no-logprobs methods. m is non-inferior if the lower end of its 95% CI exceeds -margin; Use = cheapest
  non-inferior method, "if budget allows" = the reference. Outputs: map.* (primary).
- "cellni": the earlier per-cell non-inferiority gate (best re-selected per resample), described below.
  Outputs: map_cellni.*. "sig": the per-cell significance gate; outputs map_sig.*.
Method names in outputs are display labels (FULL); the method KEYS (p_true, llm_judge, ...) are unchanged
in code and caches.

Cells and runs
- cell = model x task; models = the 4 of analysis.diagnostics.MODELS (gpt-4.1-mini
  ignored); methods = the 10 of analysis.explore.METHODS.
- Run selection = Matrix 1's: full-label-set runs, n_requested >= 100, superseded
  prompt versions dropped, pick_runs(n_cap=200) (so every method of a cell is on
  the same items). Units = field for SROIE / BC5CDR, item elsewhere; units without
  a confidence stay in the coverage denominator and are never auto-accepted
  (AUROC ignores them), as in analysis.uncertainty.
- Metrics: coverage@95%-precision (primary; harness.metrics' rule, weighted form
  analysis.uncertainty.weighted_metrics) and AUROC (secondary). Cov@95 = 0 when
  95% precision is unreachable. A constant confidence scores AUROC 0.5.

Top-tier gates (per cell, per metric, per method family)
- Both gates use paired cluster bootstrap draws (B = 4000; the SAME resampled items
  for all methods of a cell, analysis.uncertainty.cluster_draws).
- "ni" (default) NON-INFERIORITY: method m is top tier if the one-sided 95% lower
  bound of (m - best) exceeds -margin. In every resample the reference is the best
  method OF THAT RESAMPLE (max over the family), which removes the selection bias
  of picking the best on the same data it is tested on (the point-best is
  optimistic, so differences against it are too small). Margins: AUROC 0.02,
  coverage@95 0.03; sensitivity at AUROC {0.01, 0.05}, coverage {0.01, 0.05}.
  The point-best method is always top tier.
- "sig" (the earlier gate, kept for comparison): top tier = best, or Holm-adjusted
  two-sided p >= 0.05 for best - method (low power at n <= 200: weak methods pass).
- Two families: "all" (all methods run in the cell) and "nolp" (only methods that
  need no token logprobs; best and tiers recomputed inside that family). Methods
  not run in a cell are "not run", never "worse".

Difficulty / power
- Per cell: units, accuracy, errors (verbalized_numeric's answers as reference).
  Cells with < 30 errors (MIN_ERR) are flagged: too few to rank methods.

Aggregation and rule (per task-type row; also a pooled "any task" row)
- per method: share = (cells where in the top tier) / (cells where it was run),
  mean metric, mean $ per 1k items.
- recommended = the CHEAPEST method (mean $/1k over its cells) with share >= 75%
  that was run in >= half of the row's cells; "if budget allows" = the eligible
  method with the highest share (ties: higher mean metric, then cheaper); no
  eligible method with share >= 75% -> "no safe default".
- Cost of a method = its own calls' $ + (if it re-uses another method's answer
  call) the verbalized_numeric run's $ per item; so p_true = check call + answer.
- Robustness: the same rule on small (Llama-8B, Qwen3-30B) vs large (Llama-70B,
  Qwen3-235B) models only; and on cells with >= 30 errors only.

Outputs (primary gate un-suffixed, the others with _cellni / _sig): reports/map.csv,
map_summary.csv, map.md, figures/map_heatmap.{png,pdf} (coverage), figures/
map_heatmap_auroc.{png,pdf}, figures/map_gap_vs_difficulty.png, map_cells.csv,
map_parse.csv, map_gap_difficulty.csv, map.html (all gates, toggle inside), power.md
(analysis.power), calibration.csv (analysis.calibration; summary section in map.md).
"""

from __future__ import annotations

import argparse
import csv
import math
import time
import warnings
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from analysis import calibration as CAL
from analysis import explore as E
from analysis import map_pool as PL
from analysis import power as PW
from analysis import uncertainty as U
from analysis.aggregate import drop_superseded, pick_runs
from analysis.diagnostics import MODELS as DIAG_MODELS

ROOT = Path(__file__).resolve().parent.parent
PAPER_DIR = ROOT / "reports"
FIG_DIR = PAPER_DIR / "figures"

B = 4000
SEED = 20261027
ALPHA = 0.05
SHARE_MIN = 0.75
RUN_MIN = 0.5
N_CAP = 200
MIN_ERR = 30
MARGINS = {"cov95": (0.01, 0.03, 0.05), "auroc": (0.01, 0.02, 0.05)}   # tight, default, loose
DEFAULT_LEVEL = 1
LEVEL_NAME = ("tight", "default", "loose")

# llm_judge_x (DeepSeek-V3.2 rates every model's answer) and verbalized_top2 (Tian et al. top-2; classification,
# judging and When2Call only) are map-only additions: analysis.explore keeps its fixed 10-method set.
METHODS = list(E.METHODS) + ["llm_judge_x", "verbalized_top2"]
# DISPLAY labels only (the method keys are unchanged everywhere in code, caches and CSV key columns).
# p_true is a verbalized 0-100 number, not Kadavath's logit P(True); llm_judge uses the answering model itself
# (self-judge); adversarial is an exploratory two-call protocol.
SHORT = {**E.SHORT, "p_true": "SP", "llm_judge": "SJ", "adversarial": "ADV", "p_true_bc": "PT-BC", "verbalized_bc": "VB-BC",
         "llm_judge_x": "XJ", "verbalized_top2": "T2"}
FULL = {"verbalized_numeric": "Stated number", "verbalized_categorical": "Stated category",
        "self_consistency": "Self-consistency (sampling)", "p_true": "Self-probing (verbalized)",
        "token_logprobs": "Token probability", "llm_judge": "Self-judge", "adversarial": "Adversarial (exploratory)",
        "p_true_bc": "P(TRUE) token prob. (Bouchard-Chauhan)", "verbalized_bc": "Yes/No + probability (Bouchard-Chauhan)",
        "single_call": "Single call (answer + confidence)",
        "llm_judge_x": "Cross-model judge (DeepSeek-V3.2)", "verbalized_top2": "Top-2 stated probability"}
GATES = ("pool", "cellni", "sig")
GATE_KEY = {"pool": "pool", "cellni": "ni", "sig": "sig"}    # CLI name -> internal gate id of the per-cell aggregates
POOLED = "Any task (pooled)"
ROWS: dict[str, list[str]] = {
    "Classification": ["banking77", "clinc150"],
    "Extraction": ["sroie", "bc5cdr"],
    "Code": ["humanevalplus", "mbppplus"],
    "Judging": ["rewardbench", "rewardbench-flip", "mtbench_human", "mtbench_human-flip"],
    "Tool use: whether to call": ["when2call"],
    "Tool use: calling correctly": ["bfcl_mt"],
}
ROW_OF = {t: r for r, ts in ROWS.items() for t in ts}
TASK_ORDER = [t for ts in ROWS.values() for t in ts]
MODEL_FULL = {v: k for k, v in DIAG_MODELS.items() if v != "gpt-4.1-mini"}
MODEL_ORDER = ["Llama-3.1-8B", "Qwen3-30B", "Llama-3.3-70B", "Qwen3-235B"]
SIZE_OF = {"Llama-3.1-8B": "small", "Qwen3-30B": "small", "Llama-3.3-70B": "large", "Qwen3-235B": "large"}
METRICS = ("cov95", "auroc")
METRIC_NAME = {"cov95": "coverage@95% precision", "auroc": "AUROC"}
BRANCHES = ("all", "nolp")
SIZES = ("all", "small", "large")
GAP_METHODS = ["llm_judge", "adversarial", "self_consistency", "p_true", "verbalized_bc"]
GAP_B = 2000
GAP_MIN_CELLS = 8


def gate_id(gate: str, k: str, level: int = DEFAULT_LEVEL) -> str:
    """'sig' or 'ni<margin>' (the margin of the metric at the given sensitivity level)."""
    return "sig" if gate == "sig" else f"ni{MARGINS[k][level]:g}"


def needs_logprobs() -> dict[str, bool]:
    from methods import METHODS as REG   # the flag lives on the method classes
    return {m: bool(REG[m].needs_logprobs) for m in METHODS}


# =========================================================================== pure: gates + rule

def _p_two_sided(d: np.ndarray) -> float:
    d = d[~np.isnan(d)]
    if d.size == 0:
        return float("nan")
    lo = (np.sum(d <= 0) + 1) / (d.size + 1)
    hi = (np.sum(d >= 0) + 1) / (d.size + 1)
    return float(min(1.0, 2 * min(lo, hi)))


def _valid(points: Mapping[str, float | None]) -> list[str]:
    return [m for m, v in points.items() if v is not None and not (isinstance(v, float) and math.isnan(v))]


def _best_of(points, ms, costs) -> str:
    c = lambda m: costs.get(m, 0.0) if not math.isnan(costs.get(m, 0.0)) else 0.0   # noqa: E731
    return sorted(ms, key=lambda m: (-points[m], c(m), m))[0]


def top_tier_gate(points: Mapping[str, float | None], draws: Mapping[str, np.ndarray],
                  costs: Mapping[str, float] | None = None, alpha: float = ALPHA) -> dict[str, dict[str, Any]]:
    """Significance gate for one cell and one metric (higher = better).

    points: method -> metric value (None = undefined, method left out);
    draws: method -> (B,) bootstrap values on the SAME resampled items.
    The best method (highest point; ties: cheaper, then name) is compared with
    every other method through the paired difference best - method: percentile
    CI and a two-sided percentile p-value, Holm-adjusted across the
    comparisons. in_top = best or Holm p >= alpha."""
    costs = costs or {}
    ms = _valid(points)
    if not ms:
        return {}
    best = _best_of(points, ms, costs)
    others = [m for m in ms if m != best]
    raw, ci_ = {}, {}
    for m in others:
        d = np.asarray(draws[best], float) - np.asarray(draws[m], float)
        raw[m] = _p_two_sided(d)
        ci_[m] = U.ci(d)[:2]
    holm = dict(zip(others, U.holm([1.0 if math.isnan(raw[m]) else raw[m] for m in others]))) if others else {}
    out = {best: {"best": True, "value": points[best], "diff": 0.0, "lo": 0.0, "hi": 0.0, "p_raw": 1.0,
                  "p_holm": 1.0, "in_top": True, "ci_includes_0": True}}
    for m in others:
        lo, hi = ci_[m]
        out[m] = {"best": False, "value": points[m], "diff": points[best] - points[m], "lo": lo, "hi": hi,
                  "p_raw": raw[m], "p_holm": holm[m], "in_top": bool(holm[m] >= alpha),
                  "ci_includes_0": bool(lo is None or lo <= 0 <= hi)}
    return out


def ni_lower_bounds(points: Mapping[str, float | None], draws: Mapping[str, np.ndarray],
                    costs: Mapping[str, float] | None = None, reselect: bool = True,
                    level: float = 0.95) -> dict[str, dict[str, Any]]:
    """One-sided lower confidence bound of (method - best) per method (margin-free).

    reselect=True (the gate): in every bootstrap resample the reference is the best
    method of THAT resample (max over the methods' draws), so the best is re-selected
    on each resample and the selection bias of a fixed point-best disappears.
    reselect=False: reference = the point-best method's draws (biased; for comparison).
    lb = the (1 - level) percentile of the draws of (method - reference)."""
    costs = costs or {}
    ms = _valid(points)
    if not ms:
        return {}
    best = _best_of(points, ms, costs)
    D = np.vstack([np.asarray(draws[m], float) for m in ms])
    if reselect:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ref = np.nanmax(D, axis=0)
    else:
        ref = D[ms.index(best)]
    diff = D - ref[None, :]
    out = {}
    for i, m in enumerate(ms):
        d = diff[i][~np.isnan(diff[i])]
        lb = float(np.percentile(d, 100 * (1 - level))) if d.size >= 2 else float("nan")
        out[m] = {"best": m == best, "value": points[m], "diff": points[best] - points[m], "lb": lb}
    return out


def ni_gate(points: Mapping[str, float | None], draws: Mapping[str, np.ndarray], margin: float,
            costs: Mapping[str, float] | None = None, reselect: bool = True) -> dict[str, dict[str, Any]]:
    """Non-inferiority gate: in_top = point-best, or lower bound of (m - best) > -margin."""
    out = ni_lower_bounds(points, draws, costs, reselect)
    for v in out.values():
        v["in_top"] = bool(v["best"] or (not math.isnan(v["lb"]) and v["lb"] > -margin))
    return out


def cell_difficulty(info: Mapping[str, Mapping[str, Any]], min_err: int = MIN_ERR) -> dict[str, Any]:
    """Difficulty / power of one cell. Reference = verbalized_numeric (else the method with most units):
    errors = wrong units (round(units x (1 - accuracy))); flagged when < min_err."""
    ref = "verbalized_numeric" if "verbalized_numeric" in info else max(info, key=lambda m: (info[m]["n_units"], m))
    n, acc = info[ref]["n_units"], info[ref]["accuracy"]
    n_err = int(round(n * (1 - acc))) if acc is not None and not math.isnan(acc) else 0
    return {"ref": ref, "n_units": n, "n_items": info[ref]["n_items"], "acc": acc, "n_err": n_err,
            "err_rate": 1 - acc if acc is not None else math.nan, "low_err": n_err < min_err}


def summarize_row(recs: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, float]]:
    """recs: one per (cell, method) actually run: {method, in_top, value, cost}.
    Returns method -> {n_run, n_top, share, mean_value, mean_cost}."""
    by: dict[str, list] = {}
    for r in recs:
        by.setdefault(r["method"], []).append(r)
    out = {}
    for m, rs in by.items():
        vals = [r["value"] for r in rs if r["value"] is not None]
        costs = [r["cost"] for r in rs if r["cost"] is not None and not math.isnan(r["cost"])]
        out[m] = {"n_run": len(rs), "n_top": int(sum(bool(r["in_top"]) for r in rs)),
                  "share": sum(bool(r["in_top"]) for r in rs) / len(rs),
                  "mean_value": float(np.mean(vals)) if vals else math.nan,
                  "mean_cost": float(np.mean(costs)) if costs else math.nan}
    return out


def recommend(summary: Mapping[str, Mapping[str, float]], n_cells: int, allowed: Sequence[str] | None = None,
              share_min: float = SHARE_MIN, run_min: float = RUN_MIN) -> dict[str, Any]:
    """Rule: recommended = cheapest method with top-tier share >= share_min among
    methods run in >= run_min of the row's cells; budget = highest share among the
    same eligible methods (ties: higher mean metric, then cheaper). None = no
    safe default (recommended) / nothing eligible (budget)."""
    elig = [m for m, s in summary.items() if (allowed is None or m in allowed)
            and s["n_run"] >= run_min * n_cells - 1e-9 and s["n_run"] > 0]
    cost = lambda m: summary[m]["mean_cost"] if not math.isnan(summary[m]["mean_cost"]) else math.inf  # noqa: E731
    passing = [m for m in elig if summary[m]["share"] >= share_min - 1e-12]
    rec = min(passing, key=lambda m: (cost(m), m)) if passing else None
    budget = max(elig, key=lambda m: (summary[m]["share"], summary[m]["mean_value"] if not math.isnan(
        summary[m]["mean_value"]) else -1, -cost(m), m)) if elig else None
    return {"recommended": rec, "budget": budget, "eligible": sorted(elig), "n_cells": n_cells}


def _spearman(x: Sequence[float], y: Sequence[float]) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.size < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return math.nan
    rx, ry = E.rankdata(x), E.rankdata(y)
    return float(np.corrcoef(rx, ry)[0, 1])


def gap_vs_difficulty(x: Sequence[float], y: Sequence[float], b: int = GAP_B, seed: int = SEED) -> dict[str, Any]:
    """Spearman rho of y (AUROC gap) on x (error rate) across cells, percentile bootstrap CI over cells,
    and mean y below / above the median of x."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = x.size
    rho = _spearman(x, y)
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(b):
        i = rng.integers(0, n, n)
        r = _spearman(x[i], y[i])
        if not math.isnan(r):
            bs.append(r)
    lo, hi = (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))) if len(bs) > 20 else (math.nan, math.nan)
    med = float(np.median(x)) if n else math.nan
    below, above = y[x <= med], y[x > med]
    return {"n": int(n), "rho": rho, "lo": lo, "hi": hi, "median_err": med,
            "gap_low": float(below.mean()) if below.size else math.nan,
            "gap_high": float(above.mean()) if above.size else math.nan,
            "n_low": int(below.size), "n_high": int(above.size)}


# =========================================================================== loading

def select_runs(rows: list[dict]) -> list[dict]:
    full = drop_superseded([r for r in rows if not r["label_subsampled"] and r["n_requested"] >= 100])
    return [r for r in pick_runs(full, n_cap=N_CAP)
            if r["variant"] in ROW_OF and r["model"] in MODEL_FULL.values() and r["method"] in METHODS]


def run_costs(sel: list[dict]) -> dict[str, dict[str, float]]:
    """run_id -> {own_usd (per item), reused (share of items that re-used an answer call), n}."""
    import json
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    from harness import pricing
    want = {r["run_id"]: r for r in sel}
    ids = pa.array(sorted(want), pa.string())
    acc: dict[str, list[float]] = {rid: [0.0, 0.0, 0.0] for rid in want}
    pf = pq.ParquetFile(E.RESULTS_DIR / "predictions.parquet")
    for batch in pf.iter_batches(batch_size=4096, columns=["run_id", "usage"]):
        batch = batch.filter(pc.is_in(batch.column("run_id"), value_set=ids))
        for rid, us in zip(batch.column("run_id").to_pylist(), batch.column("usage").to_pylist()):
            u = json.loads(us) if us else {}
            a = acc[rid]
            a[0] += pricing.usage_cost(want[rid]["model"], u) or 0.0
            a[1] += 1.0 if (u.get("n_calls_reused") or 0) > 0 else 0.0
            a[2] += 1
    return {rid: {"own_usd": a[0] / a[2] if a[2] else math.nan, "reused": a[1] / a[2] if a[2] else math.nan,
                  "n": a[2]} for rid, a in acc.items()}


def parse_stats(sel: list[dict]) -> dict[str, dict[str, Any]]:
    """run_id -> {n (rows), bad (parse_ok False), noconf (no confidence), judge (set of judge models)}.
    Rows, not units (one row per item even for field-level tasks)."""
    import json
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    want = {r["run_id"]: r for r in sel}
    ids = pa.array(sorted(want), pa.string())
    acc = {rid: {"n": 0, "bad": 0, "noconf": 0, "judge": set()} for rid in want}
    pf = pq.ParquetFile(E.RESULTS_DIR / "predictions.parquet")
    for batch in pf.iter_batches(batch_size=8192, columns=["run_id", "parse_ok", "confidence", "method_config"]):
        batch = batch.filter(pc.is_in(batch.column("run_id"), value_set=ids))
        rids = batch.column("run_id").to_pylist()
        ok = batch.column("parse_ok").to_pylist()
        cf = batch.column("confidence").to_pylist()
        mc = batch.column("method_config").to_pylist()
        for rid, o, c, cfg in zip(rids, ok, cf, mc):
            a = acc[rid]
            a["n"] += 1
            a["bad"] += 0 if o else 1
            a["noconf"] += 1 if (c is None or (isinstance(c, float) and math.isnan(c))) else 0
            if cfg and want[rid]["method"] == "llm_judge":
                try:
                    a["judge"].add(json.loads(cfg).get("judge_model"))
                except (ValueError, AttributeError):
                    pass
    return acc


def method_costs(runs: Mapping[str, dict], rc: Mapping[str, dict]) -> dict[str, float]:
    """Total USD per 1k items of each method of one cell: own calls + (share of items that re-used
    an answer call) x the verbalized_numeric run's per-item cost."""
    vn = rc[runs["verbalized_numeric"]["run_id"]]["own_usd"] if "verbalized_numeric" in runs else math.nan
    out = {}
    for m, r in runs.items():
        c = rc[r["run_id"]]
        add = 0.0 if m == "verbalized_numeric" else c["reused"] * vn
        out[m] = 1000.0 * (c["own_usd"] + add)
    return out


# =========================================================================== per-cell analysis

def analyse_cell(units: Mapping[str, list], seed: int, lp: Mapping[str, bool], cost: Mapping[str, float],
                 b: int = B) -> dict[str, Any]:
    """units: method -> [(item_id, unit, conf or nan, correct)]. Returns per method info and, for each
    (metric, branch, gate id), the gate result: gates[(k, br, 'sig' | 'ni<margin>')]."""
    clusters = {m: [u[0] for u in us] for m, us in units.items()}
    universe = sorted(set().union(*[set(c) for c in clusters.values()]), key=str)
    counts = U.cluster_draws(len(universe), b, seed)
    pts: dict[str, dict[str, float | None]] = {k: {} for k in METRICS}
    drs: dict[str, dict[str, np.ndarray]] = {k: {} for k in METRICS}
    info = {}
    for m, us in units.items():
        conf = [None if math.isnan(u[2]) else u[2] for u in us]
        y = [bool(u[3]) for u in us]
        w = U.unit_weights(clusters[m], universe, counts)
        dr = U.weighted_metrics(conf, y, w)
        pt = U.point_metrics(conf, y)
        have = np.array([c for c in conf if c is not None], float)
        yh = np.array([v for c, v in zip(conf, y) if c is not None], bool)
        if have.size and np.unique(have).size == 1:    # constant confidence ranks nothing: AUROC 0.5
            pt["auroc"] = 0.5 if (yh.any() and (~yh).any()) else None
            dr["auroc"] = np.where(dr["n_errors"] > 0, 0.5, np.nan)
        if not have.size:
            pt["auroc"] = None
        pts["cov95"][m], drs["cov95"][m] = pt["cov95"], dr["cov95"]
        pts["auroc"][m], drs["auroc"][m] = pt["auroc"], dr["auroc"]
        info[m] = {"n_units": len(us), "n_items": len(set(clusters[m])), "accuracy": pt["accuracy"],
                   "n_scored": int(have.size), "n_errors": int(sum(not v for v in y))}
    gates: dict[tuple[str, str, str], dict] = {}
    for k in METRICS:
        for br in BRANCHES:
            ms = [m for m in units if br == "all" or not lp[m]]
            p, d = {m: pts[k][m] for m in ms}, {m: drs[k][m] for m in ms}
            sig = top_tier_gate(p, d, cost)
            for m, v in sig.items():
                v["ci"] = U.ci(drs[k][m])[:2]
                v["in_top_sig"] = v["in_top"]
            gates[(k, br, "sig")] = sig
            lbs = ni_lower_bounds(p, d, cost)
            for lvl, margin in enumerate(MARGINS[k]):
                gates[(k, br, gate_id("ni", k, lvl))] = {
                    m: {**sig[m], "lb": lbs[m]["lb"],
                        "in_top": bool(lbs[m]["best"] or (not math.isnan(lbs[m]["lb"]) and lbs[m]["lb"] > -margin))}
                    for m in sig}
    return {"info": info, "gates": gates, "n_clusters": len(universe), "diff": cell_difficulty(info),
            "draws": drs, "points": pts}    # per-resample / point metrics, for the row-level (pooled) gate


def build() -> dict[str, Any]:
    t0 = time.time()
    lp = needs_logprobs()
    rows = E.load_run_rows()
    sel = select_runs(rows)
    units = E.load_units(sel)
    rc = run_costs(sel)
    ps = parse_stats(sel)
    by: dict[tuple[str, str], dict[str, dict]] = {}
    for r in sel:
        by.setdefault((r["variant"], next(k for k, v in DIAG_MODELS.items() if k == r["model"])), {})[r["method"]] = r
    keys = sorted(by, key=lambda k: (TASK_ORDER.index(k[0]), MODEL_ORDER.index(DIAG_MODELS[k[1]])))
    cells = []
    problems = []
    for i, key in enumerate(keys):
        variant, mfull = key
        runs = by[key]
        nval = {m: sum(not math.isnan(u[2]) for u in units[r["run_id"]]) for m, r in runs.items()}
        top = max(nval.values())
        keep = {m: r for m, r in runs.items() if nval[m] >= 0.8 * top}
        for m in set(runs) - set(keep):
            problems.append(f"{variant} / {DIAG_MODELS[mfull]} / {m}: partial run dropped")
        if len(keep) < 2:
            continue
        cost = method_costs(keep, rc)
        res = analyse_cell({m: units[r["run_id"]] for m, r in keep.items()}, SEED + i, lp, cost)
        cells.append({"task": variant, "row": ROW_OF[variant], "model": DIAG_MODELS[mfull], "size": SIZE_OF[DIAG_MODELS[mfull]],
                      "methods": list(keep), "cost": cost,
                      "units": {m: units[r["run_id"]] for m, r in keep.items()}, "run_rows": dict(keep),
                      "parse": {m: {**ps[r["run_id"]], "model_cfg": r["model"]} for m, r in keep.items()}, **res})
    return {"cells": cells, "lp": lp, "problems": problems, "seconds": time.time() - t0}


# =========================================================================== aggregation

def aggregate(cells: list[dict], lp: Mapping[str, bool], gate: str = "ni", level: int = DEFAULT_LEVEL,
              min_err: int = 0) -> dict[tuple, dict]:
    """(row, metric, branch, size) -> {n_cells, summary, rec}; includes the pooled row.
    gate 'ni' (margin at `level`) or 'sig'; min_err > 0 keeps only cells with >= min_err errors."""
    out = {}
    row_names = list(ROWS) + [POOLED]
    for row in row_names:
        for k in METRICS:
            gid = gate_id(gate, k, level)
            for br in BRANCHES:
                for size in SIZES:
                    cs = [c for c in cells if (row == POOLED or c["row"] == row) and (size == "all" or c["size"] == size)
                          and c["diff"]["n_err"] >= min_err and c["gates"].get((k, br, gid))]
                    recs = []
                    for c in cs:
                        for m, g in c["gates"][(k, br, gid)].items():
                            recs.append({"method": m, "in_top": g["in_top"], "value": g["value"], "cost": c["cost"].get(m)})
                    summ = summarize_row(recs)
                    allowed = [m for m in METHODS if br == "all" or not lp[m]]
                    out[(row, k, br, size)] = {"n_cells": len(cs), "summary": summ,
                                               "rec": recommend(summ, len(cs), allowed) if cs else
                                               {"recommended": None, "budget": None, "eligible": [], "n_cells": 0}}
    return out


def all_aggs(cells, lp) -> dict[tuple, dict]:
    """(gate, level, min_err) -> aggregate. Sig ignores the level."""
    out = {("sig", DEFAULT_LEVEL, me): aggregate(cells, lp, "sig", DEFAULT_LEVEL, me) for me in (0, MIN_ERR)}
    for lvl in range(3):
        for me in (0, MIN_ERR):
            out[("ni", lvl, me)] = aggregate(cells, lp, "ni", lvl, me)
    return out


def method_order(cells: list[dict]) -> list[str]:
    """Methods ordered by their median $/1k over all cells where they were run."""
    med = {m: float(np.median([c["cost"][m] for c in cells if m in c["cost"]])) for m in METHODS}
    return sorted(METHODS, key=lambda m: (med[m], m)), med


def gap_table(cells: list[dict]) -> list[dict]:
    """Per method in GAP_METHODS: AUROC gap (method - VN) against error rate across cells (all, and per row
    with >= GAP_MIN_CELLS cells). Returns flat rows incl. the points for the figure."""
    out = []
    groups = [("All cells", cells)] + [(r, [c for c in cells if c["row"] == r]) for r in ROWS]
    for m in GAP_METHODS:
        for name, cs in groups:
            x, y = [], []
            for c in cs:
                g = c["gates"].get(("auroc", "all", gate_id("ni", "auroc")), {})
                if m in g and "verbalized_numeric" in g and g[m]["value"] is not None and g["verbalized_numeric"]["value"] is not None:
                    x.append(c["diff"]["err_rate"])
                    y.append(g[m]["value"] - g["verbalized_numeric"]["value"])
            if len(x) < (GAP_MIN_CELLS if name != "All cells" else 3):
                continue
            out.append({"method": m, "method_label": FULL[m], "group": name, **gap_vs_difficulty(x, y), "mean_gap": float(np.mean(y))})
    return out


def gap_points(cells: list[dict], m: str) -> list[tuple]:
    pts = []
    for c in cells:
        g = c["gates"].get(("auroc", "all", gate_id("ni", "auroc")), {})
        if m in g and "verbalized_numeric" in g and g[m]["value"] is not None and g["verbalized_numeric"]["value"] is not None:
            pts.append((c["diff"]["err_rate"], g[m]["value"] - g["verbalized_numeric"]["value"], c["row"]))
    return pts


def vn_vs_best(agg: Mapping[tuple, dict], k: str) -> list[dict]:
    """Per row (nolp family, all models): VN mean metric, best other non-logprob method by mean metric
    (run in >= half of the cells), the gap, and VN's non-inferiority share (gated among nolp methods)."""
    out = []
    for row in list(ROWS) + [POOLED]:
        a = agg[(row, k, "nolp", "all")]
        s = a["summary"]
        vn = s.get("verbalized_numeric")
        cand = [m for m, v in s.items() if m != "verbalized_numeric" and v["n_run"] >= RUN_MIN * a["n_cells"] - 1e-9
                and not math.isnan(v["mean_value"])]
        if not vn or not cand:
            continue
        bm = max(cand, key=lambda m: (s[m]["mean_value"], m))
        out.append({"row": row, "vn_mean": vn["mean_value"], "best": bm, "best_mean": s[bm]["mean_value"],
                    "gap": s[bm]["mean_value"] - vn["mean_value"], "vn_share": vn["share"], "vn_n": vn["n_run"],
                    "n_cells": a["n_cells"], "vn_ok": vn["share"] >= SHARE_MIN - 1e-12})
    return out


def parse_table(cells: list[dict]) -> list[dict]:
    out = []
    for c in cells:
        for m, p in c["parse"].items():
            out.append({"task": c["task"], "row": c["row"], "model": c["model"], "method": m, "method_label": FULL[m], "n_rows": p["n"],
                        "parse_fail_rate": p["bad"] / p["n"] if p["n"] else math.nan,
                        "no_confidence_rate": p["noconf"] / p["n"] if p["n"] else math.nan,
                        "judge_models": ";".join(sorted(str(j) for j in p["judge"])) if p["judge"] else "",
                        "self_judge": int(bool(p["judge"]) and p["judge"] <= {p["model_cfg"]})})
    return out


# =========================================================================== outputs

def _f(x, nd=3):
    return "" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def long_rows(cells: list[dict], lp: Mapping[str, bool], gate: str = "ni") -> list[dict]:
    out = []
    for c in cells:
        for k in METRICS:
            gid = gate_id(gate, k)
            ga, gn = c["gates"].get((k, "all", gid), {}), c["gates"].get((k, "nolp", gid), {})
            for m in c["methods"]:
                g = ga.get(m)
                if g is None:
                    continue
                n = gn.get(m)
                lo, hi = g["ci"]
                inf = c["info"][m]
                d = c["diff"]
                out.append({"row": c["row"], "task": c["task"], "model": c["model"], "size": c["size"], "method": m,
                            "method_label": FULL[m], "metric": k, "gate": gid, "value": _f(g["value"], 4), "ci_lo": _f(lo, 4), "ci_hi": _f(hi, 4),
                            "is_best": int(g["best"]), "diff_vs_best": _f(g["diff"], 4),
                            "diff_ci_lo": _f(g["lo"], 4), "diff_ci_hi": _f(g["hi"], 4),
                            "ni_lower_bound": _f(g.get("lb"), 4),
                            "p_raw": _f(g["p_raw"], 4), "p_holm": _f(g["p_holm"], 4),
                            "ci_includes_0": int(g["ci_includes_0"]), "in_top_tier": int(g["in_top"]),
                            "in_top_tier_sig": int(g["in_top_sig"]),
                            "in_top_tier_nolp": "" if n is None else int(n["in_top"]),
                            "cost_usd_per_1k": _f(c["cost"].get(m), 4), "needs_logprobs": int(lp[m]),
                            "n_units": inf["n_units"], "n_items": inf["n_items"], "n_scored": inf["n_scored"],
                            "accuracy": _f(inf["accuracy"], 4), "cell_n_errors": d["n_err"],
                            "cell_error_rate": _f(d["err_rate"], 4), "cell_lt30_errors": int(d["low_err"])})
    return out


def cell_rows(cells: list[dict]) -> list[dict]:
    return [{"row": c["row"], "task": c["task"], "model": c["model"], "size": c["size"], "n_items": c["diff"]["n_items"],
             "n_units": c["diff"]["n_units"], "accuracy": _f(c["diff"]["acc"], 4), "n_errors": c["diff"]["n_err"],
             "error_rate": _f(c["diff"]["err_rate"], 4), "lt30_errors": int(c["diff"]["low_err"]),
             "n_methods": len(c["methods"])} for c in cells]


def summary_rows(agg: Mapping[tuple, dict], lp: Mapping[str, bool]) -> list[dict]:
    out = []
    for (row, k, br, size), a in agg.items():
        for m in METHODS:
            s = a["summary"].get(m)
            if s is None:
                continue
            out.append({"row": row, "metric": k, "branch": br, "size": size, "method": m, "n_cells_run": s["n_run"],
                        "n_cells_row": a["n_cells"], "n_top_tier": s["n_top"], "top_tier_share": _f(s["share"], 4),
                        "mean_metric": _f(s["mean_value"], 4), "mean_cost_usd_per_1k": _f(s["mean_cost"], 4),
                        "needs_logprobs": int(lp[m]), "recommended": int(a["rec"]["recommended"] == m),
                        "budget_pick": int(a["rec"]["budget"] == m)})
    return out


def _name(m: str | None, none: str = "no safe default") -> str:
    return none if m is None else FULL[m]


def _sn(m: str | None) -> str:
    return "none" if m is None else FULL[m]


def _cost(a: Mapping, m: str | None) -> str:
    if m is None:
        return "-"
    c = a["summary"][m]["mean_cost"]
    return "n/a" if math.isnan(c) else f"${c:.3f}"


def surprises(agg: Mapping[tuple, dict], cells: list[dict], gid_cov: str) -> list[str]:
    s = []
    rows = list(ROWS) + [POOLED]
    for row in rows:
        for br in BRANCHES:
            rc = agg[(row, "cov95", br, "all")]["rec"]["recommended"]
            ra = agg[(row, "auroc", br, "all")]["rec"]["recommended"]
            if rc != ra:
                s.append(f"{row} ({br}): coverage@95 recommends {_name(rc)} but AUROC recommends {_name(ra)}.")
    for row in rows:
        for k in METRICS:
            for br in BRANCHES:
                r0 = agg[(row, k, br, "all")]["rec"]["recommended"]
                for size in ("small", "large"):
                    r1 = agg[(row, k, br, size)]["rec"]["recommended"]
                    if r1 != r0:
                        s.append(f"{row} ({METRIC_NAME[k]}, {br}): all models -> {_name(r0)}, {size} models only -> {_name(r1)}.")
    for row in rows:
        a = agg[(row, "cov95", "all", "all")]
        if a["rec"]["recommended"] is None and a["rec"]["budget"]:
            s.append(f"{row}: no safe default on coverage@95 (best top-tier share "
                     f"{_name(a['rec']['budget'])} at {a['summary'][a['rec']['budget']]['share']:.0%}).")
    zero = [c for c in cells if all(g["value"] == 0 for g in c["gates"][("cov95", "all", gid_cov)].values())]
    if zero:
        s.append(f"{len(zero)} of {len(cells)} cells have coverage@95 = 0 for every method (95% precision unreachable): "
                 + ", ".join(f"{c['task']}/{c['model']}" for c in zero) + ".")
    return s


def _rec_table(L, agg, k, metric_label, with_notes=True):
    if with_notes:
        L.append("| Task type | Use | $/1k | If budget allows | No-logprobs option | Notes |")
        L.append("|---|---|---|---|---|---|")
    else:
        L.append("| Task type | Use | $/1k | If budget allows | No-logprobs option |")
        L.append("|---|---|---|---|---|")
    for row in list(ROWS) + [POOLED]:
        a, n = agg[(row, k, "all", "all")], agg[(row, k, "nolp", "all")]
        r, rn = a["rec"], n["rec"]
        sh = lambda ag, m: "" if m is None else f"{ag['summary'][m]['share']:.0%}"  # noqa: E731
        base = (f"| {row} | {_name(r['recommended'])} | {_cost(a, r['recommended'])} | {_name(r['budget'])} "
                f"({sh(a, r['budget'])}; {_cost(a, r['budget'])}) | {_name(rn['recommended'])} ({_cost(n, rn['recommended'])})")
        if not with_notes:
            L.append(base + " |")
            continue
        note = [f"{a['n_cells']} cells"]
        if r["recommended"]:
            note.append(f"use: top tier in {sh(a, r['recommended'])}, mean {a['summary'][r['recommended']]['mean_value']:.2f}")
        if r["budget"] and r["budget"] != r["recommended"]:
            note.append(f"budget pick top tier in {sh(a, r['budget'])}, mean {a['summary'][r['budget']]['mean_value']:.2f}")
        if rn["recommended"] is None:
            note.append("no logprob-free method is a safe default")
        L.append(base + f" | {'; '.join(note)} |")


def write_md(cells, aggs, lp, order, med, problems, gate: str = "ni", extras: dict | None = None,
             sens: bool = True, vn: bool = True) -> str:
    agg = aggs[(gate, DEFAULT_LEVEL, 0)]
    L = []
    gname = "per-cell non-inferiority (previous default)" if gate == "ni" else "per-cell significance (earlier gate)"
    L.append(f"# The practitioner map: which confidence method for which task ({gname} gate)\n")
    L.append("Generated by `python -m analysis.map` from the stored results (no API calls). Primary metric: coverage at "
             "95% precision (share of items you can auto-accept, ranked by confidence, with precision >= 0.95; 0 when "
             "unreachable). Secondary: AUROC. Data: Matrix 1 runs (n <= 200 per cell, same items for every method), "
             f"{len(cells)} cells = model x task, 4 models (Llama-3.1-8B, Qwen3-30B, Llama-3.3-70B, Qwen3-235B).\n")
    L.append("## The rule\n")
    if gate == "ni":
        L.append(f"1. Per cell, metric and method family a paired bootstrap (B = {B}, the same resampled items for all methods, "
                 "seed fixed) gives draws of every method's metric. **Non-inferiority gate:** a method is in the **top tier** if the "
                 "one-sided 95% lower bound (5th percentile) of *(method - best)* is greater than -margin. The best is "
                 "**re-selected inside every bootstrap resample** (reference = the max over methods of that resample), so "
                 "the selection bias of choosing the best on the same data is removed (against the fixed point-best, "
                 "differences look smaller and weak methods pass more easily). The point-best method is always top tier. "
                 f"Default margins: AUROC {MARGINS['auroc'][1]}, coverage@95 {MARGINS['cov95'][1]}. Sensitivity at AUROC "
                 f"{MARGINS['auroc'][0]} / {MARGINS['auroc'][2]} and coverage {MARGINS['cov95'][0]} / {MARGINS['cov95'][2]} below. "
                 "The earlier significance gate (best - method, Holm) is kept in `map_sig.*`; CIs and p-values of it stay in `map.csv`.")
    else:
        L.append(f"1. Per cell and metric the best method is found; every other method is compared with it by a paired bootstrap "
                 f"(B = {B}, same resampled items, seed fixed) of best - method. A method is in the **top tier** if it is not "
                 "significantly worse: Holm-adjusted two-sided p >= 0.05 across the (up to 9) comparisons of the cell. "
                 "Low power at n <= 200: weak methods pass. Superseded by the row-level pooled gate (`map.md`).")
    L.append("2. Per task-type row a method's **top-tier share** = cells where it is in the top tier / cells where it was run "
             "(methods not run in a cell are 'not run', not 'worse').")
    L.append(f"3. **Use** = the cheapest method (mean $ per 1k items over its cells) with share >= {SHARE_MIN:.0%} that was run "
             "in >= half of the row's cells. **If budget allows** = the eligible method with the highest share (ties: higher "
             "mean metric, then cheaper). No eligible method reaching the share -> **no safe default**.")
    L.append("4. **No-logprobs option**: the same, with only methods that need no token logprobs, and with the best method "
             "(and the per-resample best) and tiers recomputed inside that family.")
    L.append("5. Cost = the method's own calls plus, if it re-uses another run's answer call (Self-probing (verbalized), Self-judge, "
             "Adversarial (exploratory), P(TRUE) token prob., Yes/No + probability; on bfcl_mt also the token-probability, "
             "stated-category and single-call scores that rate the same rollout), the Stated number run's cost per item. "
             "DeepInfra list prices (harness/pricing.py).\n")
    L.append("## Recommendation table (coverage@95, all four models)\n")
    _rec_table(L, agg, "cov95", "")
    L.append("\nSame table on AUROC:\n")
    _rec_table(L, agg, "auroc", "", with_notes=False)

    if gate in ("ni", "pool") and extras:
        if sens:
            L.append("\n## Sensitivity to the margin (Use for all methods | Use without logprobs)\n")
        for k in (METRICS if sens else ()):
            L.append(f"{METRIC_NAME[k]}; margins " + " / ".join(f"{LEVEL_NAME[i]} {MARGINS[k][i]:g}" for i in range(3)) + ":\n")
            L.append("| Task type | " + " | ".join(f"margin {MARGINS[k][i]:g}: all / no-logprobs" for i in range(3)) + " |")
            L.append("|---|---|---|---|")
            for row in list(ROWS) + [POOLED]:
                cs = []
                for lvl in range(3):
                    ag = aggs[("ni", lvl, 0)]
                    cs.append(f"{_sn(ag[(row, k, 'all', 'all')]['rec']['recommended'])} / {_sn(ag[(row, k, 'nolp', 'all')]['rec']['recommended'])}")
                L.append(f"| {row} | " + " | ".join(cs) + " |")
            L.append("")

        L.append("## Difficulty and power (errors per cell)\n")
        L.append("Errors = wrong units (round(units x (1 - accuracy)), verbalized_numeric's answers; units are fields for SROIE/BC5CDR, "
                 f"items elsewhere). Cells with fewer than {MIN_ERR} errors are flagged: too few errors to rank methods.\n")
        L.append("| Task type | Cells | Flagged (< 30 errors) | Median errors | Median error rate |")
        L.append("|---|---|---|---|---|")
        for row in list(ROWS) + [POOLED]:
            cs = [c for c in cells if row == POOLED or c["row"] == row]
            L.append(f"| {row} | {len(cs)} | {sum(c['diff']['low_err'] for c in cs)} | "
                     f"{np.median([c['diff']['n_err'] for c in cs]):.0f} | {np.median([c['diff']['err_rate'] for c in cs]):.2f} |")
        L.append("\nAll cells (errors / units; * = flagged):\n")
        L.append("| Task | Model | Units | Accuracy | Errors | |")
        L.append("|---|---|---|---|---|---|")
        for c in cells:
            d = c["diff"]
            L.append(f"| {c['task']} | {c['model']} | {d['n_units']} | {d['acc']:.2f} | {d['n_err']} | {'*' if d['low_err'] else ''} |")
        L.append(f"\n### Recommendations restricted to cells with >= {MIN_ERR} errors (coverage@95 | AUROC; Use for all methods / Use without logprobs)\n")
        L.append("| Task type | Cells kept / all | cov@95 all | cov@95 no-logprobs | AUROC all | AUROC no-logprobs | Changed? |")
        L.append("|---|---|---|---|---|---|---|")
        a0, a1 = aggs[("ni", DEFAULT_LEVEL, 0)], aggs[("ni", DEFAULT_LEVEL, MIN_ERR)]
        for row in list(ROWS) + [POOLED]:
            cs_all, cs_kept = a0[(row, "cov95", "all", "all")]["n_cells"], a1[(row, "cov95", "all", "all")]["n_cells"]
            cols, ch = [], False
            for k in METRICS:
                for br in BRANCHES:
                    r0 = a0[(row, k, br, "all")]["rec"]["recommended"]
                    r1 = a1[(row, k, br, "all")]["rec"]["recommended"] if cs_kept else None
                    ch |= r0 != r1
                    cols.append(f"{_sn(r0)} -> {_sn(r1)}")
            L.append(f"| {row} | {cs_kept} / {cs_all} | " + " | ".join(cols) + f" | {'yes' if ch else 'no'} |")

        L.append("\n## Does the advantage over verbalized_numeric (VN) grow with difficulty?\n")
        L.append("Per cell: AUROC gap = method - VN (all-methods family) against the cell's error rate (1 - VN accuracy). "
                 f"Spearman rho over cells with a bootstrap 95% CI resampling cells (B = {GAP_B}); the split compares mean gap in "
                 f"cells with error rate <= the median vs above it. Rows with at least {GAP_MIN_CELLS} cells only. "
                 "Figure: `figures/map_gap_vs_difficulty.png`.\n")
        L.append("| Method | Group | Cells | Mean gap | rho [95% CI] | Gap, easier half | Gap, harder half |")
        L.append("|---|---|---|---|---|---|---|")
        for g in extras["gap"]:
            L.append(f"| {FULL[g['method']]} | {g['group']} | {g['n']} | {g['mean_gap']:+.3f} | {_f(g['rho'], 2)} "
                     f"[{_f(g['lo'], 2)}, {_f(g['hi'], 2)}] | {g['gap_low']:+.3f} (n={g['n_low']}) | {g['gap_high']:+.3f} (n={g['n_high']}) |")

        if vn:
            L.append("\n## Stated number (VN) against the best other non-logprob method, per row (per-cell gate)\n")
            L.append("Means over the row's cells (no-logprobs family; the best other method is chosen by mean metric among methods run in "
                     "at least half of the row's cells). VN share = share of cells where VN is non-inferior at the default margin, "
                     "gated among the non-logprob methods.\n")
        for k in (METRICS if vn else ()):
            L.append(f"{METRIC_NAME[k]} (margin {MARGINS[k][DEFAULT_LEVEL]:g}):\n")
            L.append("| Task type | VN mean | Best other | Its mean | Gap | VN non-inferior in |")
            L.append("|---|---|---|---|---|---|")
            for r in extras["vn"][k]:
                L.append(f"| {r['row']} | {r['vn_mean']:.3f} | {FULL[r['best']]} | {r['best_mean']:.3f} | {r['gap']:+.3f} | "
                         f"{r['vn_share']:.0%} of {r['vn_n']} cells{' (passes 75%)' if r['vn_ok'] else ''} |")
            L.append("")

        L.append("## Parsing and fallbacks (from the stored rows; one row = one item)\n")
        L.append("`parse fail` = rows with parse_ok False (any parse error, including recoverable ones such as a clamped value); "
                 "`no conf` = rows with no usable confidence (never auto-accepted, ignored by AUROC). Rates over the method's cells.\n")
        L.append("| Method | Cells | Mean parse fail | Max cell parse fail | Mean no conf | Max cell no conf | Worst cell (no conf) |")
        L.append("|---|---|---|---|---|---|---|")
        pr = extras["parse"]
        for m in order:
            rs = [r for r in pr if r["method"] == m]
            if not rs:
                continue
            w = max(rs, key=lambda r: r["no_confidence_rate"])
            L.append(f"| {FULL[m]} | {len(rs)} | {np.mean([r['parse_fail_rate'] for r in rs]):.1%} | "
                     f"{max(r['parse_fail_rate'] for r in rs):.1%} | {np.mean([r['no_confidence_rate'] for r in rs]):.1%} | "
                     f"{max(r['no_confidence_rate'] for r in rs):.1%} | {w['task']}/{w['model']} {w['no_confidence_rate']:.0%} |")
        jr = [r for r in pr if r["method"] == "llm_judge"]
        L.append(f"\nSelf-judge runs where the judge model equals the answering model: {sum(r['self_judge'] for r in jr)} of {len(jr)} cells "
                 f"(judge models seen: {', '.join(sorted({r['judge_models'] for r in jr if r['judge_models']})) or 'n/a'}).\n")
        L.append("### How the Self-judge and Adversarial (exploratory) methods work (from `methods/llm_judge.py`, `methods/adversarial.py`)\n")
        L.append("- **Self-judge** (code key `llm_judge`) re-uses the answerer's verbalized_numeric answer; a separate call with the task, the answer and a "
                 "'third-party reviewer' framing returns JSON {reasoning, p_correct 0-100}; confidence = p_correct. `judge_model` "
                 "defaults to None = **the same model as the answerer (self-judging)**; `harness/run.py` only passes another judge if "
                 "`--judge-model` is given, and the stored runs of this map are self-judged (count above). Temperature 0, JSON mode. "
                 "On RewardBench/MT-Bench the 'answer' is itself a judge verdict, so this is meta-judging.")
        L.append("- **Adversarial (exploratory)** (code key `adversarial`) re-uses the verbalized_numeric answer and first confidence, then (1) the same model argues the strongest "
                 "different answer (code: the most plausible failing input), (2) the same model sees the task, its answer, its first stated "
                 "confidence and the critic's argument and re-rates its confidence in the ORIGINAL answer (0-100) and says whether it would "
                 "switch. Confidence = the re-rated number; the answer is never changed. Two extra calls, all by the answering model.")
        L.append("- Both are therefore verbalized self-reports by the same model, anchored on its own answer (ADV is also anchored on its "
                 "stated first confidence). Weak ranking can come from the shared blind spots of self-review rather than from parsing; "
                 "see the parse table.\n")

    L.append("\n## Token-logprob classification (from `needs_logprobs` on the method classes in `methods/`)\n")
    L.append("| Method (code key) | Needs logprobs | Median $/1k over cells |")
    L.append("|---|---|---|")
    for m in order:
        L.append(f"| {FULL[m]} (`{m}`) | {'yes' if lp[m] else 'no'} | ${med[m]:.3f} |")
    L.append("\nLogprob methods: Token probability, Single call (logprobs=True; token probabilities of the answer), P(TRUE) token "
             "prob. (first-token TRUE/FALSE probability). All others use text only.\n")
    for br, title in (("all", "Robustness by model size (coverage@95; Use / budget pick)"),
                      ("nolp", "No-logprobs branch (coverage@95; Use / budget pick)")):
        L.append(f"## {title}\n" if br == "all" else f"\n{title}:\n")
        if br == "all":
            L.append("small = Llama-3.1-8B + Qwen3-30B, large = Llama-3.3-70B + Qwen3-235B; same rule within each group.\n")
        L.append("| Task type | all models | small | large | changes? |")
        L.append("|---|---|---|---|---|")
        for row in list(ROWS) + [POOLED]:
            rs = [agg[(row, "cov95", br, z)]["rec"] for z in SIZES]
            fmt = lambda r: f"{_name(r['recommended'])} / {_name(r['budget'], '-')}"  # noqa: E731
            ch = "yes" if len({r["recommended"] for r in rs}) > 1 else "no"
            L.append(f"| {row} | {fmt(rs[0])} | {fmt(rs[1])} | {fmt(rs[2])} | {ch} |")
    L.append("\n## Per-method top-tier share by row (coverage@95, all models; n run / n cells)\n")
    L.append("| Task type | " + " | ".join(FULL[m] for m in order) + " |")
    L.append("|---|" + "---|" * len(order))
    for row in list(ROWS) + [POOLED]:
        a = agg[(row, "cov95", "all", "all")]
        cx = []
        for m in order:
            s = a["summary"].get(m)
            cx.append("-" if s is None else f"{s['share']:.0%} ({s['n_run']}/{a['n_cells']})")
        L.append(f"| {row} | " + " | ".join(cx) + " |")
    L.append("\n## Things that may be surprising (generated)\n")
    for x in surprises(agg, cells, gate_id(gate, "cov95")) or ["(none)"]:
        L.append(f"- {x}")
    if problems:
        L.append("\n## Data notes\n")
        L += [f"- {p}" for p in problems]
    L.append("\nCaveats: n <= 200 items per cell, so many cells have few errors and wide intervals; cells with < 30 errors are "
             "flagged. The non-inferiority margin is a judgement (see the sensitivity table), not an estimate. Cost shares one "
             "price list across tasks; $ per 1k items differ by orders of magnitude between tasks (bfcl_mt rollouts are ~100x a "
             "classification call). Means in the VN table are over each method's own cells.\n")
    return "\n".join(L) + "\n"


# =========================================================================== row-level (pooled) gate

ROW_NAMES = list(ROWS) + [POOLED]
DIFF_SCALE = {"auroc": 0.15, "cov95": 0.40}      # colour scale of the pooled-difference heatmap
KEY_METHODS = ["verbalized_numeric", "verbalized_categorical", "token_logprobs", "single_call", "self_consistency"]


def pool_aggs(cells: list[dict], lp: Mapping[str, bool]) -> dict[tuple, dict | None]:
    """(row, metric, branch, size, e30) -> map_pool.pooled_vs_reference result (None = nothing eligible).
    e30 = True keeps only cells with >= MIN_ERR errors."""
    out: dict[tuple, dict | None] = {}
    for ri, row in enumerate(ROW_NAMES):
        for size in SIZES:
            for e30 in (False, True):
                cs = [c for c in cells if (row == POOLED or c["row"] == row) and (size == "all" or c["size"] == size)
                      and (not e30 or c["diff"]["n_err"] >= MIN_ERR)]
                for k in METRICS:
                    if not cs:
                        for br in BRANCHES:
                            out[(row, k, br, size, e30)] = None
                        continue
                    P, D, Cst = PL.cell_arrays(cs, k, METHODS)
                    for br in BRANCHES:
                        allowed = [br == "all" or not lp[m] for m in METHODS]
                        out[(row, k, br, size, e30)] = PL.pooled_vs_reference(P, D, Cst, METHODS, allowed, seed=PL.POOL_SEED + ri)
    return out


def pool_rec(pagg: Mapping, row: str, k: str, br: str, level: int = DEFAULT_LEVEL, size: str = "all", e30: bool = False) -> dict:
    return PL.recommend_pooled(pagg.get((row, k, br, size, e30)), MARGINS[k][level])


def _ds(s: Mapping[str, float], d="d", lo="lo", hi="hi", nd: int = 3) -> str:
    if s is None or d not in s or math.isnan(s[d]):
        return "n/a"
    return f"{s[d]:+.{nd}f} [{s[lo]:+.{nd}f}, {s[hi]:+.{nd}f}]"


def pool_long_rows(pagg: Mapping, lp: Mapping[str, bool]) -> list[dict]:
    out = []
    for (row, k, br, size, e30), res in pagg.items():
        if res is None:
            continue
        recs = [PL.recommend_pooled(res, MARGINS[k][lvl]) for lvl in range(3)]
        for m, s in res["stats"].items():
            ni = [PL.is_ni(s, res["ref"], m, MARGINS[k][lvl]) for lvl in range(3)]
            out.append({"row": row, "size": size, "min_cell_errors": MIN_ERR if e30 else 0, "metric": k, "branch": br,
                        "method": m, "method_label": FULL[m], "reference": res["ref"], "reference_label": FULL[res["ref"]],
                        "n_cells_row": res["n_cells"], "n_cells_method": s["n_run"], "pooled_mean_metric": _f(s["mean"], 4),
                        "diff_vs_ref": _f(s["d"], 4), "ci_lo": _f(s["lo"], 4), "ci_hi": _f(s["hi"], 4),
                        "n_cells_with_ref": s["n_both"], "is_reference": int(m == res["ref"]),
                        **{f"ni_margin_{MARGINS[k][lvl]:g}": int(ni[lvl]) for lvl in range(3)},
                        "non_inferior_default": int(ni[DEFAULT_LEVEL]),
                        "use_default": int(recs[DEFAULT_LEVEL]["recommended"] == m),
                        "diff_vs_token_probability": _f(s.get("dtl"), 4), "tl_ci_lo": _f(s.get("tlo"), 4),
                        "tl_ci_hi": _f(s.get("thi"), 4), "cost_usd_per_1k": _f(s["cost"], 4), "needs_logprobs": int(lp[m])})
    return out


def pool_summary_rows(pagg: Mapping) -> list[dict]:
    out = []
    for row in ROW_NAMES:
        for k in METRICS:
            for br in BRANCHES:
                res = pagg.get((row, k, br, "all", False))
                if res is None:
                    continue
                for lvl in range(3):
                    r = PL.recommend_pooled(res, MARGINS[k][lvl])
                    u, st = r["recommended"], res["stats"]
                    out.append({"row": row, "metric": k, "branch": br, "margin": MARGINS[k][lvl],
                                "margin_level": LEVEL_NAME[lvl], "n_cells": res["n_cells"], "use": u, "use_label": FULL[u],
                                "use_cost_usd_per_1k": _f(st[u]["cost"], 4), "use_diff_vs_ref": _f(st[u]["d"], 4),
                                "use_ci_lo": _f(st[u]["lo"], 4), "use_ci_hi": _f(st[u]["hi"], 4), "reference": res["ref"],
                                "reference_label": FULL[res["ref"]], "reference_pooled_mean": _f(st[res["ref"]]["mean"], 4),
                                "n_non_inferior": len(r["ni"])})
    return out


def _pool_rec_table(L, pagg, k, with_notes: bool = True):
    L.append("| Task type | Use (cheapest non-inferior) | $/1k | Use: pooled difference vs reference [95% CI] | If budget allows (reference) | $/1k | "
             "No-logprobs: Use | $/1k | No-logprobs: difference vs its reference [95% CI] | No-logprobs reference |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for row in ROW_NAMES:
        a, n = pagg.get((row, k, "all", "all", False)), pagg.get((row, k, "nolp", "all", False))
        ra, rn = pool_rec(pagg, row, k, "all"), pool_rec(pagg, row, k, "nolp")
        ua, un = ra["recommended"], rn["recommended"]
        cst = lambda res, m: "-" if m is None else ("n/a" if math.isnan(res["stats"][m]["cost"]) else f"${res['stats'][m]['cost']:.3f}")  # noqa: E731
        L.append(f"| {row} | {_name(ua)} | {cst(a, ua)} | {_ds(a['stats'][ua]) if ua else '-'} | {_name(ra['budget'], '-')} | {cst(a, ra['budget'])} | "
                 f"{_name(un)} | {cst(n, un)} | {_ds(n['stats'][un]) if un else '-'} | {_name(rn['budget'], '-')} |")


def _pool_diff_table(L, pagg, k, br, order, vs_tl: bool = False):
    cols = [m for m in order if (not vs_tl or m != "token_logprobs")]
    L.append("| Task type | Reference | " + " | ".join(FULL[m] for m in cols) + " |")
    L.append("|---|---|" + "---|" * len(cols))
    for row in ROW_NAMES:
        res = pagg.get((row, k, br, "all", False))
        if res is None or (vs_tl and res["tl"] is None):
            continue
        cx = []
        for m in cols:
            s = res["stats"].get(m)
            if s is None:
                cx.append("-")
            elif vs_tl:
                cx.append(_ds(s, "dtl", "tlo", "thi", 2))
            else:
                ni = PL.is_ni(s, res["ref"], m, MARGINS[k][DEFAULT_LEVEL])
                cx.append(("**ref** " + f"{s['mean']:.3f}") if m == res["ref"] else _ds(s, nd=2) + (" ✓" if ni else ""))
        L.append(f"| {row} | {FULL[res['tl'] if vs_tl else res['ref']]} | " + " | ".join(cx) + " |")


def write_md_pool(cells, aggs, pagg, lp, order, med, problems, extras, cal, power_note: str) -> str:
    """Primary map.md: the row-level pooled gate (+ the per-cell sections that are still informative)."""
    L = []
    m_a, m_c = MARGINS["auroc"][DEFAULT_LEVEL], MARGINS["cov95"][DEFAULT_LEVEL]
    L.append("# The practitioner map: which confidence method for which task (row-level pooled gate)\n")
    L.append("Generated by `python -m analysis.map` from the stored results (no API calls). Primary metric: coverage at 95% precision "
             "(share of items you can auto-accept, ranked by confidence, with precision >= 0.95; 0 when unreachable). Secondary: "
             f"AUROC. Data: Matrix 1 runs (n <= 200 items per cell, same items for every method), {len(cells)} cells = model x task, "
             "4 models (Llama-3.1-8B, Qwen3-30B, Llama-3.3-70B, Qwen3-235B). The previous per-cell gates are kept in "
             "`map_cellni.*` (non-inferiority, best re-selected per resample) and `map_sig.*` (significance).\n")
    L.append("## Method names (display labels; code keys unchanged)\n")
    L.append("| Label | Code key | What it is |\n|---|---|---|")
    what = {"verbalized_numeric": "the model states a 0-100 confidence next to its answer",
            "verbalized_categorical": "the model states High / Medium / Low (read as 0.9 / 0.6 / 0.3)",
            "self_consistency": "agreement among sampled answers",
            "p_true": "a second call asks the same model for a stated 0-100 probability that its proposed answer is correct",
            "token_logprobs": "probability of the answer tokens (needs logprobs)",
            "llm_judge": "a second call by the SAME model rates the answer (JSON p_correct)",
            "adversarial": "two extra calls (critique, then re-rating); exploratory",
            "p_true_bc": "Bouchard & Chauhan scorer: probability of the first token TRUE (needs logprobs)",
            "verbalized_bc": "Bouchard & Chauhan scorer: 'Guess: Yes/No, Probability: x'",
            "single_call": "answer + stated confidence in one call, scored by the answer-span token probability (needs logprobs)",
            "llm_judge_x": "same judge prompt as Self-judge, but DeepSeek-V3.2 (a different model, no gold answer) rates every model's "
                           "re-used answer; cost = the judge call at DeepSeek prices + the re-used answer",
            "verbalized_top2": "Tian et al. 2023 top-2: one call gives two guesses with probabilities 0-1; answer = guess 1, "
                               "confidence = its probability (classification, judging, When2Call only)"}
    for m in METHODS:
        L.append(f"| {FULL[m]} | `{m}` | {what[m]} |")
    L.append("\n**Why the renamed labels.** *Self-probing (verbalized)* (`p_true`; Xiong et al.'s self-probing, earlier labelled 'Stated P(correct)') is a verbalized number: the model is asked for a probability in "
             "text, it is NOT Kadavath et al.'s logit-based P(True) (that is closer to *P(TRUE) token prob.*, `p_true_bc`, which reads "
             "a token probability, but with a different prompt; see below). *Self-judge* (`llm_judge`) uses the answering model itself as "
             "the judge (every stored run is self-judged), so it is not an independent judge; *Cross-model judge (DeepSeek-V3.2)* "
             "(`llm_judge_x`) is the independent version: the same prompt, DeepSeek-V3.2 (a different model that never sees the "
             "gold answer) rates the re-used answer of each of the four models. *Top-2 stated probability* (`verbalized_top2`) is run only "
             "on classification, judging and When2Call, so it enters pooled comparisons only over those cells. *Adversarial (exploratory)* is an ad hoc "
             "two-call protocol, not an established method.\n")
    L.append("## The rule (default: row-level pooled non-inferiority)\n")
    L.append("1. Per task-type row and metric, take the paired difference *(method - reference)* in every cell of the row (model x task; "
             "up to 200 items per cell, the same items for all methods) and average it over the row's cells. A **two-stage cluster "
             f"bootstrap** ({PL.POOL_B} resamples) gives its 95% CI: resample the row's cells with replacement (between-cell "
             "heterogeneity), and for each selected cell take an independent item-bootstrap draw (items resampled within the cell, "
             "paired across methods). Cells where the method or the reference is not run drop out of that method's mean.")
    L.append("2. **Reference**, fixed once from the point estimates and never re-selected: the method with the highest pooled mean among "
             "the methods run in at least half of the row's cells, for all methods (the *with-logprobs* branch) and for the "
             "no-logprobs methods only (the *no-logprobs* branch). The difference to Token probability is reported separately. "
             "Choosing the reference on the same data makes the other methods look slightly worse than they are (winner's curse), "
             "so the test errs on the safe side.")
    L.append(f"3. A method is **non-inferior** if the lower end of its 95% CI of *(method - reference)* is above *-margin*; the reference "
             f"always is. Default margins: AUROC {m_a}, coverage@95 {m_c}; sensitivity at AUROC {MARGINS['auroc'][0]} / "
             f"{MARGINS['auroc'][2]} and coverage {MARGINS['cov95'][0]} / {MARGINS['cov95'][2]}.")
    L.append("4. **Use** = the cheapest non-inferior method (mean $ per 1k items over its cells; incl. the answer call it re-uses). "
             "**If budget allows** = the reference. Both for each branch and metric.")
    L.append("5. Cluster unit = item within a cell, cell within a row. Cells of one row share items (the same benchmark, four models; "
             "RewardBench and its flipped variant use the same items) and a row has only 1-16 cells, so the cell-resampling "
             "part is coarse: with few cells a percentile bootstrap understates between-cell heterogeneity somewhat. The CIs are best "
             "read as approximate.\n")
    L.append("## Recommendation table, coverage@95 (all four models)\n")
    L.append(f"Margin {m_c}. Pooled difference = mean over the row's cells of (method coverage - reference coverage).\n")
    _pool_rec_table(L, pagg, "cov95")
    L.append("\n## Recommendation table, AUROC\n")
    L.append(f"Margin {m_a}.\n")
    _pool_rec_table(L, pagg, "auroc")
    for k in METRICS:
        for br, bt in (("all", "all methods"), ("nolp", "no-logprobs methods")):
            L.append(f"\n## Pooled difference vs the reference: {METRIC_NAME[k]}, {bt}\n")
            L.append(f"Mean over the row's cells with 95% CI; **ref** = the reference (its pooled mean is shown); ✓ = non-inferior at margin "
                     f"{MARGINS[k][DEFAULT_LEVEL]:g}; - = not run in half of the cells (or needs logprobs).\n")
            _pool_diff_table(L, pagg, k, br, order)
        L.append(f"\n### {METRIC_NAME[k]}: difference vs Token probability (all methods)\n")
        _pool_diff_table(L, pagg, k, "all", order, vs_tl=True)
    L.append("\n## Sensitivity to the margin (Use for all methods | Use without logprobs)\n")
    for k in METRICS:
        L.append(f"\n{METRIC_NAME[k]}; margins " + " / ".join(f"{LEVEL_NAME[i]} {MARGINS[k][i]:g}" for i in range(3)) + ":\n")
        L.append("| Task type | " + " | ".join(f"margin {MARGINS[k][i]:g}: all / no-logprobs" for i in range(3)) + " |")
        L.append("|---|---|---|---|")
        for row in ROW_NAMES:
            cs = [f"{_sn(pool_rec(pagg, row, k, 'all', lvl)['recommended'])} / {_sn(pool_rec(pagg, row, k, 'nolp', lvl)['recommended'])}"
                  for lvl in range(3)]
            L.append(f"| {row} | " + " | ".join(cs) + " |")
    L.append("\n## Comparison with the per-cell gates (Use, default margins)\n")
    ni, sg = aggs[("ni", DEFAULT_LEVEL, 0)], aggs[("sig", DEFAULT_LEVEL, 0)]
    for k in METRICS:
        L.append(f"\n{METRIC_NAME[k]}:\n")
        L.append("| Task type | Branch | Pooled (new default) | Per-cell non-inferiority (`map_cellni`) | Per-cell significance (`map_sig`) |")
        L.append("|---|---|---|---|---|")
        for row in ROW_NAMES:
            for br in BRANCHES:
                L.append(f"| {row} | {'all' if br == 'all' else 'no-logprobs'} | {_sn(pool_rec(pagg, row, k, br)['recommended'])} | "
                         f"{_sn(ni[(row, k, br, 'all')]['rec']['recommended'])} | {_sn(sg[(row, k, br, 'all')]['rec']['recommended'])} |")
    L.append("\n## Robustness (Use at the default margin: all models / small models / large models / cells with >= 30 errors)\n")
    for k in METRICS:
        L.append(f"\n{METRIC_NAME[k]}:\n")
        L.append("| Task type | Branch | All | Small (8B, 30B) | Large (70B, 235B) | >= 30 errors only |")
        L.append("|---|---|---|---|---|---|")
        for row in ROW_NAMES:
            for br in BRANCHES:
                xs = [_sn(pool_rec(pagg, row, k, br, size=z)["recommended"]) for z in SIZES] + \
                     [_sn(pool_rec(pagg, row, k, br, e30=True)["recommended"]) if pagg.get((row, k, br, "all", True)) else "-"]
                L.append(f"| {row} | {'all' if br == 'all' else 'no-logprobs'} | " + " | ".join(xs) + " |")
    L.append("\n## Power by sample size\n")
    L.append(power_note + "\n")
    L += cal
    # the per-cell sections that stay informative: difficulty, gap vs difficulty, parsing, token-logprob classification
    base = write_md(cells, aggs, lp, order, med, problems, "ni", extras, sens=False, vn=False)
    keep = ("Difficulty and power", "Does the advantage", "Parsing and fallbacks", "Token-logprob classification", "Data notes")
    for sec in base.split("\n## ")[1:]:
        if sec.startswith(keep):
            L.append("\n## " + sec.rstrip("\n"))
    L.append("\nCaveats: n <= 200 items per cell, so many cells have few errors and wide intervals (see power.md); cells with < 30 "
             "errors are flagged. The margin is a judgement, not an estimate. Rows have 1-16 cells (all four models on 1-4 tasks), so "
             "'pooled' means over a handful of cells, not a random sample of tasks. Cost uses one price list across tasks; $ per 1k "
             "items differ by orders of magnitude between tasks (bfcl_mt rollouts are ~100x a classification call).\n")
    return "\n".join(L) + "\n"


def make_pool_figure(pagg, lp, order, med, k, stem) -> None:
    """Two panels: (a) all methods, (b) no-logprobs methods. Cell colour = pooled mean difference vs the reference
    (dark = at the reference, light = far below), bold number = difference, small = 95% CI; check = non-inferior."""
    import textwrap
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, Rectangle
    cmap = LinearSegmentedColormap.from_list("close", ["#e8f0fb", "#9ec1ee", "#3a7bd5", "#12407f"])
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "pdf.fonttype": 42, "ps.fonttype": 42, "hatch.linewidth": 0.35})
    nlp = [m for m in order if not lp[m]]
    marg, scale = MARGINS[k][DEFAULT_LEVEL], DIFF_SCALE[k]
    mn = "−"
    fmt = lambda x, nd=2: (f"{x:+.{nd}f}").replace("-", mn)  # noqa: E731
    fig, axes = plt.subplots(2, 1, figsize=(7.4, 8.8))
    for ax, br, cols, title in ((axes[0], "all", order, "(a) All methods (token logprobs available)"),
                                (axes[1], "nolp", nlp, "(b) No-logprobs methods only, own reference")):
        for i, row in enumerate(ROW_NAMES):
            res = pagg.get((row, k, br, "all", False))
            for j, m in enumerate(cols):
                s = res["stats"].get(m) if res else None
                if s is None:
                    ax.add_patch(Rectangle((j, i), 1, 1, facecolor="#d9d9d9", edgecolor="white", lw=1.5))
                    ax.text(j + .5, i + .5, "not run\nin half", ha="center", va="center", fontsize=5.5, color="#555")
                    continue
                ref = m == res["ref"]
                ok = PL.is_ni(s, res["ref"], m, marg)
                frac = 1.0 if ref else max(0.0, min(1.0, 1 + s["d"] / scale))
                ax.add_patch(Rectangle((j, i), 1, 1, facecolor=cmap(frac), edgecolor="white", lw=1.5))
                if not ok:
                    ax.add_patch(Rectangle((j, i), 1, 1, facecolor="none", edgecolor=(1, 1, 1, 0.55), lw=0, hatch="//"))
                col = "white" if (frac > 0.55 and ok) else "#10233f"
                box = None if ok else dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.85)
                if ref:
                    ax.text(j + .5, i + .38, "ref", ha="center", va="center", fontsize=8, fontweight="bold", color=col)
                    ax.text(j + .5, i + .72, f"{s['mean']:.2f}", ha="center", va="center", fontsize=6, color=col)
                else:
                    ax.text(j + .5, i + .36, fmt(s["d"]), ha="center", va="center", fontsize=8, fontweight="bold", color=col, bbox=box)
                    ax.text(j + .5, i + .74, f"[{fmt(s['lo'])[0:]}, {fmt(s['hi'])}]".replace("+", ""), ha="center", va="center",
                            fontsize=4.8, color=col, bbox=box)
                    if ok:
                        ax.text(j + .08, i + .2, "✓", ha="left", va="center", fontsize=7, color=col, fontweight="bold")
            r = pool_rec(pagg, row, k, br)
            if r["recommended"]:
                ax.add_patch(Rectangle((cols.index(r["recommended"]) + .04, i + .04), .92, .92, facecolor="none", edgecolor="#111", lw=2.4))
            if r["budget"] and r["budget"] != r["recommended"] and r["budget"] in cols:
                ax.add_patch(Rectangle((cols.index(r["budget"]) + .04, i + .04), .92, .92, facecolor="none", edgecolor="#111", lw=1.4, linestyle=(0, (2, 1.5))))
        ax.set_xlim(0, len(order))
        ax.set_ylim(len(ROW_NAMES), 0)
        ax.set_yticks([i + .5 for i in range(len(ROW_NAMES))])
        ylab = []
        for row in ROW_NAMES:
            res = pagg.get((row, k, br, "all", False))
            ylab.append((row.replace(": ", ":\n") if row.startswith("Tool") else row) + f"\n[{res['n_cells'] if res else 0} cells]")
        ax.set_yticklabels(ylab, fontsize=6.8)
        ax.set_xticks([j + .5 for j in range(len(cols))])
        ax.set_xticklabels(["\n".join(textwrap.wrap(FULL[m], 20)) + (chr(0x2020) if lp[m] else "") + f"\n${med[m]:.2f}/1k" for m in cols],
                           rotation=35, ha="right", rotation_mode="anchor", fontsize=6.3)
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(title + f": {METRIC_NAME[k]}", loc="left", fontsize=8.5, fontweight="bold")
        ax.axhline(len(ROW_NAMES) - 1, color="#888", lw=0.6)
    h = [Line2D([0], [0], color="#111", lw=2.4, label="Use (cheapest non-inferior)"),
         Line2D([0], [0], color="#111", lw=1.4, ls=(0, (2, 1.5)), label="If budget allows\n(= the reference)"),
         Patch(facecolor="#9ec1ee", edgecolor="white", hatch="//", label="not shown non-inferior"),
         Patch(facecolor="#d9d9d9", label="run in < half of cells")]
    axes[1].legend(handles=h, loc="center left", bbox_to_anchor=(len(nlp) / len(order) + 0.02, 0.45), frameon=False, fontsize=6.6)
    fig.text(0.01, 0.005, f"Cell: pooled mean difference to the reference {mn} bold {mn} with 95% CI below (two-stage bootstrap over cells and items); "
             f"✓ = CI lower bound > {mn}{marg:g}.\nref = the row's best method by pooled mean (its mean {METRIC_NAME[k]} shown). "
             f"{chr(0x2020)} = needs token logprobs. Methods ordered by median $ per 1k items.", fontsize=6.0, color="#444", va="bottom")
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    FIG_DIR.mkdir(exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300)
    fig.savefig(FIG_DIR / f"{stem}.pdf")
    plt.close(fig)


# =========================================================================== calibration + power sections

def calibration_rows(cells: list[dict]) -> list[dict]:
    sel = [r for c in cells for m, r in c["run_rows"].items() if m == "single_call"]
    scv = CAL.load_single_call_vn(sel) if sel else {}
    rows = []
    for c in cells:
        rr = c["run_rows"].get("single_call")
        rows += CAL.cell_calibration(c, scv.get(rr["run_id"]) if rr else None)
    return rows


def calibration_summary(rows: list[dict], seed: int = SEED, b: int = 2000) -> dict:
    """Row-level means of ECE / Brier / AUROC per signal; paired (signal - TL) ECE differences with a cell-bootstrap CI."""
    sigs = list(CAL.SIGNALS)
    out = {"means": {}, "paired": {}}
    cell_of = {}
    for r in rows:
        cell_of.setdefault((r["task"], r["model"]), {})[r["signal"]] = r
    keys = list(cell_of)
    for row in ROW_NAMES:
        ks = [k for k in keys if row == POOLED or ROW_OF[k[0]] == row]
        for s in sigs:
            vals = [cell_of[k][s] for k in ks if s in cell_of[k]]
            if vals:
                out["means"][(row, s)] = {f: float(PL._nanmean(np.array([v.get(f, math.nan) for v in vals], float), 0))
                                          for f in ("ece", "brier", "auroc", "acc", "auroc_fullfit", "frac_top")} | {"n": len(vals)}
        for s in sigs:
            if s == "token_logprobs":
                continue
            pairs = [(cell_of[k][s]["ece"], cell_of[k]["token_logprobs"]["ece"]) for k in ks
                     if s in cell_of[k] and "token_logprobs" in cell_of[k]]
            pairs = [p for p in pairs if not any(math.isnan(x) for x in p)]
            if len(pairs) < 2:
                continue
            d = np.array([a - c for a, c in pairs])
            rng = np.random.default_rng(seed)
            bs = [d[rng.integers(0, d.size, d.size)].mean() for _ in range(b)]
            out["paired"][(row, s)] = {"mean": float(d.mean()), "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5)),
                                       "share_better": float(np.mean(d < 0)), "n": int(d.size)}
    return out


def calibration_md(cs: dict) -> list[str]:
    L = ["\n## Calibration check (ECE, Brier): stated confidence vs token probability\n"]
    L.append("Motivation: Tian et al. (2023) found verbalized confidence better CALIBRATED than token probabilities for RLHF models. Here, per "
             "cell and signal, ECE (10 equal-width bins) and Brier score over scored units, then the mean over the row's cells. Lower = "
             "better calibrated. *Stated category* is read as 0.9 / 0.6 / 0.3; *re-mapped* replaces that table by each level's empirical "
             f"accuracy fitted on held-out data (2-fold cross-fitting by item inside the cell, {CAL.REPEATS} random splits, shrunk toward "
             "the original value, made monotone), so the ORDER of the levels is kept and AUROC is unchanged up to ties. "
             "Per-cell values: `calibration.csv`.\n")
    for f, nm in (("ece", "ECE"), ("brier", "Brier")):
        L.append(f"\n**{nm}** (mean over cells):\n")
        L.append("| Task type | Cells | " + " | ".join(CAL.SIGNALS[s] for s in CAL.SIGNALS) + " |")
        L.append("|---|---|" + "---|" * len(CAL.SIGNALS))
        for row in ROW_NAMES:
            cx = []
            for s in CAL.SIGNALS:
                v = cs["means"].get((row, s))
                cx.append("-" if v is None else f"{v[f]:.3f}")
            n = max((cs["means"][(row, s)]["n"] for s in CAL.SIGNALS if (row, s) in cs["means"]), default=0)
            L.append(f"| {row} | {n} | " + " | ".join(cx) + " |")
    L.append("\n**Paired ECE difference (signal minus Token probability), mean over cells [95% CI over cells]; share of cells where the "
             "signal has the lower ECE:**\n")
    sg = [s for s in CAL.SIGNALS if s != "token_logprobs"]
    L.append("| Task type | " + " | ".join(CAL.SIGNALS[s] for s in sg) + " |")
    L.append("|---|" + "---|" * len(sg))
    for row in ROW_NAMES:
        cx = []
        for s in sg:
            p = cs["paired"].get((row, s))
            cx.append("-" if p is None else f"{p['mean']:+.3f} [{p['lo']:+.3f}, {p['hi']:+.3f}] ({p['share_better']:.0%})")
        L.append(f"| {row} | " + " | ".join(cx) + " |")
    L.append("\n**AUROC of Stated category: original / re-mapped with one map fitted on all units (ties only) / re-mapped cross-fitted** "
             "(mean over cells): " + "; ".join(
        f"{row} {cs['means'][(row, 'verbalized_categorical')]['auroc']:.3f} / {cs['means'][(row, 'vc_remap')]['auroc_fullfit']:.3f} / "
        f"{cs['means'][(row, 'vc_remap')]['auroc']:.3f}" for row in ROW_NAMES if (row, "vc_remap") in cs["means"]) + ".\n")
    L.append("The cross-fitted AUROC is lower because the two folds use different maps and merged levels create ties; it is a by-product of "
             "the evaluation, not what a deployed single map does (middle value).\n")
    ft = cs["means"].get((POOLED, "verbalized_categorical"), {}).get("frac_top")
    L.append(f"**How to read this.** Stated category says 'High' (0.9) for {ft:.0%} of units on average (mean over cells), so it is nearly "
             "constant: the re-mapped ECE is low because the map moves almost every unit to the cell's base accuracy, not because the signal "
             "discriminates (its AUROC is close to 0.5). ECE alone rewards that; use Brier / AUROC alongside. Re-mapping fixes the "
             "level of a verbalized signal but cannot add ranking information.\n")
    return L


def write_calibration_csv(path: Path, rows: list[dict], cs: dict) -> None:
    out = [{"level": "cell", "row": r["row"], "task": r["task"], "model": r["model"], "signal": r["signal"],
            "signal_label": CAL.SIGNALS[r["signal"]], "n_units": r["n"], "ece": _f(r["ece"], 4), "brier": _f(r["brier"], 4),
            "auroc": _f(r["auroc"], 4), "auroc_vc_fullfit_map": _f(r.get("auroc_fullfit"), 4), "accuracy": _f(r["acc"], 4),
            "mean_confidence": _f(r.get("mean_conf"), 4), "share_top_level": _f(r.get("frac_top"), 4)} for r in rows]
    for (row, s), v in cs["means"].items():
        out.append({"level": "pooled" if row == POOLED else "row", "row": row, "task": "", "model": "", "signal": s,
                    "signal_label": CAL.SIGNALS[s], "n_units": v["n"], "ece": _f(v["ece"], 4), "brier": _f(v["brier"], 4),
                    "auroc": _f(v["auroc"], 4), "auroc_vc_fullfit_map": _f(v["auroc_fullfit"], 4), "accuracy": _f(v["acc"], 4),
                    "mean_confidence": "", "share_top_level": _f(v["frac_top"], 4)})
    write_csv(path, out)


def power_section(cells: list[dict], pagg: Mapping) -> tuple[str, str]:
    """-> (power.md text, short note for map.md)."""
    L = ["# Power by sample size (paired AUROC differences between confidence methods)\n"]
    L.append("Generated by `python -m analysis.map` (module `analysis.power`) from the per-item data of the stored runs. No API calls.\n")
    L.append("## Method\n")
    L.append("- Per cell and method, SE = SD of the paired AUROC difference *(method - reference)* over item-bootstrap draws (same resampled "
             "items for both methods) at the cell's own n (<= 200 items). Reference = the row's reference for AUROC, all methods "
             "(`map.md`). Typical = median over cells and non-reference methods.")
    L.append(f"- **Empirical check:** the same SE on random subsamples of {PW.N_SUB} items ({PW.S_SUB} subsamples per cell, "
             f"{PW.B_SUB} draws each), compared with the 1/sqrt(n) prediction (below).")
    L.append("- **Projection** to larger n: SE(n) = SE(n0) * sqrt(n0 / n). At a constant error rate the number of errors grows in proportion to n, so "
             "errors-based scaling is the same 1/sqrt(n) law. This assumes the same accuracy, error structure and method gap as in our cells.")
    L.append("- **Pooled (row level)** with n items in each of C cells: SE_pool^2 = (tau^2 + mean_c(se_c^2 * n0_c / n)) / C, where tau^2 = "
             "max(0, var_c(observed cell differences) - mean_c(se_c^2)) is the between-cell variance of the true differences "
             "(method of moments). tau^2 does not shrink with n: it is a floor.")
    L.append(f"- **Detectable gap at 80% power** (two-sided alpha 0.05): {PW.MDE_FACTOR:.2f} x SE (CI half-width = 1.96 x SE). For a one-sided "
             "non-inferiority test at 95% the factor is 2.49 x SE (a bit smaller).")
    L.append("- AUROC only (coverage@95 behaves similarly but is noisier).\n")
    rps, refs = {}, {}
    for row in ROW_NAMES:
        res = pagg.get((row, "auroc", "all", "all", False))
        cs = [c for c in cells if row == POOLED or c["row"] == row]
        if res is None:
            continue
        ms = [m for m in res["stats"] if m != res["ref"]]
        rp = PW.row_power(cs, res["ref"], ms)
        if rp:
            rps[row], refs[row] = rp, res["ref"]
    ns = (100, 200) + PW.N_PROJ
    hw = lambda se: 1.96 * se   # noqa: E731
    L.append("## CI half-width of a paired AUROC difference (95%), by n items per cell\n")
    L.append("| Task type | Reference | Cells | Median n per cell | per-cell, n=100 (measured) | per-cell n=100 (projected) | n=200 | n=400 | n=1000 | n=2000 | "
             "pooled n=200 | n=400 | n=1000 | n=2000 | pooled floor (tau only) | between-cell tau |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for row, rp in rps.items():
        n0 = np.median(np.concatenate([v["n0"] for v in rp["per_m"].values()]))
        meas = [a for v in rp["per_m"].values() for a, _, _ in v["se100"]]
        proj = [se_ * math.sqrt(n_ / 100) for v in rp["per_m"].values() for _, se_, n_ in v["se100"]]
        sc = {n: PW.summarize(rp, n) for n in ns}
        tau = PW.pooled_tau(rp)
        L.append(f"| {row} | {FULL[refs[row]]} | {rp['n_cells']} | {n0:.0f} | {('%.3f' % hw(np.median(meas))) if meas else '-'} | "
                 f"{('%.3f' % hw(np.median(proj))) if proj else '-'} | " + " | ".join(f"{hw(sc[n]['cell_se']):.3f}" for n in (200, 400, 1000, 2000)) +
                 " | " + " | ".join(f"{hw(sc[n]['pool_se']):.3f}" for n in (200, 400, 1000, 2000)) +
                 f" | {1.96 * tau / math.sqrt(rp['n_cells']):.3f} | {tau:.3f} |")
    L.append("\nCheck of the 1/sqrt(n) law: median over (cell, method) of measured SE(100) / SE(n0) vs the predicted sqrt(n0/100): " + "; ".join(
        f"{row} {np.median(rp['ratios']):.2f} vs {math.sqrt(np.median(np.concatenate([v['n0'] for v in rp['per_m'].values()])) / 100):.2f}"
        for row, rp in rps.items() if rp["ratios"]) + ".")
    pool_check = []
    for row, rp in rps.items():
        res = pagg.get((row, "auroc", "all", "all", False))
        boot = np.median([(s["hi"] - s["lo"]) / 2 for m, s in res["stats"].items() if m != res["ref"] and m in rp["per_m"]])
        form = 1.96 * PW.summarize(rp, None)["pool_se"]
        pool_check.append(f"{row} {form:.3f} vs {boot:.3f}")
    L.append("\nCheck of the pooled formula at the actual n: half-width from the formula vs from the two-stage bootstrap (median over methods): "
             + "; ".join(pool_check) + ".\n")
    L.append("## Detectable AUROC gap at 80% power\n")
    L.append("| Task type | per cell, n=200 | per cell, n=1000 | pooled, n=200 | pooled, n=1000 | pooled, n=1000 capped at the smallest benchmark in the row | Smallest benchmark in the row (items) |")
    L.append("|---|---|---|---|---|---|---|")
    mde = lambda se: PW.MDE_FACTOR * se   # noqa: E731
    for row, rp in rps.items():
        s200, s1000, scap = PW.summarize(rp, 200), PW.summarize(rp, 1000), PW.summarize(rp, 1000, capped=True)
        tasks = [t for t in TASK_ORDER if row == POOLED or ROW_OF[t] == row]
        small = min(tasks, key=lambda t: PW.BENCH_CAP[t])
        L.append(f"| {row} | {mde(s200['cell_se']):.3f} | {mde(s1000['cell_se']):.3f} | {mde(s200['pool_se']):.3f} | {mde(s1000['pool_se']):.3f} | "
                 f"{mde(scap['pool_se']):.3f} | {small} ({PW.BENCH_CAP[small]:,}) |")
    L.append("\n## Which benchmarks can reach 1000 items?\n")
    L.append("| Benchmark | Items available | Reaches 1000? |\n|---|---|---|")
    for t in TASK_ORDER:
        L.append(f"| {t} | {PW.BENCH_CAP[t]:,} | {'yes' if PW.BENCH_CAP[t] >= 1000 else 'NO'} |")
    L.append("\nItems = benchmark items after the task's own filters (HumanEval+ 164, MBPP+ 378, BFCL multi-turn base 200 tasks, BC5CDR test 500 "
             "abstracts, SROIE 626 receipts, MT-Bench human 705 pairs after ties/long items are dropped). Flipped variants reuse the same items "
             "in swapped order, so they add no new items. Extraction cells have many scored units per item (fields / entities) but the "
             "bootstrap cluster is the item, so more fields do not buy more independent evidence. Rows containing a benchmark below 1000 "
             "cannot reach n=1000 in every cell; the 'capped' column uses min(1000, items available) per cell.\n")
    L.append("## Reading\n")
    s2 = {r: (PW.summarize(rp, 200), PW.summarize(rp, 1000)) for r, rp in rps.items()}
    pr = POOLED
    if pr in s2:
        L.append(f"- Across all cells, a typical per-cell AUROC gap must be about {mde(s2[pr][0]['cell_se']):.2f} to be detected at n=200 "
                 f"(80% power, two-sided 5%), and about {mde(s2[pr][1]['cell_se']):.2f} at n=1000. Pooled over the row's cells: "
                 f"{mde(s2[pr][0]['pool_se']):.2f} at n=200 and {mde(s2[pr][1]['pool_se']):.2f} at n=1000 for the all-task pool.")
    L.append("- Pooling cells helps a lot at n=200 for rows whose cells agree (Classification, Code, Judging) but not beyond: the between-cell "
             "heterogeneity (tau) is a floor that more items per cell cannot lower. Adding models or tasks to a row lowers it; adding items does not. "
             "In Extraction the cells disagree so much (tau ~0.08) that the pooled test is no more powerful than a single cell, at any n.")
    L.append("- Per-cell and pooled tests answer different questions: per cell = 'is m worse than the reference for this model on this task', "
             "pooled = 'on average over models and tasks of this type, including how much they differ'. The pooled number can exceed the per-cell "
             "typical value when the true gap varies a lot between cells.")
    L.append("- The pooled formula is a few tens of percent more optimistic than the two-stage bootstrap used by the map (check line above); use the "
             "formula for orders of magnitude, not decimals.")
    text = "\n".join(L) + "\n"
    note = ("Detectable AUROC gap at 80% power (two-sided 5%), typical method pair, from our own item-level data; see `power.md` for the "
            "method, projections and the benchmark sizes.\n\n| Task type | per cell n=200 | per cell n=1000 | pooled n=200 | pooled n=1000 |\n|---|---|---|---|---|\n" +
            "\n".join(f"| {r} | {mde(a['cell_se']):.3f} | {mde(b['cell_se']):.3f} | {mde(a['pool_se']):.3f} | {mde(b['pool_se']):.3f} |"
                      for r, (a, b) in s2.items()) +
            "\n\nBenchmarks that cannot reach 1000 items: HumanEval+ (164), MBPP+ (378), BFCL multi-turn (200), BC5CDR (500), SROIE (626), "
            "MT-Bench human (705).")
    return text, note


def make_figure(agg, lp, order, med, k, stem, gate) -> None:
    """Two panels: (a) all methods, (b) no-logprobs methods gated among themselves. k = metric."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, Rectangle
    rows = list(ROWS) + [POOLED]
    cmap = LinearSegmentedColormap.from_list("share", ["#e8f0fb", "#9ec1ee", "#3a7bd5", "#12407f"])
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "pdf.fonttype": 42, "ps.fonttype": 42,
                         "hatch.linewidth": 0.35})
    nlp = [m for m in order if not lp[m]]
    marg = MARGINS[k][DEFAULT_LEVEL]
    gtxt = f"non-inferior to the best within {marg:g}" if gate == "ni" else "not significantly worse than the best"
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 8.2))
    for ax, br, cols, title in ((axes[0], "all", order, "(a) All methods (token logprobs available)"),
                                (axes[1], "nolp", nlp, "(b) No-logprobs methods only, gated among themselves")):
        for i, row in enumerate(rows):
            a = agg[(row, k, br, "all")]
            for j, m in enumerate(cols):
                s = a["summary"].get(m)
                x, y = j, i
                if s is None or s["n_run"] < RUN_MIN * a["n_cells"] - 1e-9:
                    ax.add_patch(Rectangle((x, y), 1, 1, facecolor="#d9d9d9", edgecolor="white", lw=1.5))
                    ax.text(x + .5, y + .5, "not run" if s is None else f"{s['n_run']}/{a['n_cells']}\nrun", ha="center",
                            va="center", fontsize=6, color="#555")
                    continue
                share = s["share"]
                ok = share >= SHARE_MIN - 1e-12
                ax.add_patch(Rectangle((x, y), 1, 1, facecolor=cmap(share), edgecolor="white", lw=1.5))
                if not ok:      # light hatching overlay: prints well
                    ax.add_patch(Rectangle((x, y), 1, 1, facecolor="none", edgecolor=(1, 1, 1, 0.55), lw=0, hatch="//"))
                col = "white" if (share > 0.55 and ok) else "#10233f"
                box = None if ok else dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.85)
                ax.text(x + .5, y + .40, f"{share:.0%}", ha="center", va="center", fontsize=8, fontweight="bold", color=col, bbox=box)
                ax.text(x + .5, y + .80, f"{s['mean_value']:.2f}", ha="center", va="center", fontsize=6, color=col, bbox=box)
            r = a["rec"]
            outl = []
            if r["recommended"]:
                outl.append((r["recommended"], "-", 2.4))
            if r["budget"] and r["budget"] != r["recommended"]:
                outl.append((r["budget"], (0, (2, 1.5)), 1.4))
            for m, ls, lw in outl:
                ax.add_patch(Rectangle((cols.index(m) + .04, i + .04), .92, .92, facecolor="none", edgecolor="#111", lw=lw, linestyle=ls))
        ax.set_xlim(0, len(order))
        ax.set_ylim(len(rows), 0)
        ax.set_yticks([i + .5 for i in range(len(rows))])
        ax.set_yticklabels([r.replace(": ", ":\n") if r.startswith("Tool") else r for r in rows])
        ax.set_xticks([j + .5 for j in range(len(cols))])
        ax.set_xticklabels([f"{FULL[m]}{chr(0x2020) if lp[m] else ''}\n${med[m]:.2f}/1k" for m in cols], rotation=35, ha="right",
                           rotation_mode="anchor", fontsize=7)
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(title + f": {METRIC_NAME[k]}", loc="left", fontsize=8.5, fontweight="bold")
        ax.axhline(len(rows) - 1, color="#888", lw=0.6)
    h = [Line2D([0], [0], color="#111", lw=2.4, label="Use (cheapest with share >= 75%)"),
         Line2D([0], [0], color="#111", lw=1.4, ls=(0, (2, 1.5)), label="If budget allows\n(highest share)"),
         Patch(facecolor="#9ec1ee", edgecolor="white", hatch="//", label="share < 75%"),
         Patch(facecolor="#d9d9d9", label="run in < half of cells")]
    axes[1].legend(handles=h, loc="center left", bbox_to_anchor=(len(nlp) / len(order) + 0.02, 0.45), frameon=False, fontsize=6.8)
    fig.text(0.01, 0.005, f"Cell: share of model x task cells where the method is {gtxt} (bold), mean {METRIC_NAME[k]} below.\n"
             f"{chr(0x2020)} = needs token logprobs. Methods ordered by median $ per 1k items.", fontsize=6.3, color="#444", va="bottom")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    FIG_DIR.mkdir(exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300)
    fig.savefig(FIG_DIR / f"{stem}.pdf")
    plt.close(fig)


def make_gap_figure(cells, gaps) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = list(ROWS)
    colors = dict(zip(rows, ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#8c564b", "#d62728"]))
    fig, axes = plt.subplots(1, len(GAP_METHODS), figsize=(11, 2.8), sharey=True)
    for ax, m in zip(axes, GAP_METHODS):
        pts = gap_points(cells, m)
        for r in rows:
            xs = [p[0] for p in pts if p[2] == r]
            ys = [p[1] for p in pts if p[2] == r]
            ax.scatter(xs, ys, s=14, color=colors[r], label=r if m == GAP_METHODS[0] else None, alpha=0.85, linewidths=0)
        ax.axhline(0, color="#888", lw=0.6)
        g = next((g for g in gaps if g["method"] == m and g["group"] == "All cells"), None)
        ttl = FULL[m] + (f"\nrho = {g['rho']:.2f} [{g['lo']:.2f}, {g['hi']:.2f}]" if g else "")
        ax.set_title(ttl, fontsize=8)
        ax.set_xlabel("cell error rate", fontsize=7.5)
        ax.tick_params(labelsize=7)
    axes[0].set_ylabel("AUROC gap vs Stated number", fontsize=7.5)
    fig.legend(loc="lower center", ncol=6, frameon=False, fontsize=6.8, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(FIG_DIR / "map_gap_vs_difficulty.png", dpi=200)
    plt.close(fig)


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", choices=GATES, default="pool",
                    help="gate behind the un-suffixed outputs (default: row-level pooled); the other gates' outputs get a "
                         "suffix (_pool / _cellni / _sig)")
    args = ap.parse_args(argv)
    t0 = time.time()
    data = build()
    cells, lp = data["cells"], data["lp"]
    aggs = all_aggs(cells, lp)
    order, med = method_order(cells)
    gaps = gap_table(cells)
    ni = aggs[("ni", DEFAULT_LEVEL, 0)]
    extras = {"gap": gaps, "vn": {k: vn_vs_best(ni, k) for k in METRICS}, "parse": parse_table(cells)}
    PAPER_DIR.mkdir(exist_ok=True)
    pagg = pool_aggs(cells, lp)
    t1 = time.time()
    cal_rows = calibration_rows(cells)
    cal_sum = calibration_summary(cal_rows)
    write_calibration_csv(PAPER_DIR / "calibration.csv", cal_rows, cal_sum)
    t2 = time.time()
    power_text, power_note = power_section(cells, pagg)
    (PAPER_DIR / "power.md").write_text(power_text, encoding="utf-8")
    t3 = time.time()
    for gate in GATES:
        suffix = "" if gate == args.gate else f"_{gate}"
        if gate == "pool":
            write_csv(PAPER_DIR / f"map{suffix}.csv", pool_long_rows(pagg, lp))
            write_csv(PAPER_DIR / f"map{suffix}_summary.csv", pool_summary_rows(pagg))
            (PAPER_DIR / f"map{suffix}.md").write_text(write_md_pool(cells, aggs, pagg, lp, order, med, data["problems"], extras,
                                                                     calibration_md(cal_sum), power_note), encoding="utf-8")
            make_pool_figure(pagg, lp, order, med, "cov95", f"map_heatmap{suffix}")
            make_pool_figure(pagg, lp, order, med, "auroc", f"map_heatmap_auroc{suffix}")
            continue
        gk = GATE_KEY[gate]
        agg = aggs[(gk, DEFAULT_LEVEL, 0)]
        write_csv(PAPER_DIR / f"map{suffix}.csv", long_rows(cells, lp, gk))
        write_csv(PAPER_DIR / f"map{suffix}_summary.csv", summary_rows(agg, lp))
        (PAPER_DIR / f"map{suffix}.md").write_text(write_md(cells, aggs, lp, order, med, data["problems"], gk,
                                                            extras if gk == "ni" else None), encoding="utf-8")
        make_figure(agg, lp, order, med, "cov95", f"map_heatmap{suffix}", gk)
        make_figure(agg, lp, order, med, "auroc", f"map_heatmap_auroc{suffix}", gk)
    write_csv(PAPER_DIR / "map_cells.csv", cell_rows(cells))
    write_csv(PAPER_DIR / "map_parse.csv", [{**r, "parse_fail_rate": _f(r["parse_fail_rate"], 4),
                                             "no_confidence_rate": _f(r["no_confidence_rate"], 4)} for r in extras["parse"]])
    write_csv(PAPER_DIR / "map_gap_difficulty.csv", [{k: (_f(v, 4) if isinstance(v, float) else v) for k, v in g.items()} for g in gaps])
    make_gap_figure(cells, gaps)
    from analysis.map_html import write_html
    write_html(PAPER_DIR / "map.html", cells, aggs, lp, order, med, default_gate=GATE_KEY[args.gate], pagg=pagg)
    print(f"{len(cells)} cells; build {data['seconds']:.0f}s, pooled gate {t1 - t0 - data['seconds']:.0f}s (incl. gates), "
          f"calibration {t2 - t1:.0f}s, power {t3 - t2:.0f}s, total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
