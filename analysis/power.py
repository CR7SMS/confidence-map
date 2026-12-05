"""Power by sample size from our own per-item data (no API calls); used by analysis.map -> reports/power.md.

Question: how large a paired AUROC gap between two methods can the map detect, per cell and pooled over a
row's cells, at n items per cell?

Method
1. Per cell and non-reference method m: the SD (SE) of the paired AUROC difference (m - ref) over the
   cell's item-bootstrap draws (the same resampled items for both methods), at the cell's actual n0.
2. Empirical shrinkage check: the same SE on random SUBSAMPLES of 100 items (S subsamples, without
   replacement; B_SUB draws each); the ratio SE(100) / SE(n0) is compared with the 1/sqrt(n) prediction.
3. Projection to other n: SE(n) = SE(n0) * sqrt(n0 / n). At a fixed error rate the number of errors (the
   minority class that AUROC rests on) grows proportionally to n, so errors-based scaling is the same
   1/sqrt(n) law; it assumes the same accuracy and the same method gap/variance as in our cells.
4. Pooled (row-level) SE at n per cell: with d_c the observed cell differences, se_c the within-cell SEs and
   tau^2 = max(0, var_c(d_c) - mean_c(se_c^2)) the between-cell variance of the true differences
   (method-of-moments),  SE_pool(n)^2 = (tau^2 + mean_c(se_c^2 * n0_c / n)) / C.  The tau^2 term does
   not shrink with n: pooling cells helps only until heterogeneity dominates.
5. Detectable gap at 80% power, two-sided alpha 0.05: MDE = (1.96 + 0.84) * SE = 2.80 * SE
   (95% CI half-width = 1.96 * SE). For a one-sided non-inferiority test: (1.645 + 0.84) * SE.
Typical values are medians over the row's non-reference methods (and, for per-cell numbers, over cells).
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from analysis import uncertainty as U

Z_TWO_SIDED = 1.96
Z_POWER80 = 0.8416
MDE_FACTOR = Z_TWO_SIDED + Z_POWER80
N_PROJ = (400, 1000, 2000)
N_SUB = 100
S_SUB = 3
B_SUB = 300
BENCH_CAP = {"banking77": 3080, "clinc150": 4500, "sroie": 626, "bc5cdr": 500, "humanevalplus": 164, "mbppplus": 378,
             "rewardbench": 2985, "rewardbench-flip": 2985, "mtbench_human": 705, "mtbench_human-flip": 705,
             "when2call": 3652, "bfcl_mt": 200}


def _auroc_draws(us: Sequence[tuple], universe: Sequence, counts: np.ndarray) -> np.ndarray:
    keep = set(universe)
    us = [u for u in us if u[0] in keep]
    conf = [None if math.isnan(u[2]) else u[2] for u in us]
    y = [bool(u[3]) for u in us]
    dr = U.weighted_metrics(conf, y, U.unit_weights([u[0] for u in us], universe, counts), targets=(0.95,))
    a = dr["auroc"]
    have = np.array([c for c in conf if c is not None], float)
    if have.size and np.unique(have).size == 1:
        a = np.where(dr["n_errors"] > 0, 0.5, np.nan)
    return a


def subsample_se(units: Mapping[str, Sequence[tuple]], ref: str, ms: Sequence[str], n: int = N_SUB,
                 s: int = S_SUB, b: int = B_SUB, seed: int = 0) -> dict[str, float]:
    """Mean over s random n-item subsamples of the SD of the paired AUROC difference (m - ref)."""
    items = sorted({u[0] for u in units[ref]}, key=str)
    if len(items) < 1.5 * n:
        return {}
    rng = np.random.default_rng(seed)
    out: dict[str, list[float]] = {m: [] for m in ms}
    for i in range(s):
        sub = [items[j] for j in rng.choice(len(items), n, replace=False)]
        counts = U.cluster_draws(n, b, seed + 31 * (i + 1))
        dref = _auroc_draws(units[ref], sub, counts)
        for m in ms:
            d = _auroc_draws(units[m], sub, counts) - dref
            d = d[~np.isnan(d)]
            if d.size > 20:
                out[m].append(float(d.std(ddof=1)))
    return {m: float(np.mean(v)) for m, v in out.items() if v}


def row_power(cells: Sequence[Mapping[str, Any]], ref: str, methods: Sequence[str], seed: int = 0) -> dict[str, Any] | None:
    """Power numbers of one row (cells) against the reference method `ref` (AUROC)."""
    per_m: dict[str, dict[str, Any]] = {}
    ratios = []
    s100c = {ci: subsample_se(c["units"], ref, [m for m in methods if m != ref and m in c["units"]], seed=seed + 17 * ci)
             for ci, c in enumerate(cells) if "units" in c and ref in c["units"]}
    for m in methods:
        if m == ref:
            continue
        d_c, se_c, n0_c, se100, cap_c = [], [], [], [], []
        for ci, c in enumerate(cells):
            dr = c["draws"]["auroc"]
            pt = c["points"]["auroc"]
            if m not in dr or ref not in dr or pt.get(m) is None or pt.get(ref) is None:
                continue
            diff = np.asarray(dr[m], float) - np.asarray(dr[ref], float)
            diff = diff[~np.isnan(diff)]
            if diff.size < 20:
                continue
            d_c.append(pt[m] - pt[ref])
            se_c.append(float(diff.std(ddof=1)))
            n0_c.append(c["diff"]["n_items"])
            cap_c.append(float(BENCH_CAP.get(c["task"], math.inf)))
            if m in s100c.get(ci, {}):
                se100.append((s100c[ci][m], se_c[-1], n0_c[-1]))
        if len(d_c) < 2:
            continue
        per_m[m] = {"d": np.array(d_c), "se": np.array(se_c), "n0": np.array(n0_c, float), "cap": np.array(cap_c), "se100": se100}
        ratios += [a / b_ for a, b_, _ in se100 if b_ > 0]
    if not per_m:
        return None
    return {"per_m": per_m, "ref": ref, "n_cells": len(cells), "ratios": ratios}


def se_cell(se: np.ndarray, n0: np.ndarray, n: float) -> np.ndarray:
    return se * np.sqrt(n0 / n)


def se_pooled(d: np.ndarray, se: np.ndarray, n0: np.ndarray, n: float) -> float:
    """SE of the cell-averaged difference when every cell has n items (see module docstring)."""
    c = d.size
    tau2 = max(0.0, float(np.var(d, ddof=1)) - float(np.mean(se ** 2)))
    return math.sqrt((tau2 + float(np.mean(se ** 2 * n0 / n))) / c)   # n scalar or per-cell array


def summarize(rp: Mapping[str, Any], n: float | None, capped: bool = False) -> dict[str, float]:
    """Median over methods of the per-cell SE (median over cells) and the pooled SE at n items per cell
    (n=None -> each cell's own n0). capped=True: the n of a cell is min(n, its benchmark's size)."""
    cell_se, pool_se = [], []
    for v in rp["per_m"].values():
        nn = v["n0"] if n is None else np.full_like(v["n0"], float(n))
        if capped:
            nn = np.minimum(nn, v["cap"])
        cell_se.append(float(np.median(se_cell(v["se"], v["n0"], nn))))
        pool_se.append(se_pooled(v["d"], v["se"], v["n0"], nn))
    return {"cell_se": float(np.median(cell_se)), "pool_se": float(np.median(pool_se))}


def pooled_tau(rp: Mapping[str, Any]) -> float:
    return float(np.median([math.sqrt(max(0.0, np.var(v["d"], ddof=1) - np.mean(v["se"] ** 2))) for v in rp["per_m"].values()]))
