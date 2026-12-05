"""Row-level (pooled) gate of the practitioner map. Pure numpy; analysis.map feeds it the per-cell bootstrap draws.

For one task-type row (a set of model x task cells) and one metric:
- P (C, M): point metric of method m in cell c (NaN = not run / undefined);
- D (C, M, B): the cell's own item-bootstrap draws (paired across methods: the SAME resampled items
  for all methods of a cell; independent between cells);
- the pooled quantity is the mean over the row's cells of (metric_m - metric_ref).

Two-stage cluster bootstrap (b resamples): (1) resample the C cells with replacement (between-cell
heterogeneity), (2) for every selected cell take an independently drawn item-bootstrap draw of that
cell (within-cell sampling noise), then average the paired differences over the selected cells (NaN
cells ignored). 95% CI = 2.5 / 97.5 percentiles. Cells where the method or the reference is not run /
undefined drop out of that method's mean.

Reference (fixed once, from the point estimates, never re-selected per resample): the method with the
highest pooled mean among those eligible (run in >= half of the row's cells) inside the branch;
ties -> cheaper, then name. Because the reference is the winner on the same data, differences against it
are biased slightly NEGATIVE for the others (winner's curse), i.e. the test is conservative.

Non-inferiority: m is non-inferior to the reference if the lower end of its 95% CI of (m - ref) exceeds
-margin (the reference itself always is). Recommendation ("Use") = the cheapest non-inferior method (mean
$ per 1k items over its cells; ties -> name); "if budget allows" = the reference.
"""

from __future__ import annotations

import math
import warnings
from typing import Any, Sequence

import numpy as np

POOL_B = 4000
POOL_SEED = 20261102


def _nanmean(a: np.ndarray, axis: int) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.nanmean(a, axis=axis)


def _pct(draws: np.ndarray, q: Sequence[float]) -> tuple[float, float]:
    d = draws[~np.isnan(draws)]
    if d.size < 20:
        return math.nan, math.nan
    lo, hi = np.percentile(d, q)
    return float(lo), float(hi)


def pooled_draws(Dd: np.ndarray, idx: np.ndarray, jj: np.ndarray) -> np.ndarray:
    """Dd (C, M, B) paired differences per cell and item-draw; idx (b, C) cell choices; jj (b, C) item-draw
    choices -> (b, M) pooled (cell-averaged) difference per resample."""
    return _nanmean(Dd[idx, :, jj], 1)


def pooled_vs_reference(P: np.ndarray, D: np.ndarray, cost: np.ndarray, ms: Sequence[str],
                        allowed: Sequence[bool] | None = None, seed: int = POOL_SEED, b: int = POOL_B,
                        run_min: float = 0.5, tl: str | None = "token_logprobs",
                        ref: str | None = None) -> dict[str, Any] | None:
    """Pooled paired difference of every eligible method vs the fixed reference (and vs `tl`).

    Returns {"ref", "n_cells", "stats": {m: {...}}} or None when nothing is eligible. Per method:
    n_run, mean (pooled mean metric over its cells), cost, d / lo / hi (m - ref), n_both (cells with both),
    and, if `tl` is eligible, dtl / tlo / thi (m - tl)."""
    P = np.asarray(P, float)
    C, M = P.shape
    allowed = [True] * M if allowed is None else list(allowed)
    n_run = np.isfinite(P).sum(0)
    elig = [j for j in range(M) if allowed[j] and n_run[j] > 0 and n_run[j] >= run_min * C - 1e-9]
    if not elig:
        return None
    mean = _nanmean(P, 0)
    cmean = _nanmean(np.asarray(cost, float), 0)
    c_of = lambda j: cmean[j] if not math.isnan(cmean[j]) else math.inf   # noqa: E731
    if ref is None:
        r = sorted(elig, key=lambda j: (-mean[j], c_of(j), ms[j]))[0]
    else:
        r = list(ms).index(ref)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, C, size=(b, C))
    jj = rng.integers(0, D.shape[2], size=(b, C))
    comps = {"": r}
    if tl is not None and tl in ms and ms.index(tl) in elig:
        comps["tl"] = list(ms).index(tl)
    stats: dict[str, dict[str, Any]] = {}
    for j in elig:
        stats[ms[j]] = {"n_run": int(n_run[j]), "mean": float(mean[j]), "cost": float(cmean[j]) if not math.isnan(cmean[j]) else math.nan}
    for tag, rj in comps.items():
        Pd = P - P[:, [rj]]
        pt = _nanmean(Pd, 0)
        nb = np.isfinite(Pd).sum(0)
        boot = pooled_draws(D - D[:, [rj], :], idx, jj)
        for j in elig:
            s = stats[ms[j]]
            if j == rj:
                d, lo, hi = 0.0, 0.0, 0.0
            else:
                d = float(pt[j]) if nb[j] else math.nan
                lo, hi = _pct(boot[:, j], (2.5, 97.5)) if nb[j] else (math.nan, math.nan)
            if tag == "":
                s.update({"d": d, "lo": lo, "hi": hi, "n_both": int(nb[j])})
            else:
                s.update({"dtl": d, "tlo": lo, "thi": hi})
    return {"ref": ms[r], "tl": ms[comps["tl"]] if "tl" in comps else None, "n_cells": C, "stats": stats}


def is_ni(s: dict[str, Any], ref: str, m: str, margin: float) -> bool:
    return m == ref or (not math.isnan(s.get("lo", math.nan)) and s["lo"] > -margin)


def recommend_pooled(res: dict[str, Any] | None, margin: float) -> dict[str, Any]:
    """Use = cheapest non-inferior method (incl. the reference); budget = the reference."""
    if res is None:
        return {"recommended": None, "budget": None, "ni": [], "ref": None}
    st, ref = res["stats"], res["ref"]
    ni = [m for m, s in st.items() if is_ni(s, ref, m, margin)]
    cost = lambda m: st[m]["cost"] if not math.isnan(st[m]["cost"]) else math.inf   # noqa: E731
    use = min(ni, key=lambda m: (cost(m), m))
    return {"recommended": use, "budget": ref, "ni": sorted(ni), "ref": ref}


def cell_arrays(cells: Sequence[dict], k: str, ms: Sequence[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stack the per-cell points / draws / costs of metric k for the methods ms (NaN where absent)."""
    C, M = len(cells), len(ms)
    nb = len(next(iter(cells[0]["draws"][k].values()))) if cells else 0
    P = np.full((C, M), np.nan)
    D = np.full((C, M, nb), np.nan)
    Cost = np.full((C, M), np.nan)
    for i, c in enumerate(cells):
        for j, m in enumerate(ms):
            if m in c["draws"][k]:
                v = c["points"][k].get(m)
                if v is not None:
                    P[i, j] = v
                    D[i, j] = c["draws"][k][m]
                if m in c["cost"]:
                    Cost[i, j] = c["cost"][m]
    return P, D, Cost
