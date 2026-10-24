"""Uncertainty for Matrix 1 and Matrix 3: paired cluster bootstrap and DeLong.
Pure functions plus the table/figure builders that analysis/compare.py calls;
everything comes from results/predictions.parquet (no API calls).

Bootstrap
- Resampling is over *clusters* (the independent units): SROIE = receipt
  (4 fields), BFCL = request (its calls), RewardBench pooled over both A/B
  orders = pair (2 judgments); everything else = item (cluster of one).
- Paired: one matrix of cluster counts per row (B x clusters, fixed seed) is
  shared by every method of that row, so method differences get proper CIs.
- A resample is applied as integer weights (a cluster drawn twice counts
  twice), and the weighted metrics below equal harness.metrics on the
  physically resampled data: AUROC (Mann-Whitney, ties 0.5; units without a
  confidence excluded), ECE (10 equal-width bins), coverage@precision
  (units without a confidence stay in the denominator, never approved).
- 95% percentile CIs. A draw where a metric is undefined (e.g. no errors
  drawn) is dropped from that metric's percentiles and counted.

DeLong
- delong_paired: the classic paired test (DeLong et al. 1988) with the fast
  midrank algorithm of Sun & Xu (2014), for two scores on the same units
  with the same labels.
- delong_clustered: the same placement values used as per-unit influence
  terms, summed per cluster, so it also works when the two methods' units or
  correctness differ (different answers, BFCL calls) and when units are
  clustered. It agrees with delong_paired when that one applies.
- delong_test picks between them; holm() adjusts p-values across rows.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

B_DEFAULT = 2000
SEED = 0
METRICS = ("auroc", "ece", "cov95", "cov90")
METRIC_LABEL = {"auroc": "AUROC", "ece": "ECE", "cov95": "cov@95", "cov90": "cov@90", "accuracy": "accuracy"}


# --------------------------------------------------------------------------- resampling

def cluster_draws(n_clusters: int, b: int = B_DEFAULT, seed: int = SEED) -> np.ndarray:
    """(b, n_clusters) counts: how often each cluster is drawn in each of b
    resamples of n_clusters clusters with replacement."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_clusters, size=(b, n_clusters))
    flat = (idx + (np.arange(b) * n_clusters)[:, None]).ravel()
    return np.bincount(flat, minlength=b * n_clusters).reshape(b, n_clusters).astype(float)


def stratified_draws(strata: Sequence, b: int = B_DEFAULT, seed: int = SEED) -> np.ndarray:
    """(b, n) counts: resample with replacement *within* each stratum (e.g.
    within each label subset), so every resample keeps the stratum sizes."""
    strata = np.asarray(strata)
    out = np.zeros((b, strata.size))
    for j, s in enumerate(sorted(set(strata.tolist()), key=str)):
        cols = np.where(strata == s)[0]
        out[:, cols] = cluster_draws(cols.size, b, seed + 7919 * (j + 1))
    return out


def unit_weights(clusters: Sequence, universe: Sequence, counts: np.ndarray) -> np.ndarray:
    """(b, n_units) weights: each unit gets its cluster's count."""
    pos = {c: i for i, c in enumerate(universe)}
    return counts[:, [pos[c] for c in clusters]]


# --------------------------------------------------------------------------- weighted metrics

def _groups(sorted_vals: np.ndarray) -> np.ndarray:
    """Start index of each run of equal values in a sorted array."""
    return np.flatnonzero(np.r_[True, sorted_vals[1:] != sorted_vals[:-1]])


def weighted_metrics(conf: Sequence[float | None], correct: Sequence, w: np.ndarray,
                     targets: Sequence[float] = (0.95, 0.90), n_bins: int = 10) -> dict[str, np.ndarray]:
    """harness.metrics' AUROC / ECE / coverage@precision / accuracy for each
    row of the weight matrix w (b, n). conf None/NaN = no confidence. Returns
    arrays of length b (NaN where undefined) plus n_errors (weighted wrong
    units that have a confidence, the count AUROC rests on)."""
    c_all = np.array([np.nan if v is None else v for v in conf], dtype=float)
    y_all = np.asarray(correct, dtype=float)
    w = np.atleast_2d(np.asarray(w, dtype=float))
    b = w.shape[0]
    total = w.sum(1)
    has = ~np.isnan(c_all)
    out: dict[str, np.ndarray] = {"accuracy": np.divide((w * y_all).sum(1), total, out=np.full(b, np.nan),
                                                        where=total > 0)}
    c, y, wh = c_all[has], y_all[has], w[:, has]
    out["n_errors"] = (wh * (1 - y)).sum(1)
    if c.size == 0:
        for k in ("auroc", "ece") + tuple(f"cov{round(t * 100)}" for t in targets):
            out[k] = np.full(b, np.nan) if k in ("auroc", "ece") else np.zeros(b)
        return out
    order = np.argsort(c, kind="mergesort")
    cs, ys, ws = c[order], y[order], wh[:, order]
    starts = _groups(cs)
    pv = np.add.reduceat(ws * ys, starts, axis=1)          # weighted correct per distinct value (ascending)
    nv = np.add.reduceat(ws * (1 - ys), starts, axis=1)    # weighted wrong per distinct value
    p_tot, n_tot = pv.sum(1), nv.sum(1)
    below = np.cumsum(nv, 1) - nv
    num = (pv * (below + 0.5 * nv)).sum(1)
    defined = (p_tot > 0) & (n_tot > 0) & (((pv + nv) > 0).sum(1) > 1)
    out["auroc"] = np.where(defined, num / np.where(defined, p_tot * n_tot, 1), np.nan)
    # ECE: sum over bins |sum w*y - sum w*c| / sum w
    bins = np.minimum((c * n_bins).astype(int), n_bins - 1)
    gap = np.zeros(b)
    for k in range(n_bins):
        m = bins == k
        if m.any():
            gap += np.abs((wh[:, m] * (y[m] - c[m])).sum(1))
    wsum = wh.sum(1)
    out["ece"] = np.divide(gap, wsum, out=np.full(b, np.nan), where=wsum > 0)
    # coverage@precision: approve conf >= t for each distinct t (descending)
    cum_n = np.cumsum((pv + nv)[:, ::-1], 1)
    cum_c = np.cumsum(pv[:, ::-1], 1)
    prec = np.divide(cum_c, cum_n, out=np.zeros_like(cum_n), where=cum_n > 0)
    cov = np.divide(cum_n, total[:, None], out=np.zeros_like(cum_n), where=total[:, None] > 0)
    for t in targets:
        ok = (cum_n > 0) & (prec >= t - 1e-12)
        out[f"cov{round(t * 100)}"] = np.where(ok, cov, 0.0).max(1)
    return out


def point_metrics(conf, correct) -> dict[str, float | None]:
    m = weighted_metrics(conf, correct, np.ones((1, len(correct))))
    return {k: (None if np.isnan(v[0]) else float(v[0])) for k, v in m.items()}


def ci(draws: np.ndarray, level: float = 0.95) -> tuple[float | None, float | None, int]:
    """Percentile CI over the defined draws; also returns the number of
    undefined (NaN) draws."""
    d = np.asarray(draws, dtype=float)
    ok = d[~np.isnan(d)]
    if ok.size < 2:
        return None, None, int(d.size - ok.size)
    a = (1 - level) / 2 * 100
    lo, hi = np.percentile(ok, [a, 100 - a])
    return float(lo), float(hi), int(d.size - ok.size)


# --------------------------------------------------------------------------- DeLong

def _midrank(x: np.ndarray) -> np.ndarray:
    """1-based ranks with ties averaged."""
    vals, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    start = np.cumsum(counts) - counts
    return (start + (counts + 1) / 2)[inv]


def _placements(conf: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """AUROC and DeLong placement values (fast midrank algorithm): V10 for each
    correct unit (share of wrong units below it, ties 0.5) and V01 for each wrong
    unit (share of correct units above it, ties 0.5)."""
    pos, neg = y == 1, y == 0
    m, n = int(pos.sum()), int(neg.sum())
    r = _midrank(conf)
    v10 = (r[pos] - _midrank(conf[pos])) / n
    v01 = 1 - (r[neg] - _midrank(conf[neg])) / m
    return float(v10.mean()), v10, v01


def _p_two_sided(z: float) -> float:
    return math.erfc(abs(z) / math.sqrt(2))


def delong_paired(conf_a: Sequence[float], conf_b: Sequence[float], correct: Sequence) -> dict[str, Any]:
    """Classic paired DeLong test for AUROC(a) - AUROC(b) on the same units and
    labels (Sun & Xu 2014 fast version). Returns auc_a, auc_b, diff, se, z, p."""
    y = np.asarray(correct, dtype=float)
    a_auc, a10, a01 = _placements(np.asarray(conf_a, dtype=float), y)
    b_auc, b10, b01 = _placements(np.asarray(conf_b, dtype=float), y)
    s10 = np.cov(np.vstack([a10, b10]))
    s01 = np.cov(np.vstack([a01, b01]))
    s = s10 / a10.size + s01 / a01.size
    var = float(s[0, 0] + s[1, 1] - 2 * s[0, 1])
    d = a_auc - b_auc
    se = math.sqrt(max(var, 0.0))
    z = d / se if se > 0 else (0.0 if d == 0 else math.copysign(math.inf, d))
    return {"auc_a": a_auc, "auc_b": b_auc, "diff": d, "se": se, "z": z, "p": _p_two_sided(z),
            "test": "DeLong (paired)"}


def _influence(clusters: np.ndarray, conf: np.ndarray, y: np.ndarray) -> tuple[float, dict]:
    """AUROC and its per-cluster influence sums (1/n_units) * sum phi_u, with
    phi = (V10 - A) / pi for correct units and (V01 - A) / (1 - pi) for wrong ones."""
    auc, v10, v01 = _placements(conf, y)
    n = y.size
    pi = (y == 1).mean()
    phi = np.empty(n)
    phi[y == 1] = (v10 - auc) / pi
    phi[y == 0] = (v01 - auc) / (1 - pi)
    g: dict = {}
    for c, p in zip(clusters.tolist(), phi.tolist()):
        g[c] = g.get(c, 0.0) + p / n
    return auc, g


def delong_clustered(a: tuple, b: tuple) -> dict[str, Any]:
    """DeLong-type test for AUROC(a) - AUROC(b) where a, b = (clusters, conf,
    correct) may have different units / labels per method and clustered units.
    Uses the clusters both have; var = C/(C-1) * sum_c (g_a(c) - g_b(c))^2."""
    common = set(np.asarray(a[0]).tolist()) & set(np.asarray(b[0]).tolist())
    res = []
    for cl, cf, yy in (a, b):
        cl, cf, yy = np.asarray(cl), np.array([np.nan if v is None else v for v in cf], dtype=float), \
            np.asarray(yy, dtype=float)
        keep = np.isin(cl, list(common)) & ~np.isnan(cf)
        res.append(_influence(cl[keep], cf[keep], yy[keep]))
    (a_auc, ga), (b_auc, gb) = res
    cs = sorted(common, key=str)
    diff_g = np.array([ga.get(c, 0.0) - gb.get(c, 0.0) for c in cs])
    k = diff_g.size
    var = float(k / (k - 1) * (diff_g ** 2).sum()) if k > 1 else 0.0
    d = a_auc - b_auc
    se = math.sqrt(max(var, 0.0))
    z = d / se if se > 0 else (0.0 if d == 0 else math.copysign(math.inf, d))
    return {"auc_a": a_auc, "auc_b": b_auc, "diff": d, "se": se, "z": z, "p": _p_two_sided(z),
            "test": "DeLong (clustered, influence)", "n_clusters": k}


def delong_test(a: tuple, b: tuple) -> dict[str, Any]:
    """Classic paired DeLong when both methods score the same singleton units
    with the same labels; otherwise the clustered generalization."""
    ca, cb = list(a[0]), list(b[0])
    if ca == cb and len(set(ca)) == len(ca) and None not in a[1] and None not in b[1] \
            and list(map(bool, a[2])) == list(map(bool, b[2])):
        return delong_paired(a[1], b[1], a[2])
    return delong_clustered(a, b)


def holm(pvals: Sequence[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (same order as the input)."""
    p = np.asarray(pvals, dtype=float)
    m = p.size
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj.tolist()


# --------------------------------------------------------------------------- one Matrix 1 row

def bootstrap_row(methods: dict[str, tuple], b: int = B_DEFAULT, seed: int = SEED) -> dict[str, Any]:
    """Paired cluster bootstrap for one row. methods: name -> (clusters, conf,
    correct), one entry per unit. Returns per-method cells (point, CI, errors),
    the AUROC-best method, best - method difference CIs ('tied' if the CI
    includes 0), P(best) and the DeLong test of the top two."""
    universe = sorted(set().union(*[set(v[0]) for v in methods.values()]), key=str)
    counts = cluster_draws(len(universe), b, seed)
    cells, draws = {}, {}
    for name, (cl, cf, yy) in methods.items():
        dr = weighted_metrics(cf, yy, unit_weights(cl, universe, counts))
        pt = point_metrics(cf, yy)
        draws[name] = dr
        cells[name] = {"n_units": len(yy), "n_clusters": len(set(cl)),
                       "n_errors": int(round(pt["n_errors"])),
                       "n_errors_total": int(sum(1 for v in yy if not v)),
                       "accuracy": pt["accuracy"]}
        for k in METRICS:
            lo, hi, und = ci(dr[k])
            cells[name][k] = {"point": pt[k], "lo": lo, "hi": hi, "undefined_draws": und}
    scored = {m: c["auroc"]["point"] for m, c in cells.items() if c["auroc"]["point"] is not None}
    out: dict[str, Any] = {"cells": cells, "n_clusters": len(universe), "best": None, "diffs": {},
                           "p_best": {}, "delong": None}
    if not scored:
        return out
    ranked = sorted(scored, key=lambda m: -scored[m])
    best = ranked[0]
    out["best"] = best
    for m in ranked[1:]:
        common = set(methods[best][0]) & set(methods[m][0])
        restrict = lambda v: tuple(np.asarray(x, dtype=object)[np.isin(np.asarray(v[0]), list(common))]  # noqa: E731
                                   for x in v)
        bb, mm = (methods[best], methods[m]) if len(common) == len(universe) else (restrict(methods[best]),
                                                                                     restrict(methods[m]))
        db = weighted_metrics(list(bb[1]), list(bb[2]), unit_weights(list(bb[0]), universe, counts))["auroc"]
        dm = weighted_metrics(list(mm[1]), list(mm[2]), unit_weights(list(mm[0]), universe, counts))["auroc"]
        d = db - dm
        pb, pm = point_metrics(list(bb[1]), list(bb[2]))["auroc"], point_metrics(list(mm[1]), list(mm[2]))["auroc"]
        lo, hi, und = ci(d)
        out["diffs"][m] = {"point": None if pb is None or pm is None else pb - pm, "lo": lo, "hi": hi,
                           "undefined_draws": und, "tied": lo is not None and lo <= 0 <= hi,
                           "n_common_clusters": len(common), "on_common_subset": len(common) != len(universe)}
    au = np.vstack([draws[m]["auroc"] for m in ranked])
    au = np.where(np.isnan(au), -np.inf, au)
    valid = np.isfinite(au).any(0)
    win = au[:, valid].argmax(0)
    out["p_best"] = {m: float((win == i).mean()) if valid.any() else None for i, m in enumerate(ranked)}
    if len(ranked) > 1:
        out["delong"] = {"a": best, "b": ranked[1], **delong_test(methods[best], methods[ranked[1]])}
    return out


def order_effect(seeded: tuple, flipped: tuple, b: int = B_DEFAULT, seed: int = SEED) -> dict[str, Any]:
    """AUROC(flipped) - AUROC(seeded) for one method on the same pairs, with a
    pair-level paired bootstrap (the same resampled pairs in both orders)."""
    universe = sorted(set(seeded[0]) | set(flipped[0]), key=str)
    counts = cluster_draws(len(universe), b, seed)
    ds = weighted_metrics(seeded[1], seeded[2], unit_weights(seeded[0], universe, counts))["auroc"]
    df = weighted_metrics(flipped[1], flipped[2], unit_weights(flipped[0], universe, counts))["auroc"]
    ps, pf = point_metrics(seeded[1], seeded[2])["auroc"], point_metrics(flipped[1], flipped[2])["auroc"]
    lo, hi, und = ci(df - ds)
    return {"seeded": ps, "flipped": pf, "point": None if ps is None or pf is None else pf - ps,
            "lo": lo, "hi": hi, "undefined_draws": und}


# --------------------------------------------------------------------------- Matrix 3: easy vs hard

def arm_draws(recs_by_subset: dict, b: int, seed: int, cluster_by_subset: bool) -> dict[str, np.ndarray]:
    """Bootstrap draws of the pooled metrics of one arm (e.g. 3 easy subsets).
    Item level: resample items within each subset (stratified). Subset level:
    resample whole subsets."""
    conf, y, strata = [], [], []
    for s, rs in sorted(recs_by_subset.items(), key=lambda kv: str(kv[0])):
        conf += [r["confidence"] for r in rs]
        y += [bool(r["correct"]) for r in rs]
        strata += [s] * len(rs)
    if cluster_by_subset:
        universe = sorted(set(strata), key=str)
        w = unit_weights(strata, universe, cluster_draws(len(universe), b, seed))
    else:
        w = stratified_draws(strata, b, seed)
    return {"point": point_metrics(conf, y), **weighted_metrics(conf, y, w)}


def diff_summary(a: dict, b: dict, key: str) -> dict[str, Any]:
    """b - a for independent arms (separately resampled)."""
    pa, pb = a["point"][key], b["point"][key]
    lo, hi, und = ci(b[key] - a[key])
    return {"point": None if pa is None or pb is None else pb - pa, "lo": lo, "hi": hi,
            "excludes_0": lo is not None and not (lo <= 0 <= hi), "undefined_draws": und}
