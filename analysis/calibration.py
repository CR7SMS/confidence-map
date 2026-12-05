"""Calibration check for the practitioner map (reconciling with Tian et al. 2023, who found verbalized
confidence better CALIBRATED than token probabilities for RLHF models).

Per cell (model x task) and signal: ECE (10 equal-width bins, harness/analysis.uncertainty's definition),
Brier, AUROC. Signals: VN (stated number), VC (stated category: High/Medium/Low -> 0.9/0.6/0.3), the
single_call run's verbalized number (conf_vn) and its token probability (the Matrix-1 record confidence),
TL (token probability). Units without a confidence are skipped (as everywhere in the map).

VC re-mapping: the fixed level -> probability table is replaced by the empirical accuracy of each level,
fitted on held-out data (2-fold cross-fitting by item within the cell, repeated R times), shrunk toward the
original value (k pseudo-observations) and made monotone (pool-adjacent-violators), so the ORDER of the
levels cannot flip; AUROC can only change through newly created ties (a single map fitted on all units,
"auroc_fullfit") and, in the cross-fitted version, through the two folds using different maps. No API calls.
"""

from __future__ import annotations

import json
import math
from typing import Any, Mapping, Sequence

import numpy as np

N_BINS = 10
REPEATS = 20
SHRINK = 2.0


def ece(conf: Sequence[float], y: Sequence[float], n_bins: int = N_BINS) -> float:
    """sum_bins |sum(y - c)| / N over equal-width bins (same as analysis.uncertainty.weighted_metrics)."""
    c, y = np.asarray(conf, float), np.asarray(y, float)
    if c.size == 0:
        return math.nan
    bins = np.minimum((c * n_bins).astype(int), n_bins - 1)
    gap = sum(abs((y[bins == k] - c[bins == k]).sum()) for k in range(n_bins) if (bins == k).any())
    return float(gap / c.size)


def brier(conf: Sequence[float], y: Sequence[float]) -> float:
    c, y = np.asarray(conf, float), np.asarray(y, float)
    return float(np.mean((c - y) ** 2)) if c.size else math.nan


def auroc(conf: Sequence[float], y: Sequence[float]) -> float:
    c, y = np.asarray(conf, float), np.asarray(y, bool)
    pos, neg = c[y], c[~y]
    if pos.size == 0 or neg.size == 0:
        return math.nan
    gt = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(gt / (pos.size * neg.size))


def _pav(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Non-decreasing least-squares fit (pool adjacent violators) of `values` (ordered by the covariate)."""
    blocks: list[list[float]] = []      # [mean, weight, count]
    for v, w in zip(values, weights):
        blocks.append([float(v), float(w), 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0] + 1e-15:
            m2, w2, c2 = blocks.pop()
            m1, w1, c1 = blocks.pop()
            blocks.append([(m1 * w1 + m2 * w2) / (w1 + w2), w1 + w2, c1 + c2])
    return np.repeat([b[0] for b in blocks], [b[2] for b in blocks])


def fit_level_map(conf: np.ndarray, y: np.ndarray, shrink: float = SHRINK) -> dict[float, float]:
    """Distinct confidence value v -> monotone, shrunk empirical accuracy ((sum y + shrink * v) / (n + shrink))."""
    vals = np.unique(conf)
    n = np.array([(conf == v).sum() for v in vals], float)
    k = np.array([y[conf == v].sum() for v in vals], float)
    raw = (k + shrink * vals) / (n + shrink)
    return dict(zip(vals.tolist(), _pav(raw, n + shrink).tolist()))


def crossfit_level_map(conf: Sequence[float], correct: Sequence, clusters: Sequence, seed: int = 0,
                       folds: int = 2, shrink: float = SHRINK) -> np.ndarray:
    """Calibrated confidence for every unit: the level -> probability map is fitted on the other folds only
    (folds split by cluster = item, so units of one item never straddle the split). NaN stays NaN; values
    unseen in the training folds keep their original value."""
    c = np.asarray(conf, float)
    y = np.asarray(correct, float)
    cl = np.asarray([str(x) for x in clusters])
    out = c.copy()
    ids = np.array(sorted(set(cl.tolist())))
    rng = np.random.default_rng(seed)
    fold_of = dict(zip(ids.tolist(), (rng.permutation(ids.size) % folds).tolist()))
    f = np.array([fold_of[x] for x in cl])
    ok = ~np.isnan(c)
    for k in range(folds):
        tr, te = ok & (f != k), ok & (f == k)
        if tr.sum() == 0 or te.sum() == 0:
            continue
        mp = fit_level_map(c[tr], y[tr], shrink)
        out[te] = [mp.get(float(v), float(v)) for v in c[te]]
    return out


def signal_stats(units: Sequence[tuple]) -> dict[str, Any]:
    """units: [(item_id, unit, conf or nan, correct)] -> ECE / Brier / AUROC / n / accuracy over scored units."""
    c = np.array([u[2] for u in units], float)
    y = np.array([bool(u[3]) for u in units], float)
    ok = ~np.isnan(c)
    return {"n": int(ok.sum()), "ece": ece(c[ok], y[ok]), "brier": brier(c[ok], y[ok]), "auroc": auroc(c[ok], y[ok]) if ok.any() else math.nan,
            "mean_conf": float(c[ok].mean()) if ok.any() else math.nan, "acc": float(y[ok].mean()) if ok.any() else math.nan}


def vc_remap_stats(units: Sequence[tuple], repeats: int = REPEATS, seed: int = 0) -> dict[str, Any]:
    """Cross-fitted VC re-mapping averaged over `repeats` random 2-fold splits -> ECE / Brier / AUROC after."""
    c = np.array([u[2] for u in units], float)
    y = np.array([bool(u[3]) for u in units], float)
    cl = [u[0] for u in units]
    ok = ~np.isnan(c)
    if not ok.any():
        return {"ece": math.nan, "brier": math.nan, "auroc": math.nan, "auroc_fullfit": math.nan}
    mp = fit_level_map(c[ok], y[ok])         # ONE monotone map fitted on all units: rank effect = merged levels (ties) only
    full = auroc(np.array([mp[float(v)] for v in c[ok]]), y[ok])
    e, br, au = [], [], []
    for r in range(repeats):
        z = crossfit_level_map(c, y, cl, seed=seed + 1000 * r)
        e.append(ece(z[ok], y[ok]))
        br.append(brier(z[ok], y[ok]))
        au.append(auroc(z[ok], y[ok]))
    return {"ece": float(np.nanmean(e)), "brier": float(np.nanmean(br)), "auroc": float(np.nanmean(au)), "auroc_fullfit": full}


def load_single_call_vn(run_rows: Sequence[dict], path=None, batch_size: int = 4096) -> dict[str, list[tuple]]:
    """run_id -> [(item_id, unit, verbalized-number confidence or nan, correct)] for single_call runs: the same
    units as analysis.explore.load_units, but scored with the run's stated number (extra conf_vn / unit_conf_vn)
    instead of its token probability."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    from analysis import explore as E
    from tasks import get_task
    path = path or E.RESULTS_DIR / "predictions.parquet"
    want = {r["run_id"]: r for r in run_rows}
    out: dict[str, list] = {rid: [] for rid in want}
    tasks: dict[str, Any] = {}
    ids = pa.array(sorted(want), pa.string())
    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=batch_size, columns=["run_id", "item_id", "confidence", "correct", "answer", "gold", "extra"]):
        batch = batch.filter(pc.is_in(batch.column("run_id"), value_set=ids))
        if batch.num_rows == 0:
            continue
        rid_l, item_l, corr_l, ans_l, gold_l, ex_l = (batch.column(c).to_pylist() for c in
                                                       ("run_id", "item_id", "correct", "answer", "gold", "extra"))
        for rid, it, co, an, go, ex in zip(rid_l, item_l, corr_l, ans_l, gold_l, ex_l):
            r = want[rid]
            e = json.loads(ex) if ex else {}
            if r["unit"] == "item":
                v = e.get("conf_vn")
                out[rid].append((it, "", math.nan if v is None else float(v), bool(co)))
                continue
            t = tasks.setdefault(r["task"], get_task(r["task"]))
            e2 = dict(e)
            e2["unit_confidence"] = e.get("unit_conf_vn") or {}
            for u in t.units({"item_id": it, "answer": an, "gold": go, "extra": e2}):
                c = u["confidence"]
                out[rid].append((u["item_id"], str(u["unit"]), math.nan if c is None else float(c), bool(u["correct"])))
    return out


# signals compared: key -> label
SIGNALS = {"verbalized_numeric": "VN (stated number)", "verbalized_categorical": "VC (stated category, fixed 0.9/0.6/0.3)",
           "vc_remap": "VC re-mapped (cross-fitted)", "single_call_vn": "Single call: stated number",
           "single_call": "Single call: token probability", "token_logprobs": "TL (token probability)"}


def cell_calibration(cell: Mapping[str, Any], sc_vn: Sequence[tuple] | None) -> list[dict]:
    """Rows (one per signal) of one cell; `cell['units']` = method -> units."""
    rows = []
    base = {"row": cell["row"], "task": cell["task"], "model": cell["model"]}
    u = cell["units"]
    for key in ("verbalized_numeric", "verbalized_categorical", "single_call", "token_logprobs"):
        if key in u:
            st = signal_stats(u[key])
            if key == "verbalized_categorical":     # how often the model says the top level (0.9)
                cc = np.array([x[2] for x in u[key]], float)
                st["frac_top"] = float(np.mean(cc[~np.isnan(cc)] >= 0.9)) if (~np.isnan(cc)).any() else math.nan
            rows.append({**base, "signal": key, **st})
    if "verbalized_categorical" in u:
        r = vc_remap_stats(u["verbalized_categorical"], seed=hash_seed(cell))
        s0 = signal_stats(u["verbalized_categorical"])
        rows.append({**base, "signal": "vc_remap", "n": s0["n"], "mean_conf": math.nan, "acc": s0["acc"], **r})
    if sc_vn:
        rows.append({**base, "signal": "single_call_vn", **signal_stats(sc_vn)})
    return rows


def hash_seed(cell: Mapping[str, Any]) -> int:
    return sum(ord(ch) * (i + 1) for i, ch in enumerate(f"{cell['task']}|{cell['model']}")) % 100000
