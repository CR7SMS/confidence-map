"""Metrics for "does this confidence score work?". Pure functions, no I/O.

Conventions
-----------
- `conf`: confidences in [0, 1]; `correct`: booleans / 0-1.
- Items whose confidence could not be obtained are excluded from the
  confidence metrics (and counted in `n_missing_confidence`). For the
  operational risk-coverage metrics they are kept in the denominator and are
  never auto-approved, which is how a deployment would treat them.
- Undefined values are returned as None with a reason, never NaN.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np


def _arr(conf, correct):
    c = np.asarray(conf, dtype=float)
    y = np.asarray(correct, dtype=float)
    if c.shape != y.shape:
        raise ValueError("conf and correct must have the same length")
    return c, y


def accuracy(correct: Sequence) -> float | None:
    y = np.asarray(correct, dtype=float)
    return float(y.mean()) if y.size else None


def auroc(conf: Sequence[float], correct: Sequence) -> tuple[float | None, str | None]:
    """AUROC of confidence for separating correct from incorrect items
    (Mann-Whitney U, ties count 0.5). Undefined if only one class is present
    or if confidence is constant (no ranking information at all)."""
    c, y = _arr(conf, correct)
    n_pos, n_neg = int(y.sum()), int((1 - y).sum())
    if n_pos == 0 or n_neg == 0:
        return None, "undefined: only one class (all correct or all incorrect)"
    if np.unique(c).size == 1:
        return None, "undefined: constant confidence"
    # average ranks handle ties
    order = np.argsort(c, kind="mergesort")
    ranks = np.empty_like(c)
    sorted_c = c[order]
    i = 0
    while i < len(c):
        j = i
        while j + 1 < len(c) and sorted_c[j + 1] == sorted_c[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    u = ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2
    return float(u / (n_pos * n_neg)), None


def brier(conf: Sequence[float], correct: Sequence) -> float | None:
    c, y = _arr(conf, correct)
    return float(np.mean((c - y) ** 2)) if c.size else None


def _uniform_bin_index(c: np.ndarray, n_bins: int) -> np.ndarray:
    # bins [0,.1), [.1,.2), ..., [.9, 1.0]  (1.0 goes in the last bin)
    return np.minimum((c * n_bins).astype(int), n_bins - 1)


def bucket_table(conf: Sequence[float], correct: Sequence, n_buckets: int = 10,
                 strategy: str = "uniform") -> list[dict[str, Any]]:
    """Per-bucket mean confidence vs accuracy.

    strategy="uniform": equal-width bins on [0, 1] (reliability diagram / ECE).
    strategy="quantile": ~equal-count buckets in confidence order (deciles).
        Tied confidences are never split across buckets, so with coarse
        verbalized scores you may get fewer than n_buckets buckets.
    Empty buckets are omitted.
    """
    c, y = _arr(conf, correct)
    if c.size == 0:
        return []
    if strategy == "uniform":
        idx = _uniform_bin_index(c, n_buckets)
        groups = [(k, np.where(idx == k)[0]) for k in range(n_buckets)]
        bounds = {k: (k / n_buckets, (k + 1) / n_buckets) for k in range(n_buckets)}
    elif strategy == "quantile":
        order = np.argsort(c, kind="mergesort")
        target = c.size / n_buckets
        groups, current, k = [], [], 0
        uniq = np.unique(c[order])
        for v in uniq:
            members = order[c[order] == v]
            current.extend(members.tolist())
            if len(current) >= target * 0.999 or v == uniq[-1]:
                groups.append((k, np.array(current)))
                current, k = [], k + 1
        bounds = {k: (float(c[g].min()), float(c[g].max())) for k, g in groups}
    else:
        raise ValueError(strategy)
    rows = []
    for k, g in groups:
        if len(g) == 0:
            continue
        rows.append({
            "bucket": k,
            "lo": round(bounds[k][0], 4),
            "hi": round(bounds[k][1], 4),
            "n": int(len(g)),
            "mean_conf": float(c[g].mean()),
            "accuracy": float(y[g].mean()),
        })
    return rows


def monotonicity(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Is accuracy non-decreasing as confidence rises (over non-empty buckets)?"""
    accs = [r["accuracy"] for r in rows]
    inversions = sum(1 for a, b in zip(accs, accs[1:]) if b < a - 1e-12)
    return {"monotonic": inversions == 0, "n_inversions": inversions, "n_buckets": len(rows)}


def ece(conf: Sequence[float], correct: Sequence, n_bins: int = 10) -> float | None:
    """Expected calibration error with equal-width bins (weighted |acc - conf|)."""
    c, y = _arr(conf, correct)
    if c.size == 0:
        return None
    rows = bucket_table(c, y, n_bins, "uniform")
    return float(sum(r["n"] / c.size * abs(r["accuracy"] - r["mean_conf"]) for r in rows))


def risk_coverage_curve(conf: Sequence[float | None], correct: Sequence) -> list[dict[str, float]]:
    """Auto-approve every item with confidence >= t, for each distinct t.

    Returns points sorted by decreasing threshold:
    {threshold, coverage (approved / ALL items), precision (correct / approved), n_approved}.
    Items with confidence None are counted in the denominator, never approved.
    """
    y_all = np.asarray(correct, dtype=float)
    n_total = y_all.size
    mask = np.array([v is not None for v in conf], dtype=bool)
    c = np.asarray([v for v in conf if v is not None], dtype=float)
    y = y_all[mask]
    pts = []
    for t in np.unique(c)[::-1]:
        sel = c >= t
        n = int(sel.sum())
        pts.append({"threshold": float(t), "coverage": n / n_total,
                    "precision": float(y[sel].mean()), "n_approved": n})
    return pts


def coverage_at_precision(curve: list[dict[str, float]], target: float) -> dict[str, Any]:
    """Max coverage among thresholds whose approved set has precision >= target."""
    ok = [p for p in curve if p["precision"] >= target - 1e-12]
    if not ok:
        return {"target_precision": target, "coverage": 0.0, "threshold": None,
                "precision": None, "n_approved": 0}
    best = max(ok, key=lambda p: (p["coverage"], -p["threshold"]))
    return {"target_precision": target, "coverage": best["coverage"],
            "threshold": best["threshold"], "precision": best["precision"],
            "n_approved": best["n_approved"]}


def _mean(vals):
    vals = [v for v in vals if v is not None]
    return float(np.mean(vals)) if vals else None


def accuracy_by_confidence_value(conf: Sequence[float], correct: Sequence,
                                 max_values: int = 12) -> list[dict[str, Any]] | None:
    """Per distinct confidence value: n and accuracy (e.g. per High/Medium/Low
    level, or per self-consistency agreement level). None if the score has
    more than `max_values` distinct values (then the bucket tables apply)."""
    c, y = _arr(conf, correct)
    vals = np.unique(np.round(c, 6))
    if c.size == 0 or vals.size > max_values:
        return None
    out = []
    for v in vals[::-1]:
        sel = np.isclose(c, v)
        out.append({"confidence": float(v), "n": int(sel.sum()), "accuracy": float(y[sel].mean())})
    return out


# ---------------------------------------------------------------------------
# Post-hoc calibration (metrics-time transform, no API calls)
# ---------------------------------------------------------------------------

def _logit(c: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    c = np.clip(c, eps, 1 - eps)
    return np.log(c / (1 - c))


def platt_fit(conf: Sequence[float], correct: Sequence, iters: int = 100):
    """Platt scaling on the logit of the confidence: p = sigmoid(a*logit(c)+b).
    Uses Platt's smoothed targets ((N+ +1)/(N+ +2), 1/(N- +2)) so a separable
    or tiny training set cannot blow up, and Newton steps with a tiny ridge.
    Returns a function conf -> calibrated conf."""
    c, y = _arr(conf, correct)
    x = _logit(c)
    n_pos, n_neg = y.sum(), (1 - y).sum()
    t = np.where(y == 1, (n_pos + 1) / (n_pos + 2), 1 / (n_neg + 2))
    X = np.column_stack([x, np.ones_like(x)])
    w = np.zeros(2)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(X @ w)))
        g = X.T @ (p - t)
        H = X.T @ (X * (p * (1 - p))[:, None]) + 1e-6 * np.eye(2)
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-10:
            break

    def f(new_conf):
        z = np.column_stack([_logit(np.asarray(new_conf, dtype=float)), np.ones(len(new_conf))]) @ w
        return 1 / (1 + np.exp(-z))
    f.params = {"a": float(w[0]), "b": float(w[1])}
    return f


def isotonic_fit(conf: Sequence[float], correct: Sequence):
    """Isotonic regression (pool-adjacent-violators) of correctness on
    confidence. Prediction is a non-decreasing step function: the fitted value
    at the largest training confidence <= x (the lowest fitted value below the
    training range). Returns a function conf -> calibrated conf."""
    c, y = _arr(conf, correct)
    xs = np.unique(c)
    # one block per distinct training value: (sum y, weight)
    sums = [float(y[c == v].sum()) for v in xs]
    wts = [float((c == v).sum()) for v in xs]
    blocks = []  # [sum, weight, n_values]
    for s, w in zip(sums, wts):
        blocks.append([s, w, 1])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]:
            s2, w2, k2 = blocks.pop()
            blocks[-1][0] += s2
            blocks[-1][1] += w2
            blocks[-1][2] += k2
    fitted = np.concatenate([[b[0] / b[1]] * b[2] for b in blocks])

    def f(new_conf):
        q = np.asarray(new_conf, dtype=float)
        idx = np.searchsorted(xs, q, side="right") - 1
        return fitted[np.clip(idx, 0, len(xs) - 1)]
    return f


def crossfit_calibrate(conf: Sequence[float | None], correct: Sequence, kind: str = "platt",
                       folds: int = 2, seed: int = 0) -> tuple[list[float | None] | None, str | None]:
    """K-fold cross-fitted calibration: every item's calibrated confidence
    comes from a calibrator fitted on the *other* folds, so the calibrated
    metrics are honest (no item calibrates itself). Items without a
    confidence stay None. Returns (calibrated list, note)."""
    fit = {"platt": platt_fit, "isotonic": isotonic_fit}[kind]
    have = np.array([i for i, v in enumerate(conf) if v is not None])
    if have.size < 2 * folds:
        return None, "too few scored items"
    c = np.array([conf[i] for i in have], dtype=float)
    y = np.asarray(correct, dtype=float)[have]
    perm = np.random.default_rng(seed).permutation(have.size)
    out = np.empty(have.size)
    for k in range(folds):
        test = perm[k::folds]
        train = np.setdiff1d(perm, test)
        out[test] = fit(c[train], y[train])(c[test])
    res: list[float | None] = [None] * len(conf)
    for j, i in enumerate(have):
        res[i] = float(out[j])
    return res, None


def calibrated_metrics(records: list[dict[str, Any]], kinds: Sequence[str] = ("platt", "isotonic"),
                       folds: int = 2, seed: int = 0,
                       precision_targets: Sequence[float] = (0.95, 0.90)) -> dict[str, Any]:
    """Raw-vs-calibrated comparison for one run (2-fold cross-fit by default).
    Note: a single monotone map leaves AUROC and coverage@precision unchanged;
    with cross-fitting two maps are mixed, so they can move a little."""
    correct = [bool(r["correct"]) for r in records]
    confs = [r["confidence"] for r in records]
    out: dict[str, Any] = {"folds": folds, "seed": seed}
    for kind in kinds:
        cal, note = crossfit_calibrate(confs, correct, kind, folds, seed)
        if cal is None:
            out[kind] = {"note": note}
            continue
        have = [i for i, v in enumerate(cal) if v is not None]
        c = [cal[i] for i in have]
        y = [correct[i] for i in have]
        curve = risk_coverage_curve(cal, correct)
        out[kind] = {
            "ece": ece(c, y), "brier": brier(c, y), "auroc": auroc(c, y)[0],
            "mean_confidence": _mean(c),
            "coverage_at_precision": [coverage_at_precision(curve, t) for t in precision_targets],
        }
    return out


def cost_summary(usages: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "avg_calls": _mean([u.get("n_calls") for u in usages]),
        # calls the method's confidence needs per item, including answer calls
        # re-used from another method's cache (P(True) re-uses the answer call)
        "avg_calls_total": _mean([(u.get("n_calls") or 0) + (u.get("n_calls_reused") or 0) for u in usages]),
        "avg_input_tokens": _mean([u.get("input_tokens") for u in usages]),
        "avg_output_tokens": _mean([u.get("output_tokens") for u in usages]),
        "avg_reasoning_tokens": _mean([u.get("reasoning_tokens") for u in usages]),
        "avg_latency_s": _mean([u.get("latency_s") for u in usages]),
        "total_input_tokens": int(sum(u.get("input_tokens") or 0 for u in usages)),
        "total_output_tokens": int(sum(u.get("output_tokens") or 0 for u in usages)),
    }


def compute_all(records: list[dict[str, Any]], n_bins: int = 10,
                precision_targets: Sequence[float] = (0.95, 0.90)) -> dict[str, Any]:
    """All metrics for one run. Each record needs: correct (bool),
    confidence (float|None), parse_ok (bool), usage (dict)."""
    correct = [bool(r["correct"]) for r in records]
    confs = [r["confidence"] for r in records]
    have = [i for i, v in enumerate(confs) if v is not None]
    c = [confs[i] for i in have]
    y = [correct[i] for i in have]
    au, au_note = auroc(c, y) if have else (None, "no confidences")
    uniform = bucket_table(c, y, n_bins, "uniform")
    quant = bucket_table(c, y, n_bins, "quantile")
    curve = risk_coverage_curve(confs, correct)
    vals, counts = np.unique(np.round(c, 4), return_counts=True) if c else ([], [])
    return {
        "n": len(records),
        "n_with_confidence": len(have),
        "n_missing_confidence": len(records) - len(have),
        "n_parse_failures": sum(1 for r in records if not r.get("parse_ok", True)),
        "n_invalid_answer": sum(1 for r in records if r.get("answer") is None),
        "invalid_rate": (sum(1 for r in records if r.get("answer") is None) / len(records)) if records else None,
        "accuracy": accuracy(correct),
        "accuracy_on_scored": accuracy(y),
        "auroc": au,
        "auroc_note": au_note,
        "brier": brier(c, y) if c else None,
        "ece": ece(c, y, n_bins) if c else None,
        "mean_confidence": _mean(c),
        "share_conf_ge_90": float(np.mean(np.asarray(c) >= 0.9)) if c else None,
        "n_distinct_confidences": int(len(vals)),
        "confidence_histogram": {f"{v:g}": int(k) for v, k in zip(vals, counts)},
        "accuracy_by_confidence_value": accuracy_by_confidence_value(c, y) if c else None,
        "buckets_uniform": uniform,
        "buckets_uniform_monotonicity": monotonicity(uniform),
        "buckets_quantile": quant,
        "buckets_quantile_monotonicity": monotonicity(quant),
        "coverage_at_precision": [coverage_at_precision(curve, t) for t in precision_targets],
        "risk_coverage_curve": curve,
        "cost": cost_summary([r["usage"] for r in records]),
        "calibrated": calibrated_metrics(records, precision_targets=precision_targets),
    }
