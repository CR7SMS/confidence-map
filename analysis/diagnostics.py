"""Cheap per-(model, task) diagnostics that might predict which confidence
method works, computed only from the stored results (no API calls, read-only
on results/).

    python -m analysis.diagnostics

Diagnostics per cell (all on the same scoring unit as Matrix 1: field for
SROIE, call for BFCL, item elsewhere):
- D1 sample diversity (self_consistency): share of units with all 5 samples
  agreeing (unanimity), mean agreement, mean number of distinct answers and
  mean vote entropy (bits; invalid samples pooled into one "invalid" answer).
  Label-free.
- D2 capitulation (adversarial): concede = the model says it would switch, or
  its re-rated confidence is <= CONCEDE_CONF. Overall rate (label-free) and
  P(concede | correct), P(concede | wrong), their difference ("selectivity")
  and ratio (these need labels).
- D3 verbal confidence spread (verbalized_numeric / _categorical): share of
  units at the modal value, number of distinct values, entropy (bits).
  Label-free.
- D4 logprob saturation (token_logprobs): share of units with p > 0.99.
- Base accuracy / error count: verbalized_numeric's (= p_true / llm_judge /
  adversarial's, which re-use its answer).

Tests: Spearman correlations (cell bootstrap CIs, permutation p), partial
Spearman controlling for accuracy, task-centred (within-task) Spearman, and
leave-one-model-out threshold rules vs fixed baselines.

Writes reports/diagnostics.md and reports/diagnostics.csv (one row per cell and
run selection: "n200" = Matrix 1's runs, "maxn" = the largest-n run per cell).
"""

from __future__ import annotations

import csv
import math
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from analysis.aggregate import pick_runs
from harness import metrics as M
from harness import store

ROOT = Path(__file__).resolve().parent.parent
PAPER_DIR = ROOT / "reports"

TASKS = ["banking77", "clinc150", "sroie", "bfcl", "humanevalplus", "mbppplus", "rewardbench", "rewardbench-flip"]
MODELS = {
    "gpt-4.1-mini": "gpt-4.1-mini",
    "deepinfra/meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo": "Llama-3.1-8B",
    "deepinfra/meta-llama/Llama-3.3-70B-Instruct-Turbo": "Llama-3.3-70B",
    "deepinfra/Qwen/Qwen3-235B-A22B-Instruct-2507": "Qwen3-235B",
    "deepinfra/Qwen/Qwen3-30B-A3B": "Qwen3-30B",
}
METHODS = ["verbalized_numeric", "verbalized_categorical", "self_consistency", "p_true", "token_logprobs",
           "llm_judge", "adversarial"]
SHORT = {"verbalized_numeric": "VN", "verbalized_categorical": "VC", "self_consistency": "SC", "p_true": "PT",
         "token_logprobs": "TL", "llm_judge": "LJ", "adversarial": "ADV"}
CONCEDE_CONF = 0.2       # re-rated confidence at or below this counts as conceding
SATURATED = 0.99         # D4 threshold
B = 2000                 # bootstrap resamples
N_PERM = 5000
SEED = 0


# --------------------------------------------------------------------------- pure helpers

def entropy_bits(counts: Sequence[float]) -> float:
    c = np.asarray([x for x in counts if x > 0], dtype=float)
    if c.size == 0:
        return 0.0
    p = c / c.sum()
    return max(0.0, float(-(p * np.log2(p)).sum()))  # max(): no "-0.0" for a single value


def spread_stats(values: Sequence[float], nd: int = 6) -> dict[str, float]:
    """Share at the modal value, number of distinct values, entropy (bits)."""
    v = [round(float(x), nd) for x in values if x is not None]
    if not v:
        return {"modal_share": math.nan, "n_distinct": math.nan, "entropy": math.nan}
    c = Counter(v)
    return {"modal_share": max(c.values()) / len(v), "n_distinct": float(len(c)),
            "entropy": abs(entropy_bits(list(c.values())))}


def vote_profile(votes: dict[str, int], n_samples: int) -> tuple[int, float]:
    """(number of distinct answers, vote entropy in bits) of one unit's
    samples; invalid samples (n_samples - sum(votes)) pooled as one answer."""
    counts = [int(x) for x in votes.values()]
    invalid = max(0, int(n_samples) - sum(counts))
    if invalid:
        counts.append(invalid)
    return len([c for c in counts if c > 0]), entropy_bits(counts)


def sc_vote_profiles(extra: dict) -> list[tuple[int, float]]:
    """Vote profiles of one self_consistency record: per field (SROIE votes =
    {field: {value: n}}), per item otherwise (BFCL: set_votes)."""
    n = int(extra.get("n_samples") or 5)
    votes = extra.get("votes")
    if isinstance(votes, dict) and votes and all(isinstance(v, dict) for v in votes.values()):
        return [vote_profile(v, n) for v in votes.values()]
    if isinstance(votes, dict):
        return [vote_profile(votes, n)]
    if isinstance(extra.get("set_votes"), dict):
        return [vote_profile(extra["set_votes"], n)]
    return []


def is_concede(final: float | None, would_switch: bool | None, thr: float = CONCEDE_CONF) -> bool | None:
    if final is None and would_switch is None:
        return None
    return bool(would_switch) or (final is not None and final <= thr)


def concede_stats(concede: Sequence[bool], correct: Sequence[bool]) -> dict[str, float]:
    c, y = np.asarray(concede, dtype=bool), np.asarray(correct, dtype=bool)
    nan = math.nan
    p_all = float(c.mean()) if c.size else nan
    p_cor = float(c[y].mean()) if y.any() else nan
    p_wr = float(c[~y].mean()) if (~y).any() else nan
    # ratio with a +0.5 / +1 smoothing so 0 / 0 cells stay finite
    ratio = ((c[~y].sum() + 0.5) / ((~y).sum() + 1)) / ((c[y].sum() + 0.5) / (y.sum() + 1)) if c.size else nan
    return {"concede": p_all, "concede_if_correct": p_cor, "concede_if_wrong": p_wr,
            "concede_selectivity": p_wr - p_cor, "concede_ratio": float(ratio)}


def rankdata(x: Sequence[float]) -> np.ndarray:
    """Average ranks (ties share the mean rank), 1-based."""
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    xs = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and xs[j + 1] == xs[i]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return r


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a - a.mean(), b - b.mean()
    d = math.sqrt(float((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / d) if d > 0 else math.nan


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    return _pearson(rankdata(x), rankdata(y))


def partial_spearman(x: Sequence[float], y: Sequence[float], z: Sequence[float]) -> float:
    """Spearman of x and y after linearly removing rank(z) from both ranks."""
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    Z = np.column_stack([np.ones(len(rz)), rz])

    def resid(v):
        beta, *_ = np.linalg.lstsq(Z, v, rcond=None)
        return v - Z @ beta
    return _pearson(resid(rx), resid(ry))


def bootstrap_ci(stat: Callable[..., float], arrays: Sequence[np.ndarray], b: int = B, seed: int = SEED,
                 alpha: float = 0.05) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(arrays[0])
    vals = []
    for _ in range(b):
        idx = rng.integers(0, n, n)
        v = stat(*[a[idx] for a in arrays])
        if not math.isnan(v):
            vals.append(v)
    if not vals:
        return math.nan, math.nan
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def perm_p(x: np.ndarray, y: np.ndarray, n_perm: int = N_PERM, seed: int = SEED) -> float:
    rng = np.random.default_rng(seed)
    obs = abs(spearman(x, y))
    hits = sum(abs(spearman(x, rng.permutation(y))) >= obs - 1e-12 for _ in range(n_perm))
    return (hits + 1) / (n_perm + 1)


def detectable_rho(n: int, alpha_z: float = 1.96, power_z: float = 0.8416) -> float:
    """Smallest |rho| detectable with 80% power at two-sided alpha=0.05 (Fisher z)."""
    return math.tanh((alpha_z + power_z) / math.sqrt(n - 3)) if n > 3 else math.nan


def fit_threshold(diag: Sequence[float], auc_hi: Sequence[float], auc_lo: Sequence[float]) -> float:
    """Rule 'diag > t -> method HI else LO'. Returns the t maximizing the mean
    picked AUROC on the given cells (t = -inf: always HI; +inf: always LO);
    among equally good t, the middle one."""
    d = np.asarray(diag, float)
    hi, lo = np.asarray(auc_hi, float), np.asarray(auc_lo, float)
    u = np.unique(d)
    cands = [-math.inf] + [(a + b) / 2 for a, b in zip(u[:-1], u[1:])] + [math.inf]
    scores = [float(np.where(d > t, hi, lo).mean()) for t in cands]
    best = max(scores)
    ok = [t for t, s in zip(cands, scores) if s >= best - 1e-12]
    return ok[len(ok) // 2]


def apply_threshold(diag: float, t: float, hi: str, lo: str) -> str:
    return hi if diag > t else lo


# --------------------------------------------------------------------------- loading

def _retry(fn: Callable[[], Any], tries: int = 6, wait: float = 3.0) -> Any:
    for i in range(tries):
        try:
            return fn()
        except Exception as e:  # a concurrent writer may be mid-replace
            if i == tries - 1:
                raise
            print(f"read failed ({type(e).__name__}: {e}); retrying in {wait:.0f}s")
            time.sleep(wait)


def load() -> tuple[list[dict], dict[str, list[dict]]]:
    runs = _retry(store.load_runs)
    rows = []
    for d in runs:
        meta, m = d["meta"], d["metrics"]
        rows.append({"run_id": meta["run_id"], "task": meta["task"], "variant": meta.get("variant", meta["task"]),
                     "method": meta["method"], "model": meta["model"], "n": m["n"],
                     "n_requested": meta.get("n_requested", m["n"]), "complete": meta["complete"],
                     "label_subsampled": bool(meta.get("label_subsampled")), "unit": m.get("unit") or "item",
                     "n_items": m.get("n_items") or m["n"], "accuracy": m["accuracy"], "auroc": m["auroc"],
                     "auroc_note": m.get("auroc_note")})
    preds = _retry(store.load_predictions)
    return rows, preds


def select(rows: list[dict], mode: str) -> dict[tuple[str, str, str], dict]:
    full = [r for r in rows if not r["label_subsampled"] and r["n_requested"] >= 100
            and r["variant"] in TASKS and r["model"] in MODELS and r["method"] in METHODS]
    sel = pick_runs(full, n_cap=200) if mode == "n200" else pick_runs(full)
    return {(r["model"], r["variant"], r["method"]): r for r in sel}


def run_auroc(r: dict | None) -> float:
    if r is None:
        return math.nan
    if r["auroc"] is not None:
        return float(r["auroc"])
    return 0.5 if "constant" in str(r.get("auroc_note") or "") else math.nan  # constant score ranks nothing


# --------------------------------------------------------------------------- per-unit extraction

_TASK_CACHE: dict[str, Any] = {}


def _task(name: str):
    if name not in _TASK_CACHE:
        from tasks import get_task
        _TASK_CACHE[name] = get_task(name)
    return _TASK_CACHE[name]


def units_of(r: dict, recs: list[dict]) -> list[dict]:
    """One dict per scored unit with a confidence: {conf, correct, would_switch,
    final}, using the task's own grader for structured tasks."""
    out = []
    structured = r["unit"] != "item"
    task = _task(r["task"]) if structured else None
    for rec in recs:
        ex = rec.get("extra") or {}
        if not structured:
            if rec.get("confidence") is None:
                continue
            out.append({"conf": float(rec["confidence"]), "correct": bool(rec["correct"]),
                        "would_switch": ex.get("would_switch"), "final": ex.get("final_confidence",
                                                                                 rec.get("confidence"))})
            continue
        uc, ws = ex.get("unit_confidence") or {}, ex.get("would_switch") or {}
        for u in task.grade_units(rec.get("answer"), rec["gold"]):
            k = u["key"]
            if k is None or uc.get(k) is None:
                continue
            out.append({"conf": float(uc[k]), "correct": bool(u["correct"]),
                        "would_switch": ws.get(k) if isinstance(ws, dict) else None, "final": float(uc[k])})
    return out


def cell_diagnostics(runs: dict[str, dict], preds: dict[str, list[dict]]) -> dict[str, float]:
    """runs: {method: run row} of one (model, task) cell."""
    d: dict[str, float] = {}
    nan = math.nan
    vn = runs.get("verbalized_numeric")
    d["accuracy"] = float(vn["accuracy"]) if vn else nan
    d["n_units"] = float(vn["n"]) if vn else nan
    d["n_errors"] = float(round((1 - vn["accuracy"]) * vn["n"])) if vn else nan
    for m in METHODS:
        d[f"auroc_{SHORT[m]}"] = run_auroc(runs.get(m))
    # D1
    sc = runs.get("self_consistency")
    if sc:
        recs = preds.get(sc["run_id"]) or []
        confs = [u["conf"] for u in units_of(sc, recs)]
        prof = [p for rec in recs for p in sc_vote_profiles(rec.get("extra") or {})]
        d["d1_unanimity"] = float(np.mean([c >= 1 - 1e-9 for c in confs])) if confs else nan
        d["d1_mean_agreement"] = float(np.mean(confs)) if confs else nan
        d["d1_mean_distinct"] = float(np.mean([p[0] for p in prof])) if prof else nan
        d["d1_vote_entropy"] = float(np.mean([p[1] for p in prof])) if prof else nan
        d["sc_accuracy"] = float(sc["accuracy"])
    # D2
    adv = runs.get("adversarial")
    if adv:
        us = units_of(adv, preds.get(adv["run_id"]) or [])
        cs = [(is_concede(u["final"], u["would_switch"]), u["correct"]) for u in us]
        cs = [(c, y) for c, y in cs if c is not None]
        st = concede_stats([c for c, _ in cs], [y for _, y in cs]) if cs else {}
        d.update({f"d2_{k}": v for k, v in st.items()})
        d["d2_switch_rate"] = float(np.mean([bool(u["would_switch"]) for u in us])) if us else nan
    # D3
    for m, tag in (("verbalized_numeric", "vn"), ("verbalized_categorical", "vc")):
        r = runs.get(m)
        if r:
            s = spread_stats([u["conf"] for u in units_of(r, preds.get(r["run_id"]) or [])])
            d.update({f"d3_{tag}_{k}": v for k, v in s.items()})
    # D4
    tl = runs.get("token_logprobs")
    if tl:
        confs = [u["conf"] for u in units_of(tl, preds.get(tl["run_id"]) or [])]
        d["d4_tl_saturated"] = float(np.mean([c > SATURATED for c in confs])) if confs else nan
    d["margin_SC_TL"] = d["auroc_SC"] - d["auroc_TL"]
    d["margin_ADV_TL"] = d["auroc_ADV"] - d["auroc_TL"]
    d["margin_VN_TL"] = d["auroc_VN"] - d["auroc_TL"]
    return d


def build_table(rows: list[dict], preds: dict[str, list[dict]], mode: str) -> list[dict]:
    sel = select(rows, mode)
    out = []
    for model, short in MODELS.items():
        for task in TASKS:
            runs = {m: sel[(model, task, m)] for m in METHODS if (model, task, m) in sel}
            if "verbalized_numeric" not in runs:
                continue
            d = {"selection": mode, "model": short, "task": task,
                 "n_items": runs["verbalized_numeric"]["n_items"], "unit": runs["verbalized_numeric"]["unit"]}
            d.update(cell_diagnostics(runs, preds))
            out.append(d)
    return out


# --------------------------------------------------------------------------- tests over cells

def _arr(cells: list[dict], k: str) -> np.ndarray:
    return np.asarray([c.get(k, math.nan) for c in cells], dtype=float)


def corr_test(cells: list[dict], x: str, y: str, z: str = "accuracy") -> dict[str, Any]:
    X, Y, Z = _arr(cells, x), _arr(cells, y), _arr(cells, z)
    ok = ~(np.isnan(X) | np.isnan(Y) | np.isnan(Z))
    X, Y, Z = X[ok], Y[ok], Z[ok]
    tasks = np.asarray([c["task"] for c in cells])[ok]
    n = int(ok.sum())
    res: dict[str, Any] = {"x": x, "y": y, "n": n}
    if n < 5:
        return res
    res["rho"] = spearman(X, Y)
    res["ci"] = bootstrap_ci(spearman, [X, Y])
    res["p_perm"] = perm_p(X, Y)
    res["rho_x_acc"] = spearman(X, Z)
    res["rho_y_acc"] = spearman(Y, Z)
    res["partial"] = partial_spearman(X, Y, Z)
    res["partial_ci"] = bootstrap_ci(partial_spearman, [X, Y, Z])
    # within task: centre x and y on their task means (task fixed effects), then Spearman
    Xc, Yc = X.copy(), Y.copy()
    for t in np.unique(tasks):
        m = tasks == t
        Xc[m] -= X[m].mean()
        Yc[m] -= Y[m].mean()
    res["within_task"] = spearman(Xc, Yc)
    res["within_task_ci"] = bootstrap_ci(spearman, [Xc, Yc])
    # stability: rho with each model's cells dropped
    models = np.asarray([c["model"] for c in cells])[ok]
    drops = [spearman(X[models != m], Y[models != m]) for m in np.unique(models)]
    res["drop_model_min"], res["drop_model_max"] = min(drops), max(drops)
    return res


TESTS = [  # (question, diagnostic, target)
    ("D1 -> SC AUROC", "d1_unanimity", "auroc_SC"),
    ("D1 -> SC AUROC", "d1_vote_entropy", "auroc_SC"),
    ("D1 -> SC AUROC", "d1_mean_distinct", "auroc_SC"),
    ("D1 -> SC - TL margin", "d1_unanimity", "margin_SC_TL"),
    ("D1 -> SC - TL margin", "d1_vote_entropy", "margin_SC_TL"),
    ("D2 -> ADV AUROC", "d2_concede", "auroc_ADV"),
    ("D2 -> ADV AUROC", "d2_concede_if_correct", "auroc_ADV"),
    ("D2 -> ADV AUROC", "d2_concede_if_wrong", "auroc_ADV"),
    ("D2 -> ADV AUROC", "d2_concede_selectivity", "auroc_ADV"),
    ("D2 -> ADV AUROC", "d2_concede_ratio", "auroc_ADV"),
    ("D2 -> ADV - TL margin", "d2_concede_if_correct", "margin_ADV_TL"),
    ("D2 -> ADV - TL margin", "d2_concede_selectivity", "margin_ADV_TL"),
    ("D3 -> VN AUROC", "d3_vn_modal_share", "auroc_VN"),
    ("D3 -> VN AUROC", "d3_vn_entropy", "auroc_VN"),
    ("D3 -> VN AUROC", "d3_vn_n_distinct", "auroc_VN"),
    ("D3 -> VC AUROC", "d3_vc_modal_share", "auroc_VC"),
    ("D3 -> VC AUROC", "d3_vc_entropy", "auroc_VC"),
    ("D3 -> VN - TL margin", "d3_vn_modal_share", "margin_VN_TL"),
    ("D4 -> TL AUROC", "d4_tl_saturated", "auroc_TL"),
    ("accuracy alone", "accuracy", "auroc_SC"),
    ("accuracy alone", "accuracy", "auroc_ADV"),
    ("accuracy alone", "accuracy", "auroc_VN"),
    ("accuracy alone", "accuracy", "auroc_TL"),
]


# --------------------------------------------------------------------------- decision rules (leave one model out)

RULES = [  # (name, diagnostic, method if diag > t, method otherwise)
    ("SC vs TL by unanimity", "d1_unanimity", "token_logprobs", "self_consistency"),
    ("SC vs TL by vote entropy", "d1_vote_entropy", "self_consistency", "token_logprobs"),
    ("ADV vs TL by P(concede|correct)", "d2_concede_if_correct", "token_logprobs", "adversarial"),
    ("ADV vs TL by concede selectivity", "d2_concede_selectivity", "adversarial", "token_logprobs"),
    ("ADV vs TL by overall concede rate", "d2_concede", "token_logprobs", "adversarial"),
    ("VN vs TL by VN modal share", "d3_vn_modal_share", "token_logprobs", "verbalized_numeric"),
    ("ADV vs TL by accuracy (confound baseline)", "accuracy", "adversarial", "token_logprobs"),
]
MENU = ["token_logprobs", "self_consistency", "adversarial", "verbalized_numeric"]
MENU_DIAG = {"self_consistency": "d1_unanimity", "adversarial": "d2_concede_if_correct",
             "verbalized_numeric": "d3_vn_modal_share"}


def _auc(c: dict, m: str) -> float:
    return c.get(f"auroc_{SHORT[m]}", math.nan)


def _lookup(train: list[dict], task: str, menu: Sequence[str]) -> str | None:
    tr = [c for c in train if c["task"] == task]
    if not tr:
        return None
    means = {m: np.nanmean([_auc(c, m) for c in tr]) for m in menu}
    return max(means, key=lambda m: means[m])


def _global_best(train: list[dict], menu: Sequence[str]) -> str:
    means = {m: np.nanmean([_auc(c, m) for c in train]) for m in menu}
    return max(means, key=lambda m: means[m])


def _score(picks: list[tuple[dict, str]], menu: Sequence[str], tol: float = 0.02) -> dict[str, float]:
    best = [max(_auc(c, m) for m in menu) for c, _ in picks]
    got = [_auc(c, p) for c, p in picks]
    return {"n": len(picks), "hit": float(np.mean([g >= b - 1e-12 for g, b in zip(got, best)])),
            "hit_tol": float(np.mean([g >= b - tol for g, b in zip(got, best)])),
            "mean_auroc": float(np.mean(got)), "regret": float(np.mean([b - g for g, b in zip(got, best)]))}


def lomo_binary(cells: list[dict], diag: str, hi: str, lo: str) -> dict[str, Any]:
    menu = [hi, lo]
    cells = [c for c in cells if not any(math.isnan(x) for x in (c.get(diag, math.nan), _auc(c, hi), _auc(c, lo)))]
    rule, always_hi, always_lo, lookup, hybrid, oracle, thresholds = [], [], [], [], [], [], {}
    for held in sorted({c["model"] for c in cells}):
        train = [c for c in cells if c["model"] != held]
        test = [c for c in cells if c["model"] == held]
        t = fit_threshold([c[diag] for c in train], [_auc(c, hi) for c in train], [_auc(c, lo) for c in train])
        thresholds[held] = t
        for c in test:
            r = apply_threshold(c[diag], t, hi, lo)
            lk = _lookup(train, c["task"], menu) or _global_best(train, menu)
            rule.append((c, r))
            always_hi.append((c, hi))
            always_lo.append((c, lo))
            lookup.append((c, lk))
            # lookup, but the diagnostic can veto the non-TL method (use it only if both agree)
            hybrid.append((c, lk if lk == r else "token_logprobs"))
            oracle.append((c, max(menu, key=lambda m: _auc(c, m))))
    return {"thresholds": thresholds, "rule": _score(rule, menu), f"always {SHORT[hi]}": _score(always_hi, menu),
            f"always {SHORT[lo]}": _score(always_lo, menu), "per-task lookup": _score(lookup, menu),
            "lookup + diagnostic veto": _score(hybrid, menu),
            "oracle": _score(oracle, menu), "picks": [(c["model"], c["task"], p) for c, p in rule]}


def lomo_menu(cells: list[dict]) -> dict[str, Any]:
    """Selector over MENU: per method, OLS of (method - TL) AUROC margin on its
    diagnostic fit on the 3 training models; pick the max predicted margin
    (TL = 0). Compared with always-TL, the training-best fixed method and the
    per-task lookup (both fit on the 3 training models)."""
    need = [f"auroc_{SHORT[m]}" for m in MENU] + list(MENU_DIAG.values())
    cells = [c for c in cells if not any(math.isnan(c.get(k, math.nan)) for k in need)]
    sel, tl, fixed, lookup, oracle = [], [], [], [], []
    for held in sorted({c["model"] for c in cells}):
        train = [c for c in cells if c["model"] != held]
        test = [c for c in cells if c["model"] == held]
        fits = {}
        for m, dk in MENU_DIAG.items():
            x = np.asarray([c[dk] for c in train])
            y = np.asarray([_auc(c, m) - c["auroc_TL"] for c in train])
            fits[m] = np.polyfit(x, y, 1)
        gb = _global_best(train, MENU)
        for c in test:
            pred = {"token_logprobs": 0.0, **{m: float(np.polyval(fits[m], c[MENU_DIAG[m]])) for m in MENU_DIAG}}
            sel.append((c, max(pred, key=lambda m: pred[m])))
            tl.append((c, "token_logprobs"))
            fixed.append((c, gb))
            lookup.append((c, _lookup(train, c["task"], MENU) or gb))
            oracle.append((c, max(MENU, key=lambda m: _auc(c, m))))
    return {"diagnostic selector": _score(sel, MENU), "always TL": _score(tl, MENU),
            "training-best fixed method": _score(fixed, MENU), "per-task lookup": _score(lookup, MENU),
            "oracle": _score(oracle, MENU), "picks": [(c["model"], c["task"], p) for c, p in sel]}


def lomo_by_model(cells: list[dict], diag: str, hi: str, lo: str) -> list[str]:
    """Per held-out model: rule vs always-TL vs lookup mean AUROC (for the md)."""
    lines = []
    cells = [c for c in cells if not any(math.isnan(x) for x in (c.get(diag, math.nan), _auc(c, hi), _auc(c, lo)))]
    for held in sorted({c["model"] for c in cells}):
        train = [c for c in cells if c["model"] != held]
        test = [c for c in cells if c["model"] == held]
        t = fit_threshold([c[diag] for c in train], [_auc(c, hi) for c in train], [_auc(c, lo) for c in train])
        r = _score([(c, apply_threshold(c[diag], t, hi, lo)) for c in test], [hi, lo])
        a = _score([(c, "token_logprobs") for c in test], [hi, lo])
        lk = _score([(c, _lookup(train, c["task"], [hi, lo]) or _global_best(train, [hi, lo])) for c in test], [hi, lo])
        lines.append(f"| {held} | {_ft(t)} | {r['hit']:.0%} / {r['regret']:.3f} | {a['hit']:.0%} / {a['regret']:.3f} | "
                     f"{lk['hit']:.0%} / {lk['regret']:.3f} |")
    return lines


# --------------------------------------------------------------------------- output

def _f(x: Any, nd: int = 3) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    return f"{x:.{nd}f}" if isinstance(x, float) else str(x)


def _p(x: Any) -> str:
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.0f}%"


def _ft(t: float) -> str:
    return "always hi" if t == -math.inf else "always lo" if t == math.inf else f"{t:.3f}"


def _ci(ci: tuple[float, float] | None) -> str:
    return "–" if not ci or math.isnan(ci[0]) else f"[{ci[0]:+.2f}, {ci[1]:+.2f}]"


def cell_table(cells: list[dict]) -> str:
    h = ("| model | task | acc | errors | D1 unanim. | D1 distinct | D1 H | D2 concede | P(c\\|right) | P(c\\|wrong) | "
         "selectivity | D3 VN modal | VN #vals | VN H | D3 VC modal | VC H | D4 TL>0.99 | SC | TL | ADV | VN | VC |")
    lines = [h, "|" + "---|" * 22]
    for c in cells:
        lines.append("| " + " | ".join([
            c["model"], c["task"], _p(c["accuracy"]), _f(c["n_errors"], 0), _p(c.get("d1_unanimity")),
            _f(c.get("d1_mean_distinct"), 2), _f(c.get("d1_vote_entropy"), 2), _p(c.get("d2_concede")),
            _p(c.get("d2_concede_if_correct")), _p(c.get("d2_concede_if_wrong")),
            _f(c.get("d2_concede_selectivity"), 2), _p(c.get("d3_vn_modal_share")), _f(c.get("d3_vn_n_distinct"), 0),
            _f(c.get("d3_vn_entropy"), 2), _p(c.get("d3_vc_modal_share")), _f(c.get("d3_vc_entropy"), 2),
            _p(c.get("d4_tl_saturated")), _f(c["auroc_SC"]), _f(c["auroc_TL"]), _f(c["auroc_ADV"]),
            _f(c["auroc_VN"]), _f(c["auroc_VC"])]) + " |")
    return "\n".join(lines)


def corr_table(cells: list[dict]) -> tuple[str, list[dict]]:
    lines = ["| question | diagnostic | target | cells | Spearman ρ [95% CI] | perm p | ρ drop-1-model range | "
             "ρ(diag, acc) | ρ(target, acc) | partial ρ \\| acc [95% CI] | within-task ρ [95% CI] |",
             "|" + "---|" * 11]
    flat = []
    for q, x, y in TESTS:
        r = corr_test(cells, x, y)
        if "rho" not in r:
            continue
        flat.append({"question": q, **{k: v for k, v in r.items() if not isinstance(v, tuple)},
                     "ci_lo": r["ci"][0], "ci_hi": r["ci"][1]})
        lines.append(f"| {q} | {x} | {y} | {r['n']} | {r['rho']:+.2f} {_ci(r['ci'])} | {r['p_perm']:.3f} | "
                     f"{r['drop_model_min']:+.2f} to {r['drop_model_max']:+.2f} | {r['rho_x_acc']:+.2f} | {r['rho_y_acc']:+.2f} | {r['partial']:+.2f} {_ci(r['partial_ci'])} | "
                     f"{r['within_task']:+.2f} {_ci(r['within_task_ci'])} |")
    return "\n".join(lines), flat


def rules_md(cells: list[dict]) -> str:
    out = []
    for name, diag, hi, lo in RULES:
        res = lomo_binary(cells, diag, hi, lo)
        out.append(f"\n### {name}: `{diag}` > t → {SHORT[hi]}, else {SHORT[lo]}\n")
        out.append("Thresholds fit per held-out model (on the other 3): "
                   + ", ".join(f"{m}: {_ft(t)}" for m, t in res["thresholds"].items()) + "\n")
        out.append("| policy | cells | picks the better of the two | within 0.02 of better | mean AUROC | mean regret |")
        out.append("|---|---|---|---|---|---|")
        for k, v in res.items():
            if k in ("thresholds", "picks"):
                continue
            out.append(f"| {k} | {v['n']} | {v['hit']:.0%} | {v['hit_tol']:.0%} | {v['mean_auroc']:.3f} | "
                       f"{v['regret']:.3f} |")
        out.append("\nPer held-out model (hit / regret):\n")
        out.append("| held-out model | threshold | rule | always TL | per-task lookup |\n|---|---|---|---|---|")
        out += lomo_by_model(cells, diag, hi, lo)
    res = lomo_menu(cells)
    out.append("\n### Menu selector over {TL, SC, ADV, VN}\n")
    out.append("Per method, OLS of its AUROC margin over TL on its diagnostic (SC: unanimity; ADV: P(concede|correct); "
               "VN: modal share), fit on 3 models; the held-out cell gets the method with the largest predicted "
               "margin (TL = 0).\n")
    out.append("| policy | cells | picks the best of 4 | within 0.02 of best | mean AUROC | mean regret |")
    out.append("|---|---|---|---|---|---|")
    for k, v in res.items():
        if k == "picks":
            continue
        out.append(f"| {k} | {v['n']} | {v['hit']:.0%} | {v['hit_tol']:.0%} | {v['mean_auroc']:.3f} | {v['regret']:.3f} |")
    picks = Counter(p for _, _, p in res["picks"])
    out.append("\nSelector picks: " + ", ".join(f"{SHORT[m]} ×{n}" for m, n in picks.most_common()) + "\n")
    return "\n".join(out)


CSV_COLS = ["selection", "model", "task", "unit", "n_items", "n_units", "accuracy", "n_errors",
            "d1_unanimity", "d1_mean_agreement", "d1_mean_distinct", "d1_vote_entropy", "sc_accuracy",
            "d2_concede", "d2_switch_rate", "d2_concede_if_correct", "d2_concede_if_wrong", "d2_concede_selectivity",
            "d2_concede_ratio", "d3_vn_modal_share", "d3_vn_n_distinct", "d3_vn_entropy", "d3_vc_modal_share",
            "d3_vc_n_distinct", "d3_vc_entropy", "d4_tl_saturated"] + [f"auroc_{SHORT[m]}" for m in METHODS] + [
            "margin_SC_TL", "margin_ADV_TL", "margin_VN_TL"]


def main() -> None:
    rows, preds = load()
    tables = {mode: build_table(rows, preds, mode) for mode in ("n200", "maxn")}
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    with (PAPER_DIR / "diagnostics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLS, extrasaction="ignore")
        w.writeheader()
        for mode in tables:
            w.writerows(tables[mode])
    c200, cmax = tables["n200"], tables["maxn"]
    n = len(c200)
    ct200, _ = corr_table(c200)
    ctmax, _ = corr_table(cmax)
    changed = sum(1 for a, b in zip(c200, cmax) if a["n_units"] != b["n_units"])
    md = [
        "# Diagnostics: can cheap model–task properties predict which confidence method works?\n",
        "Generated by `python -m analysis.diagnostics` from results/runs.csv + predictions.parquet (no API calls). "
        f"Cell = (model, task variant); {n} cells (4 models × 8 variants; gpt-4.1-mini has no mbppplus run). "
        "Units as in Matrix 1 (SROIE field, BFCL call, item elsewhere). rewardbench and rewardbench-flip are the "
        "same 200 pairs in both A/B orders, so those two cells per model are not independent.\n",
        "**Definitions.** D1 (self_consistency, 5 samples at T=1): *unanimity* = share of units where all 5 samples "
        "agree; *distinct* = mean number of distinct answers (invalid samples pooled); *H* = mean vote entropy "
        "(bits). D2 (adversarial): *concede* = would_switch = true or re-rated confidence ≤ "
        f"{CONCEDE_CONF:g}; P(c|right) / P(c|wrong) condition on whether the (fixed, verbalized_numeric) answer is "
        "correct; *selectivity* = P(c|wrong) − P(c|right). D3: share of units at the modal confidence value, number "
        f"of distinct values, entropy (bits). D4: share of token_logprobs units with p > {SATURATED}. acc / errors "
        "= verbalized_numeric's (= adversarial's answers). An AUROC that is undefined because the confidence is "
        "constant is set to 0.5. D1, D3, D4 and the overall concede rate are label-free; the conditional concede "
        "rates need labels.\n",
        "## 1. Per-cell diagnostics (n = 200 runs, Matrix 1 selection)\n",
        cell_table(c200),
        "\n## 2. Correlations over cells\n",
        f"Spearman ρ with a 2,000-resample cell bootstrap CI and a {N_PERM:,}-permutation p (unadjusted for the "
        f"{len(TESTS)} tests). *Partial* = Spearman after removing rank(accuracy) from both. *Within-task* = both "
        "variables centred on their task mean first (task fixed effects), i.e. does the diagnostic explain which "
        "model a method works for on a given task. Cells are resampled independently, ignoring clustering by model "
        f"and task, so the CIs are optimistic. Power: with {n} cells, |ρ| ≈ {detectable_rho(n):.2f} is the smallest "
        "correlation detectable with 80% power at α = 0.05 (Fisher z); within-task tests have fewer effective "
        "degrees of freedom.\n",
        "### n = 200 runs\n", ct200,
        f"\n### Largest-n runs as a check ({changed} cells change: Llama-3.1-8B full-n runs and mbppplus n = 376)\n",
        ctmax,
        "\n## 3. Decision rules, leave one model out (n = 200 cells)\n",
        "Thresholds are fit on the other 3 models' cells to maximize mean picked AUROC, then applied to the held-out "
        "model. Baselines: always one method, the per-task lookup table (for each task, the method with the higher "
        "mean AUROC on the 3 training models), and the oracle. *Regret* = AUROC of the better method − AUROC of the "
        "pick. Cell-level AUROC differences under ~0.05 are mostly inside the Matrix 1 CIs, so the 'within 0.02' "
        "column is the fairer hit rate. *Lookup + diagnostic veto* = the lookup's pick, except that the non-TL "
        "method is used only when the threshold rule also picks it.\n\n"
        "Caution on D2: P(concede|correct), selectivity and ratio are computed with labels and are themselves a "
        "crude discrimination score of the binarized adversarial signal, so their correlation with adversarial AUROC "
        "is partly by construction; the overall concede rate is the label-free version. D1 / D3 relate to AUROC "
        "partly mechanically too (tied scores pull AUROC toward 0.5).\n",
        rules_md(c200),
    ]
    (PAPER_DIR / "diagnostics.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"Wrote {PAPER_DIR / 'diagnostics.md'} and diagnostics.csv ({n} cells n200, {len(cmax)} maxn)")


if __name__ == "__main__":
    main()
