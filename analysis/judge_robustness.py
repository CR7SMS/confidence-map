"""Robustness of the judge-strength finding (reports/novelty_judge_rubric.md section 5; no API calls).

    python -m analysis.judge_robustness

The judge ablation (reports/judge_ablation.md) regresses the AUROC gain of a judge over the answerer's self-judge on a
cross-family indicator and the judge-minus-answerer accuracy ("strength gap"): cross = +0.001 [-0.015, +0.024], gap =
+0.382. Lu et al. (arXiv 2512.02304) report the opposite reading, with a different metric (verifier gain = precision of
accepted solutions - solver accuracy, at a binary verdict) and without a strength-gap control. This module redoes the
ablation's cells under their metric and adds the analyses the note asks for:

 B1  verifier gain at p_correct >= 50 (and at the best threshold), its headroom cap (1 - solver accuracy), FPR / FNR; regression
     on cross-family + strength gap (+ headroom).
 B2  self-preference: false-positive rate (p_correct >= 50 on wrong answers) and mean p_correct on wrong answers, by self /
     same-family / cross-family judge at matched strength gap.
 B3  answer and error agreement between the judge model's own answer and the answerer's answer as similarity covariates.
 B4  TOST equivalence test of the family coefficient (bound +-0.03), matched-gap strata, nearest-neighbour matching,
     leave-one-model-out and leave-one-benchmark-out.
 B5  the same with coverage@95 as the outcome.

Section C/D (serving mode of the Qwen3 models; top_logprobs) come from analysis/serving_probe.py and are appended.
Writes reports/judge_robustness.md and reports/judge_robustness.csv.
"""

from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from analysis import explore as E
from analysis import judge_ablation as JA
from analysis import map as M
from analysis import stacking as ST
from analysis import uncertainty as U
from analysis import variants as V
from analysis._lock import results_lock
from analysis.aggregate import drop_superseded, pick_runs
from analysis.diagnostics import MODELS as DIAG
from methods.llm_judge import JUDGE_BY_MODELS

PAPER_DIR = M.PAPER_DIR
SELF, XJ, VN = "llm_judge", "llm_judge_x", "verbalized_numeric"
SHORT_MODEL, FAMILY, RANK = JA.SHORT_MODEL, JA.FAMILY, JA.RANK
SEED = 20261109
B_REG = 4000
TOL = 0.03               # equivalence bound (AUROC or coverage@95 units)
THR = 0.5                # p_correct >= 50
THR_GRID = [round(t, 2) for t in np.arange(0.10, 0.951, 0.05)]
MIN_ACCEPT = 20          # minimum accepted units for the best-threshold gain
GAP_EDGES = (-0.05, 0.10)  # strength-gap strata: weaker judge | similar | stronger judge
GAP_NAME = ("weaker judge (gap < -0.05)", "similar (-0.05 to 0.10)", "stronger judge (gap > 0.10)")


# =========================================================================== pure helpers

def relation(judge: str, answerer: str) -> str:
    if judge == answerer:
        return "self"
    return "same-family" if FAMILY[judge] == FAMILY[answerer] else "cross-family"


def verifier_stats(p: np.ndarray, y: np.ndarray, thr: float = THR) -> dict[str, float]:
    """Lu et al.'s metric on one cell: accept = p >= thr (no p = not accepted). gain = precision of the accepted - solver accuracy."""
    p, y = np.asarray(p, float), np.asarray(y, bool)
    acc = np.nan_to_num(p, nan=-1.0) >= thr - 1e-12
    n, n_acc = len(y), int(acc.sum())
    solver = float(y.mean()) if n else math.nan
    prec = float(y[acc].mean()) if n_acc else math.nan
    wrong, right = ~y, y
    return {"n": n, "solver_acc": solver, "n_accept": n_acc, "accept_rate": n_acc / n if n else math.nan, "precision": prec,
            "gain": prec - solver if n_acc else math.nan, "headroom": 1.0 - solver,
            "gain_norm": (prec - solver) / (1.0 - solver) if n_acc and solver < 1 else math.nan,
            "fpr": float(acc[wrong].mean()) if wrong.any() else math.nan,
            "fnr": float((~acc)[right].mean()) if right.any() else math.nan,
            "mean_p_wrong": float(np.nanmean(p[wrong])) if wrong.any() and np.isfinite(p[wrong]).any() else math.nan,
            "mean_p_right": float(np.nanmean(p[right])) if right.any() and np.isfinite(p[right]).any() else math.nan}


def best_threshold_gain(p: np.ndarray, y: np.ndarray) -> dict[str, float]:
    best = {"thr": math.nan, "gain": math.nan}
    for t in THR_GRID:
        s = verifier_stats(p, y, t)
        if s["n_accept"] >= MIN_ACCEPT and not math.isnan(s["gain"]) and (math.isnan(best["gain"]) or s["gain"] > best["gain"]):
            best = {"thr": t, "gain": s["gain"]}
    return best


def pair_agreement(a: Mapping, b: Mapping) -> dict[str, float]:
    """a, b: key -> (answer_key or None, correct). Agreement of judge model b with answerer a over common keys."""
    keys = [k for k in a if k in b and a[k][0] is not None and b[k][0] is not None]
    if not keys:
        return {"agree": math.nan, "both_wrong_given_wrong": math.nan, "same_error": math.nan, "n_keys": 0}
    agree = np.mean([a[k][0] == b[k][0] for k in keys])
    wa = [k for k in keys if not a[k][1]]
    bw = np.mean([not b[k][1] for k in wa]) if wa else math.nan
    se = np.mean([(not b[k][1]) and a[k][0] == b[k][0] for k in wa]) if wa else math.nan
    return {"agree": float(agree), "both_wrong_given_wrong": float(bw), "same_error": float(se), "n_keys": len(keys)}


def design_matrix(recs: Sequence[Mapping], cols: Sequence[str]) -> np.ndarray:
    return np.column_stack([np.ones(len(recs))] + [[float(r[c]) for r in recs] for c in cols])


def boot_regression(recs: Sequence[Mapping], y_key: str, cols: Sequence[str], b: int = B_REG, seed: int = SEED) -> dict[str, Any] | None:
    """OLS of recs[y_key] on cols with a cluster bootstrap over benchmarks. Rows with NaN in y or cols are dropped."""
    recs = [r for r in recs if not any(isinstance(r[c], float) and math.isnan(r[c]) for c in [y_key, *cols])]
    if len(recs) < len(cols) + 4:
        return None
    X = design_matrix(recs, cols)
    y = np.array([r[y_key] for r in recs], float)
    beta = JA.ols(X, y)
    benches = sorted({r["bench"] for r in recs})
    idx_of = {bn: [i for i, r in enumerate(recs) if r["bench"] == bn] for bn in benches}
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(b):
        pick = rng.integers(0, len(benches), len(benches))
        ii = [i for p in pick for i in idx_of[benches[p]]]
        if np.linalg.matrix_rank(X[ii]) < X.shape[1]:
            continue
        draws.append(JA.ols(X[ii], y[ii]))
    d = np.array(draws)
    lo, hi = np.percentile(d, [2.5, 97.5], axis=0)
    r2 = float(1 - ((y - X @ beta) ** 2).sum() / ((y - y.mean()) ** 2).sum()) if np.ptp(y) > 0 else math.nan
    return {"cols": ["intercept", *cols], "beta": beta, "lo": lo, "hi": hi, "draws": d, "n": len(recs), "r2": r2,
            "p": [float(min(1.0, 2 * min((d[:, j] <= 0).mean(), (d[:, j] >= 0).mean()))) for j in range(X.shape[1])],
            "n_bench": len(benches)}


def tost(draws: np.ndarray, beta: float, bound: float = TOL) -> dict[str, float]:
    """Two one-sided tests of |coefficient| < bound from the bootstrap distribution: p = max(P(b <= -bound), P(b >= bound));
    equivalent at 5% when p < 0.05, i.e. when the 90% percentile interval lies inside (-bound, +bound)."""
    p_lo, p_hi = float((draws <= -bound).mean()), float((draws >= bound).mean())
    lo90, hi90 = np.percentile(draws, [5, 95])
    return {"beta": float(beta), "p_tost": max(p_lo, p_hi), "lo90": float(lo90), "hi90": float(hi90),
            "equivalent": bool(max(p_lo, p_hi) < 0.05), "bound": bound}


def weighted_rate(recs: Sequence[Mapping], num: str, den: str) -> float:
    d = sum(r[den] for r in recs)
    return sum(r[num] for r in recs) / d if d else math.nan


def boot_rate(recs: Sequence[Mapping], num: str, den: str, b: int = 2000, seed: int = SEED) -> tuple[float, float, float]:
    """Pooled rate sum(num)/sum(den) with a cluster bootstrap over benchmarks -> (rate, lo, hi)."""
    benches = sorted({r["bench"] for r in recs})
    pt = weighted_rate(recs, num, den)
    if len(benches) < 2:
        return pt, math.nan, math.nan
    by = {bn: [r for r in recs if r["bench"] == bn] for bn in benches}
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(b):
        pick = rng.integers(0, len(benches), len(benches))
        out.append(weighted_rate([r for p in pick for r in by[benches[p]]], num, den))
    out = [x for x in out if not math.isnan(x)]
    return pt, float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def boot_rate_diff(a: Sequence[Mapping], b: Sequence[Mapping], num: str, den: str, n: int = 2000, seed: int = SEED) -> tuple[float, float, float]:
    """Pooled rate of group a minus group b, cluster bootstrap over the benchmarks of both groups -> (diff, lo, hi)."""
    benches = sorted({r["bench"] for r in a} | {r["bench"] for r in b})
    pt = weighted_rate(a, num, den) - weighted_rate(b, num, den)
    if len(benches) < 2:
        return pt, math.nan, math.nan
    ga = {bn: [r for r in a if r["bench"] == bn] for bn in benches}
    gb = {bn: [r for r in b if r["bench"] == bn] for bn in benches}
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        pick = rng.integers(0, len(benches), len(benches))
        d = weighted_rate([r for p in pick for r in ga[benches[p]]], num, den) - weighted_rate([r for p in pick for r in gb[benches[p]]], num, den)
        if not math.isnan(d):
            out.append(d)
    return pt, float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def gap_stratum(gap: float) -> int:
    return 0 if gap < GAP_EDGES[0] else (1 if gap <= GAP_EDGES[1] else 2)


def nn_match(recs: Sequence[Mapping], y_key: str, caliper: float = 0.05) -> dict[str, Any]:
    """Each cross-family cell is matched (with replacement) to the same-family cell with the nearest strength gap within the caliper;
    mean paired difference of y_key (cross - same), cluster bootstrap over benchmarks of the cross cells."""
    cross = [r for r in recs if r["cross"] == 1 and not math.isnan(r[y_key])]
    same = [r for r in recs if r["cross"] == 0 and r["relation"] == "same-family" and not math.isnan(r[y_key])]
    pairs = []
    for r in cross:
        cand = [s for s in same if abs(s["gap"] - r["gap"]) <= caliper]
        if cand:
            s = min(cand, key=lambda s: abs(s["gap"] - r["gap"]))
            pairs.append((r["bench"], r[y_key] - s[y_key]))
    if len(pairs) < 3:
        return {"n_pairs": len(pairs), "n_cross": len(cross), "mean": math.nan, "lo": math.nan, "hi": math.nan}
    benches = sorted({p[0] for p in pairs})
    by = {bn: [d for bb, d in pairs if bb == bn] for bn in benches}
    rng = np.random.default_rng(SEED)
    bs = []
    for _ in range(2000):
        pick = rng.integers(0, len(benches), len(benches))
        ds = [d for p in pick for d in by[benches[p]]]
        bs.append(float(np.mean(ds)))
    return {"n_pairs": len(pairs), "n_cross": len(cross), "mean": float(np.mean([d for _, d in pairs])),
            "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5))}


# =========================================================================== data

def answer_keys(run_row: Mapping, recs: Sequence[dict], task_obj, sigs: Mapping | None) -> dict[tuple, tuple]:
    """(item_id, unit) -> (answer key or None, correct) of a VN run. Code: behaviour signature; field tasks: the unit's value;
    trajectories (bfcl_mt): no key (answers are never identical)."""
    out = {}
    task = run_row["variant"]
    for r in recs:
        if run_row["unit"] != "item":
            rec = {"item_id": r["item_id"], "answer": r["answer"], "gold": r["gold"], "extra": r["extra"]}
            for u in task_obj.units(rec):
                out[(u["item_id"], str(u["unit"]))] = (None if u["answer"] is None else str(u["answer"]), bool(u["correct"]))
            continue
        ans = r["answer"]
        if task == "bfcl_mt":
            key = None
        elif task in ("humanevalplus", "mbppplus") and ans is not None:
            key = ST.code_sig(sigs[task], r["item_id"], ans) or "TXT:" + str(ans)
        else:
            key = None if ans is None else str(ans)
        out[(r["item_id"], "")] = (key, bool(r["correct"]))
    return out


def build(verbose: bool = True) -> dict[str, Any]:
    from tasks import get_task
    rows = E.load_run_rows()
    keep_m = {VN, SELF, XJ, *[JA.jkey(j) for j in JUDGE_BY_MODELS]}
    full = drop_superseded([r for r in rows if not r["label_subsampled"] and r["n_requested"] >= 100])
    sel = [r for r in pick_runs(full, n_cap=M.N_CAP)
           if r["variant"] in M.ROW_OF and r["model"] in M.MODEL_FULL.values() and r["method"] in keep_m]
    units = E.load_units(sel)
    vn_runs = [r for r in sel if r["method"] == VN]
    recs_vn = V.load_records(vn_runs)
    sigs = {t: ST.exec_signatures(ST.read_jsonl_tolerant(p)) for t, p in ST.EXEC_CACHES.items()}
    by: dict[tuple[str, str], dict[str, dict]] = {}
    for r in sel:
        by.setdefault((r["variant"], DIAG[r["model"]]), {})[r["method"]] = r
    tasks: dict[str, Any] = {}
    ans: dict[tuple[str, str], dict] = {}
    for (t, mdl), runs in by.items():
        if VN in runs:
            r = runs[VN]
            task_obj = tasks.setdefault(r["task"], get_task(r["task"])) if r["unit"] != "item" else None
            ans[(t, mdl)] = answer_keys(r, recs_vn[r["run_id"]], task_obj, sigs)
    recs: list[dict] = []
    ds_recs: list[dict] = []
    for (t, mdl), runs in sorted(by.items(), key=lambda kv: (M.TASK_ORDER.index(kv[0][0]), M.MODEL_ORDER.index(kv[0][1]))):
        if SELF not in runs:
            continue
        nval = {m: sum(not math.isnan(u[2]) for u in units[r["run_id"]]) for m, r in runs.items()}
        top = max(nval.values())
        ok = {m: r for m, r in runs.items() if nval[m] >= 0.8 * top}
        if SELF not in ok:
            continue
        a = mdl
        acc_a = float(np.mean([u[3] for u in units[ok[SELF]["run_id"]]]))
        judges = [(a, SELF)] + [(SHORT_MODEL[j], JA.jkey(j)) for j in JUDGE_BY_MODELS if JA.jkey(j) in ok] + ([("DeepSeek-V3.2", XJ)] if XJ in ok else [])
        self_u = units[ok[SELF]["run_id"]]
        for j, m in judges:
            us = units[ok[m]["run_id"]]
            p = np.array([u[2] for u in us], float)
            y = np.array([u[3] for u in us], bool)
            pts = V.analyse_lite({"self": self_u, "judge": us}, 1, 2)["points"]
            rel = "deepseek" if j == "DeepSeek-V3.2" else relation(j, a)
            jacc = None
            if j in RANK:
                jr = by.get((t, j), {})
                jacc = float(np.mean([u[3] for u in units[jr[SELF]["run_id"]]])) if SELF in jr else None
            v = verifier_stats(p, y)
            bt = best_threshold_gain(p, y)
            ag = pair_agreement(ans.get((t, a), {}), ans.get((t, j), {})) if j in RANK and j != a else \
                ({"agree": 1.0, "both_wrong_given_wrong": 1.0, "same_error": 1.0, "n_keys": 0} if j == a else
                 {"agree": math.nan, "both_wrong_given_wrong": math.nan, "same_error": math.nan, "n_keys": 0})
            if t == "bfcl_mt":
                ag = {**ag, "agree": math.nan, "same_error": math.nan}
            n_wrong = int((~y).sum())
            rec = {"judge": j, "answerer": a, "task": t, "row": M.ROW_OF[t], "bench": JA.bench_of(t), "relation": rel,
                   "cross": int(rel in ("cross-family", "deepseek")), "self": int(rel == "self"),
                   "gap": (jacc - acc_a) if jacc is not None else math.nan, "answerer_acc": acc_a, "judge_acc": jacc if jacc is not None else math.nan,
                   "auroc": pts["auroc"]["judge"], "cov95": pts["cov95"]["judge"],
                   "self_auroc": pts["auroc"]["self"], "self_cov95": pts["cov95"]["self"],
                   "auroc_gain": (pts["auroc"]["judge"] - pts["auroc"]["self"]) if None not in (pts["auroc"]["judge"], pts["auroc"]["self"]) else math.nan,
                   "cov95_gain": (pts["cov95"]["judge"] - pts["cov95"]["self"]) if None not in (pts["cov95"]["judge"], pts["cov95"]["self"]) else math.nan,
                   "n_units": len(y), "n_wrong": n_wrong, "n_fp": int(round(v["fpr"] * n_wrong)) if n_wrong and not math.isnan(v["fpr"]) else 0,
                   "p_wrong_sum": float(np.nansum(p[~y])), "p_wrong_n": int(np.isfinite(p[~y]).sum()),
                   "vgain": v["gain"], "vgain_norm": v["gain_norm"], "headroom": v["headroom"], "accept_rate": v["accept_rate"],
                   "precision": v["precision"], "fpr": v["fpr"], "fnr": v["fnr"], "mean_p_wrong": v["mean_p_wrong"],
                   "vgain_best": bt["gain"], "thr_best": bt["thr"], **ag}
            recs.append(rec)
    if verbose:
        print(f"judge_robustness.build: {len(recs)} (judge, answerer, task) cells")
    return {"recs": recs}


# =========================================================================== report

def f3(x, nd=3, sign=False) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def reg_rows(name: str, r: Mapping | None) -> list[str]:
    if r is None:
        return [f"| {name} | (too few cells) | | | | |"]
    out = []
    for c, b, lo, hi, p in zip(r["cols"], r["beta"], r["lo"], r["hi"], r["p"]):
        out.append(f"| {name} | {c} | {b:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {p:.3f} | n={r['n']}, R2 {f3(r['r2'], 2)} |")
    return out


def coef(r: Mapping | None, term: str) -> str:
    if r is None or term not in r["cols"]:
        return "n/a"
    j = r["cols"].index(term)
    return f"{r['beta'][j]:+.3f} [{r['lo'][j]:+.3f}, {r['hi'][j]:+.3f}]"


def build_report(data: Mapping) -> tuple[str, list[dict]]:
    allr = data["recs"]
    nonself = [r for r in allr if r["relation"] in ("same-family", "cross-family") and not math.isnan(r["gap"])]
    withself = [r for r in allr if r["relation"] in ("self", "same-family", "cross-family") and not math.isnan(r["gap"])]
    for r in withself:
        if r["relation"] == "self":
            r["gap"] = 0.0
    csv_rows: list[dict] = []
    L: list[str] = []
    L.append("# Judge robustness: does 'strength, not independence' survive other metrics and controls?\n")
    L.append("Generated by `python -m analysis.judge_robustness` from the stored judge-ablation runs (`llm_judge` = self-judge, `llm_judge_by_<model>`, "
             "`llm_judge_x` = DeepSeek-V3.2; no API calls). Unit of analysis = one (judge, answerer, task) cell; a unit is an item (a field for SROIE/BC5CDR). "
             f"{len(nonself)} non-self cells with a strength gap, {sum(r['relation'] == 'self' for r in allr)} self-judge cells, "
             f"{sum(r['relation'] == 'deepseek' for r in allr)} DeepSeek cells. **Strength gap** = judge model's accuracy minus the answerer's accuracy on that task "
             "(their VN answers), as in `judge_ablation.md`. **cross** = judge from the other family (Llama vs Qwen). CIs: cluster bootstrap over benchmarks "
             f"(a benchmark and its A/B-flip twin are one cluster; {B_REG} resamples), 95% percentile; p two-sided from the bootstrap.\n")
    L.append("Reference result being stress-tested (`reports/judge_ablation.md`, outcome = AUROC gain over the answerer's self-judge): "
             "cross +0.001 [-0.015, +0.024], strength gap +0.382 [+0.235, +0.668], R2 0.29, 122 cells.\n")

    # ---- baseline reproduction
    base = boot_regression(nonself, "auroc_gain", ["cross", "gap"])
    L.append("## 0. Reproduction of the reference regression\n")
    L.append("| model | term | coefficient | 95% CI | p | fit |\n|---|---|---|---|---|---|")
    L += reg_rows("AUROC gain ~ cross + strength gap", base)
    L.append("")

    # ---- B1
    L.append("## B1. Lu et al.'s verifier gain on our judge-ablation data\n")
    L.append("**Verifier gain** = precision of the answers the judge accepts (p_correct >= 50) minus the solver's accuracy on the same units (Lu et al. Eq. 1: the "
             "accuracy that rejection sampling would reach). **Headroom cap**: gain <= 1 - solver accuracy, so strong solvers cannot gain much whoever the judge is; "
             "'normalised gain' = gain / (1 - accuracy). FPR = accepted among wrong answers, FNR = rejected among correct ones. Means over cells (unweighted).\n")
    L.append("| Judge relation | Cells | Solver acc. | Headroom | Accept rate | Precision | **Verifier gain** | Normalised gain | FPR | FNR | Mean p_correct on wrong | Gain at best threshold (in-sample) |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for rel in ("self", "same-family", "cross-family", "deepseek"):
        rs = [r for r in allr if r["relation"] == rel]
        if not rs:
            continue
        mean = lambda k: float(np.nanmean([r[k] for r in rs]))   # noqa: E731
        L.append(f"| {rel if rel != 'deepseek' else 'DeepSeek-V3.2 (stronger than all)'} | {len(rs)} | {mean('answerer_acc'):.3f} | {mean('headroom'):.3f} | {mean('accept_rate'):.3f} | "
                 f"{mean('precision'):.3f} | {mean('vgain'):+.3f} | {mean('vgain_norm'):+.3f} | {mean('fpr'):.3f} | {mean('fnr'):.3f} | {mean('mean_p_wrong'):.3f} | {mean('vgain_best'):+.3f} |")
        csv_rows.append({"analysis": "B1_descriptive", "group": rel, "n_cells": len(rs), **{k: round(mean(k), 5) for k in ("answerer_acc", "headroom", "accept_rate", "precision", "vgain", "vgain_norm", "fpr", "fnr", "mean_p_wrong", "vgain_best")}})
    L.append("")
    regs = {}
    specs = [("verifier gain ~ cross", "vgain", ["cross"], nonself), ("verifier gain ~ strength gap", "vgain", ["gap"], nonself),
             ("verifier gain ~ cross + strength gap", "vgain", ["cross", "gap"], nonself),
             ("verifier gain ~ cross + strength gap + headroom", "vgain", ["cross", "gap", "headroom"], nonself),
             ("normalised gain ~ cross + strength gap", "vgain_norm", ["cross", "gap"], nonself),
             ("verifier gain ~ cross + strength gap, with self-judge cells (gap 0)", "vgain", ["cross", "gap"], withself),
             ("verifier gain ~ self + cross + strength gap (self cells included)", "vgain", ["self", "cross", "gap"], withself),
             ("verifier gain at best threshold ~ cross + strength gap", "vgain_best", ["cross", "gap"], nonself)]
    L.append("Regression of the per-cell verifier gain (rows: judge != answerer, unless stated):\n")
    L.append("| model | term | coefficient | 95% CI | p | fit |\n|---|---|---|---|---|---|")
    for i, (name, yk, cols, rs) in enumerate(specs):
        r = boot_regression(rs, yk, cols, seed=SEED + i)
        regs[name] = r
        L += reg_rows(name, r)
        if r:
            for c, bb, lo, hi, p in zip(r["cols"], r["beta"], r["lo"], r["hi"], r["p"]):
                csv_rows.append({"analysis": "B1_regression", "model": name, "term": c, "coef": round(float(bb), 5), "lo": round(float(lo), 5), "hi": round(float(hi), 5), "p": round(p, 4), "n": r["n"]})
    L.append("")
    g = regs["verifier gain ~ cross + strength gap"]
    if g:
        sf = regs["verifier gain ~ self + cross + strength gap (self cells included)"]
        L.append(f"**Reading.** Under Lu et al.'s metric the cross-family coefficient is {coef(g, 'cross')} and the strength-gap coefficient is {coef(g, 'gap')} "
                 f"(R2 {g['r2']:.2f}, {g['n']} cells). Cross-family alone, without the gap control: {coef(regs['verifier gain ~ cross'], 'cross')}. "
                 "With the headroom control: " + coef(regs["verifier gain ~ cross + strength gap + headroom"], "cross") + ". "
                 f"Where Lu et al.'s ordering partly shows up is SELF versus others: with self-judge cells included (gap 0) the self indicator is {coef(sf, 'self')} at a fixed (linear) gap, i.e. a model verifies its own "
                 "answers worse than another model of equal strength would (their 'self < intra <= cross' ordering is visible in the descriptive means above; see B2 for why this depends on the linear-gap specification), "
                 "while same-family vs cross-family is not separated.\n")

    # ---- B2
    L.append("## B2. Self-preference: false-positive rate and p_correct on wrong answers, at matched strength gap\n")
    L.append("Lu et al.'s mechanism predicts that self and same-family judges accept more wrong answers (higher FPR). Pooled over units (a cell contributes in proportion to "
             "its number of wrong answers); strata of the strength gap (judge minus answerer accuracy) hold strength roughly fixed; self-judge cells have gap 0 by construction, "
             "so they sit in the 'similar' stratum. 95% CI: cluster bootstrap over benchmarks. 'n' = cells / wrong units.\n")
    L.append("| Strength-gap stratum | Judge relation | Cells | Wrong units | **FPR** (p_correct >= 50 on wrong) [CI] | **Mean p_correct on wrong** [CI] |")
    L.append("|---|---|---|---|---|---|")
    pool = [r for r in withself if r["n_wrong"] > 0]
    for si in range(3):
        for rel in ("self", "same-family", "cross-family"):
            rs = [r for r in pool if r["relation"] == rel and gap_stratum(r["gap"]) == si]
            if not rs:
                continue
            fp = boot_rate(rs, "n_fp", "n_wrong", seed=SEED + si)
            pw = boot_rate(rs, "p_wrong_sum", "p_wrong_n", seed=SEED + 10 + si)
            L.append(f"| {GAP_NAME[si]} | {rel} | {len(rs)} | {sum(r['n_wrong'] for r in rs)} | {fp[0]:.3f} [{fp[1]:.3f}, {fp[2]:.3f}] | {pw[0]:.3f} [{pw[1]:.3f}, {pw[2]:.3f}] |")
            csv_rows.append({"analysis": "B2_self_preference", "group": f"{GAP_NAME[si]} | {rel}", "n_cells": len(rs), "n_wrong": sum(r["n_wrong"] for r in rs),
                             "fpr": round(fp[0], 5), "fpr_lo": round(fp[1], 5), "fpr_hi": round(fp[2], 5), "mean_p_wrong": round(pw[0], 5), "mean_p_wrong_lo": round(pw[1], 5), "mean_p_wrong_hi": round(pw[2], 5)})
    L.append("")
    L.append("Regression of the per-cell FPR / mean p_correct on wrong answers on relation dummies and the strength gap (self-judge cells included; reference = cross-family):\n")
    for r in pool:
        r["is_same"] = int(r["relation"] == "same-family")
    L.append("| model | term | coefficient | 95% CI | p | fit |\n|---|---|---|---|---|---|")
    sp = {}
    for i, (name, yk) in enumerate((("FPR", "fpr"), ("mean p_correct on wrong", "mean_p_wrong"))):
        r = boot_regression(pool, yk, ["self", "is_same", "gap"], seed=SEED + 40 + i)
        sp[yk] = r
        L += reg_rows(f"{name} ~ self + same-family + gap", r)
        if r:
            for c, bb, lo, hi, p in zip(r["cols"], r["beta"], r["lo"], r["hi"], r["p"]):
                csv_rows.append({"analysis": "B2_regression", "model": f"{name} ~ self + same-family + gap", "term": c, "coef": round(float(bb), 5), "lo": round(float(lo), 5), "hi": round(float(hi), 5), "p": round(p, 4), "n": r["n"]})
    L.append("")
    sim = {rel: [r for r in pool if r["relation"] == rel and gap_stratum(r["gap"]) == 1] for rel in ("self", "same-family", "cross-family")}
    strat = {}
    L.append("**Matched-gap contrasts in the 'similar strength' stratum** (pooled over wrong units; difference of rates, cluster bootstrap over benchmarks):\n")
    L.append("| Contrast | FPR difference [95% CI] | Mean p_correct on wrong, difference [95% CI] |\n|---|---|---|")
    for nm, a, b in (("self - cross-family", "self", "cross-family"), ("self - same-family", "self", "same-family"), ("same-family - cross-family", "same-family", "cross-family")):
        if sim[a] and sim[b]:
            d1 = boot_rate_diff(sim[a], sim[b], "n_fp", "n_wrong", seed=SEED + 300)
            d2 = boot_rate_diff(sim[a], sim[b], "p_wrong_sum", "p_wrong_n", seed=SEED + 301)
            strat[nm] = (d1, d2)
            L.append(f"| {nm} | {d1[0]:+.3f} [{d1[1]:+.3f}, {d1[2]:+.3f}] | {d2[0]:+.3f} [{d2[1]:+.3f}, {d2[2]:+.3f}] |")
            csv_rows.append({"analysis": "B2_matched_gap", "model": nm, "coef": round(d1[0], 5), "lo": round(d1[1], 5), "hi": round(d1[2], 5), "n": len(sim[a]) + len(sim[b])})
    L.append("")
    rs_ = sp.get("fpr")
    if rs_:
        sc = strat.get("self - cross-family")
        L.append(f"**Reading.** Regression (cells weighted equally, gap entered linearly): at fixed gap a self-judge's FPR is {coef(rs_, 'self')} above a cross-family judge's, a same-family judge's {coef(rs_, 'is_same')} "
                 "(positive = more false accepts = self-preference); the strength gap itself: " + coef(rs_, "gap") + ". "
                 + (f"The stratified comparison, which does not assume a linear gap effect, gives self minus cross-family {sc[0][0]:+.3f} [{sc[0][1]:+.3f}, {sc[0][2]:+.3f}] "
                    f"and same-family minus cross-family {strat['same-family - cross-family'][0][0]:+.3f} [{strat['same-family - cross-family'][0][1]:+.3f}, {strat['same-family - cross-family'][0][2]:+.3f}]. " if sc and "same-family - cross-family" in strat else "")
                 + "FPR falls steeply with judge strength (about 0.8 for similar or weaker judges, about 0.4-0.5 for stronger ones), so a linear gap term can leak curvature into the self dummy; "
                   "the stratified contrast is the cleaner test of self-preference, and the regression coefficient should be read as an upper bound.\n")

    # ---- B3
    L.append("## B3. Agreement between judge and answerer as a similarity covariate\n")
    L.append("For each (judge model, answerer, task): **agree** = share of units where the judge model's own VN answer equals the answerer's (labels; code: same behaviour signature; "
             "field tasks: same field value; not defined for bfcl_mt); **error overlap** = P(judge model wrong | answerer wrong); **same error** = P(identical answer and both wrong | answerer wrong). "
             "Computed from the two models' stored VN answers on the same items. This is a task-level, direct version of Lu et al.'s similarity score.\n")
    cov_specs = [("AUROC gain ~ cross + gap + agree", "auroc_gain", ["cross", "gap", "agree"]),
                 ("AUROC gain ~ cross + gap + error overlap", "auroc_gain", ["cross", "gap", "both_wrong_given_wrong"]),
                 ("AUROC gain ~ cross + gap + same error", "auroc_gain", ["cross", "gap", "same_error"]),
                 ("AUROC gain ~ agree", "auroc_gain", ["agree"]),
                 ("verifier gain ~ cross + gap + agree", "vgain", ["cross", "gap", "agree"]),
                 ("verifier gain ~ cross + gap + error overlap", "vgain", ["cross", "gap", "both_wrong_given_wrong"]),
                 ("verifier gain ~ agree", "vgain", ["agree"]),
                 ("FPR ~ gap + agree (non-self)", "fpr", ["gap", "agree"])]
    L.append("| model | term | coefficient | 95% CI | p | fit |\n|---|---|---|---|---|---|")
    covs = {}
    for i, (name, yk, cols) in enumerate(cov_specs):
        r = boot_regression(nonself, yk, cols, seed=SEED + 60 + i)
        covs[name] = r
        L += reg_rows(name, r)
        if r:
            for c, bb, lo, hi, p in zip(r["cols"], r["beta"], r["lo"], r["hi"], r["p"]):
                csv_rows.append({"analysis": "B3_regression", "model": name, "term": c, "coef": round(float(bb), 5), "lo": round(float(lo), 5), "hi": round(float(hi), 5), "p": round(p, 4), "n": r["n"]})
    L.append("")
    for rel in ("same-family", "cross-family"):
        rs = [r for r in nonself if r["relation"] == rel]
        if rs:
            L.append(f"- {rel}: mean agree {np.nanmean([r['agree'] for r in rs]):.3f}, error overlap {np.nanmean([r['both_wrong_given_wrong'] for r in rs]):.3f}, same error {np.nanmean([r['same_error'] for r in rs]):.3f} ({len(rs)} cells).")
    L.append("")
    a1 = covs["AUROC gain ~ cross + gap + agree"]
    if a1:
        L.append(f"**Reading.** With the strength gap and agreement in the model, cross is {coef(a1, 'cross')}, the gap {coef(a1, 'gap')}, and agreement {coef(a1, 'agree')}. "
                 "If agreement carries Lu et al.'s similarity effect, it should be negative and the gap coefficient should shrink; compare with section 0.\n")

    # ---- B4
    L.append("## B4. Equivalence (TOST), matched-gap strata, leave-one-out\n")
    L.append(f"**TOST on the cross-family coefficient** (AUROC gain ~ cross + gap): equivalence bound +-{TOL} AUROC. Two one-sided tests from the cluster-bootstrap distribution: "
             "p_TOST = max(P(coef <= -bound), P(coef >= +bound)); the family effect is 'ruled out beyond the bound' if p_TOST < 0.05 (equivalently the 90% interval lies inside the bound).\n")
    L.append("| Outcome | Specification | cross coefficient | 90% interval | p_TOST | Equivalent within +-0.03? |\n|---|---|---|---|---|---|")
    eq_rows = []
    for yk, yn in (("auroc_gain", "AUROC gain"), ("cov95_gain", "coverage@95 gain"), ("vgain", "verifier gain")):
        for name, cols, rs in (("cross + gap", ["cross", "gap"], nonself), ("cross + gap + agree", ["cross", "gap", "agree"], nonself)):
            r = boot_regression(rs, yk, cols, seed=SEED + 80 + len(eq_rows))
            if not r:
                continue
            t = tost(r["draws"][:, 1], r["beta"][1])
            eq_rows.append((yk, name, t))
            L.append(f"| {yn} | {name} | {t['beta']:+.3f} | [{t['lo90']:+.3f}, {t['hi90']:+.3f}] | {t['p_tost']:.3f} | {'yes' if t['equivalent'] else 'no'} |")
            csv_rows.append({"analysis": "B4_tost", "model": f"{yn} ~ {name}", "term": "cross", "coef": round(t["beta"], 5), "lo": round(t["lo90"], 5), "hi": round(t["hi90"], 5), "p": round(t["p_tost"], 4), "n": r["n"], "equivalent": int(t["equivalent"])})
    L.append("")
    L.append("**Matched-gap strata** (non-self cells; mean outcome by stratum of the strength gap and family; cells = judge, answerer, task). Common support: the gap range of each family is shown.\n")
    L.append("| Stratum | Outcome | Same-family: mean (cells) | Cross-family: mean (cells) | Cross - same |")
    L.append("|---|---|---|---|---|")
    for si in range(3):
        for yk, yn in (("auroc_gain", "AUROC gain"), ("vgain", "verifier gain"), ("cov95_gain", "cov@95 gain")):
            a = [r[yk] for r in nonself if r["relation"] == "same-family" and gap_stratum(r["gap"]) == si and not math.isnan(r[yk])]
            c = [r[yk] for r in nonself if r["relation"] == "cross-family" and gap_stratum(r["gap"]) == si and not math.isnan(r[yk])]
            d = (np.mean(c) - np.mean(a)) if a and c else math.nan
            L.append(f"| {GAP_NAME[si]} | {yn} | {f3(np.mean(a) if a else math.nan, 3, True)} ({len(a)}) | {f3(np.mean(c) if c else math.nan, 3, True)} ({len(c)}) | {f3(d, 3, True)} |")
    sup = {fam: (min(r["gap"] for r in nonself if r["relation"] == fam), max(r["gap"] for r in nonself if r["relation"] == fam)) for fam in ("same-family", "cross-family")}
    L.append(f"\nGap range (common support): same-family {sup['same-family'][0]:+.2f} to {sup['same-family'][1]:+.2f}; cross-family {sup['cross-family'][0]:+.2f} to {sup['cross-family'][1]:+.2f}. "
             "Same-family pairs are 8B/70B and 30B/235B, so their gaps are large by construction (the model-size pairs are far apart); cross-family pairs cover the whole range.\n")
    L.append("**Nearest-neighbour matching on the gap** (each cross-family cell matched, with replacement, to the same-family cell with the closest gap within 0.05):\n")
    L.append("| Outcome | Matched pairs / cross cells | Mean cross - same [95% CI over benchmarks] |\n|---|---|---|")
    for yk, yn in (("auroc_gain", "AUROC gain"), ("vgain", "verifier gain"), ("cov95_gain", "cov@95 gain")):
        m = nn_match(nonself, yk)
        L.append(f"| {yn} | {m['n_pairs']} / {m['n_cross']} | {f3(m['mean'], 3, True)} [{f3(m['lo'], 3, True)}, {f3(m['hi'], 3, True)}] |")
        csv_rows.append({"analysis": "B4_matching", "model": yn, "n": m["n_pairs"], "coef": None if math.isnan(m["mean"]) else round(m["mean"], 5), "lo": None if math.isnan(m["lo"]) else round(m["lo"], 5), "hi": None if math.isnan(m["hi"]) else round(m["hi"], 5)})
    L.append("")
    L.append("**Leave-one-model-out** (drop every cell in which the model is the judge or the answerer) and **leave-one-benchmark-out**; cross coefficient in `outcome ~ cross + gap`:\n")
    L.append("| Dropped | Cells | AUROC gain: cross [CI] | Verifier gain: cross [CI] | Coverage@95 gain: cross [CI] | AUROC gain: gap |\n|---|---|---|---|---|---|")
    drops = [(m, [r for r in nonself if r["judge"] != m and r["answerer"] != m]) for m in M.MODEL_ORDER]
    drops += [(f"benchmark {bn}", [r for r in nonself if r["bench"] != bn]) for bn in sorted({r["bench"] for r in nonself}, key=lambda x: M.TASK_ORDER.index(x) if x in M.TASK_ORDER else 99)]
    for i, (nm, rs) in enumerate(drops):
        cells_md = []
        gap_md = "n/a"
        for yk in ("auroc_gain", "vgain", "cov95_gain"):
            r = boot_regression(rs, yk, ["cross", "gap"], b=1500, seed=SEED + 200 + i)
            cells_md.append(coef(r, "cross"))
            if yk == "auroc_gain":
                gap_md = coef(r, "gap")
            if r:
                csv_rows.append({"analysis": "B4_leave_one_out", "model": f"{yk} ~ cross + gap | drop {nm}", "term": "cross", "coef": round(float(r["beta"][1]), 5), "lo": round(float(r["lo"][1]), 5), "hi": round(float(r["hi"][1]), 5), "p": round(r["p"][1], 4), "n": r["n"]})
        L.append(f"| {nm} | {len(rs)} | " + " | ".join(cells_md) + f" | {gap_md} |")
    L.append("")

    # ---- B5
    L.append("## B5. Coverage@95 as the outcome\n")
    L.append("Outcome = judge's coverage@95%-precision minus the answerer's self-judge's, per cell (same cells, same items). Coverage is often 0 (95% precision unreachable), so it is a coarse outcome.\n")
    L.append("| model | term | coefficient | 95% CI | p | fit |\n|---|---|---|---|---|---|")
    c95 = {}
    for i, (name, cols) in enumerate((("coverage@95 gain ~ cross", ["cross"]), ("coverage@95 gain ~ strength gap", ["gap"]), ("coverage@95 gain ~ cross + strength gap", ["cross", "gap"]))):
        r = boot_regression(nonself, "cov95_gain", cols, seed=SEED + 120 + i)
        c95[name] = r
        L += reg_rows(name, r)
        if r:
            for c, bb, lo, hi, p in zip(r["cols"], r["beta"], r["lo"], r["hi"], r["p"]):
                csv_rows.append({"analysis": "B5_regression", "model": name, "term": c, "coef": round(float(bb), 5), "lo": round(float(lo), 5), "hi": round(float(hi), 5), "p": round(p, 4), "n": r["n"]})
    L.append("")

    # ---- verdict
    L.append("## Verdict\n")
    gA, gV, gC = base, g, c95["coverage@95 gain ~ cross + strength gap"]
    tA = next((t for yk, n, t in eq_rows if yk == "auroc_gain" and n == "cross + gap"), None)
    tV = next((t for yk, n, t in eq_rows if yk == "vgain" and n == "cross + gap"), None)
    tC = next((t for yk, n, t in eq_rows if yk == "cov95_gain" and n == "cross + gap"), None)
    def sig_(r, j):
        return r is not None and (r["lo"][j] > 0 or r["hi"][j] < 0)
    L.append("- **AUROC gain** (reference outcome): cross " + coef(gA, "cross") + ", gap " + coef(gA, "gap") + (f"; TOST p = {tA['p_tost']:.3f} ({'equivalent within +-0.03' if tA['equivalent'] else 'not shown equivalent within +-0.03'})." if tA else "."))
    L.append("- **Verifier gain** (Lu et al.'s metric): cross " + coef(gV, "cross") + ", gap " + coef(gV, "gap") + (f"; TOST p = {tV['p_tost']:.3f} ({'equivalent within +-0.03' if tV['equivalent'] else 'not shown equivalent within +-0.03'})." if tV else "."))
    L.append("- **Coverage@95 gain**: cross " + coef(gC, "cross") + ", gap " + coef(gC, "gap") + (f"; TOST p = {tC['p_tost']:.3f} ({'equivalent within +-0.03' if tC['equivalent'] else 'not shown equivalent within +-0.03'})." if tC else "."))
    survive = [name for name, r in (("AUROC", gA), ("verifier gain", gV), ("coverage@95", gC)) if r and not sig_(r, 1) and sig_(r, 2)]
    L.append("")
    L.append("")
    L.append("Strength-not-independence (gap clearly positive, cross not distinguishable from 0 at fixed gap) holds for: " + (", ".join(survive) if survive else "none of the three outcomes")
             + ". A CI that includes 0 is not evidence of no effect unless TOST rejects: it does for AUROC gain and verifier gain (bound +-0.03), not for coverage@95 (too coarse an outcome to exclude +-0.03).")
    lomo = [(nm, r) for nm, rs in drops[:4] for r in [boot_regression(rs, "vgain", ["cross", "gap"], b=1500, seed=SEED + 400)] if r]
    lomo_a = [(nm, r) for nm, rs in drops[:4] for r in [boot_regression(rs, "auroc_gain", ["cross", "gap"], b=1500, seed=SEED + 401)] if r]
    if lomo and lomo_a:
        va = [float(r["beta"][1]) for _, r in lomo]
        aa = [float(r["beta"][1]) for _, r in lomo_a]
        sv = [(nm, float(r["beta"][1])) for nm, r in lomo if r["lo"][1] > 0 or r["hi"][1] < 0]
        sa = [nm for nm, r in lomo_a if r["lo"][1] > 0 or r["hi"][1] < 0]
        signs = {x[1] > 0 for x in sv}
        L.append(f"- **Fragility (leave-one-model-out).** The cross coefficient on AUROC gain ranges {min(aa):+.3f} to {max(aa):+.3f} across the four leave-one-model-out fits (CI excludes 0 when dropping: {', '.join(sa) if sa else 'no model'}); "
                 f"on verifier gain it ranges {min(va):+.3f} to {max(va):+.3f} and its CI excludes 0 when dropping {', '.join(f'{nm} ({b:+.3f})' for nm, b in sv) if sv else 'no model'}"
                 f"{' (opposite signs for different models)' if len(signs) > 1 else ''}. With two families and four models, 'family' is inseparable from which particular models are in the sample; "
                 "the pooled near-zero coefficient can be an average of model-specific effects that do not cancel once one model is removed. The TOST result therefore holds for this model set, not for 'family' in general.")
    nn = nn_match(nonself, "auroc_gain")
    L.append(f"- **Matching on the gap.** Nearest-neighbour matching gives cross minus same-family {nn['mean']:+.3f} [{nn['lo']:+.3f}, {nn['hi']:+.3f}] on AUROC gain ({nn['n_pairs']} matched pairs): if anything the cross-family judge is slightly worse at equal strength, "
             "the opposite of an independence advantage (it also shows the linear-gap regression is only an approximation).")
    sc_ = strat.get("self - cross-family")
    sf_ = regs["verifier gain ~ self + cross + strength gap (self cells included)"]
    fp_ = sp.get("fpr")
    L.append("- **Self-preference.** " + (f"At similar strength the false-positive rate of a self-judge minus a cross-family judge is {sc_[0][0]:+.3f} [{sc_[0][1]:+.3f}, {sc_[0][2]:+.3f}] (stratified), "
                                          f"{coef(fp_, 'self')} in the regression with a linear gap term; " if sc_ and fp_ else "")
             + (f"the verifier-gain deficit of self-judging at a fixed gap is {coef(sf_, 'self')}. " if sf_ else "")
             + "The regression-based self coefficients are significant but depend on entering the strength gap linearly (FPR falls in a step, not a line); the stratified contrast at similar strength, which does not, "
               "cannot distinguish self from other judges. So self-preference is suggested but not established here, and no same-family effect is visible (same-family minus cross-family above).\n")
    L.append("## Caveats\n")
    L.append("- 4 models from 2 families: 'family' is confounded with the particular models; same-family pairs have large gaps (8B/70B, 30B/235B), so the cross coefficient rests on cross-family cells that overlap them only partly (see the common-support range).")
    L.append("- The strength gap is measured on the task from the VN answers (noisy at n <= 200 per cell), which attenuates its coefficient and can leave residual confounding for cross.")
    L.append("- Verifier gain is defined at one binary operating point and is capped by headroom; cells where nothing is accepted have no gain and drop out of those regressions.")
    L.append("- Non-reasoning answerers; no math tasks; Lu et al. use a different judge prompt (binary verdict after CoT), so this is the same question asked of our graded p_correct, not a replication.")
    return "\n".join(L) + "\n", csv_rows


def main() -> None:
    from analysis import serving_probe as SP
    with results_lock():
        data = build()
        text, rows = build_report(data)
        text += "\n" + SP.sections_md()
        (PAPER_DIR / "judge_robustness.md").write_text(text, encoding="utf-8")
        M.write_csv(PAPER_DIR / "judge_robustness.csv", rows)
    print("wrote reports/judge_robustness.md, judge_robustness.csv")


if __name__ == "__main__":
    main()
