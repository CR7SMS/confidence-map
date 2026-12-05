"""Stacking controls from the fidelity audit: an unfitted rank-mean and a nested-CV lambda (no API calls).

    python -m analysis.stacking_controls [--b 4000]

analysis/stacking.py fits an L2 logistic regression (lambda = 1, fixed) on within-cell percentile-rank features and
compares it with "best single" / "best expensive", both picked in-sample. The audit asks for two controls:

1. RANK-MEAN (no fit): the plain mean of the tier's percentile-rank features (the answer-length feature `len` is not a
   confidence signal and is left out; binary agreement flags are kept as 0/1). Separates "learning" from "pooling".
2. NESTED LAMBDA: lambda picked from {0.01, 0.1, 1, 10, 100} by inner 5-fold CV (grouped by item, log-loss) inside every
   training set (within-cell folds, leave-one-task-out, leave-one-model-out), instead of the fixed lambda = 1.

Everything else is the stacking module's own code (same cells, same features, same item-disjoint evaluation schemes;
code agreement now uses the filled behaviour signatures of analysis/code_signatures.py). kNN history tiers are not
rebuilt. Per (scheme, tier) the cells are pooled with the map's cell-resampling bootstrap
(analysis/map_pool) and the controls are compared with the fixed-lambda stack and with best single.

Writes reports/stacking_controls.md and reports/stacking_controls.csv (stacking.md / stacking.csv are untouched).
"""

from __future__ import annotations

import argparse
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from analysis import map_pool as PL
from analysis import stacking as ST
from analysis import uncertainty as U
from analysis import variants as V
from analysis._lock import results_lock

PAPER_DIR = ST.PAPER_DIR
LAMBDAS = (0.01, 0.1, 1.0, 10.0, 100.0)
INNER_K = 5
TIERS_USED = ["T0", "T1-xmodel", "T1-xjudge", "T1-ptrue", "T2", "T3"]
SCHEME_NAME = ST.SCHEME_LABEL
METHODS = ["best_single", "best_expensive", "lr_fixed", "lr_nested", "rank_mean"]
NAME = {"best_single": "Best single (in-sample pick per cell)", "best_expensive": "Best expensive (in-sample pick)",
        "lr_fixed": "Stack, lambda = 1 (current)", "lr_nested": "Stack, nested-CV lambda", "rank_mean": "Rank-mean (no fit)"}
B_POOL = PL.POOL_B


# =========================================================================== controls (pure numpy)

def logloss(p: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def pick_lambda(X: np.ndarray, y: np.ndarray, groups: Sequence, seed: int = 0, lambdas: Sequence[float] = LAMBDAS,
                k: int = INNER_K) -> float:
    """Lambda with the lowest inner-CV log-loss (folds grouped by `groups`); 1.0 when a training set has one class."""
    y = np.asarray(y, float)
    if y.size < 2 * k or y.min() == y.max():
        return 1.0
    fold = ST.item_folds([str(g) for g in groups], k, seed + 17)
    fa = np.array([fold[str(g)] for g in groups])
    best, best_ll = 1.0, math.inf
    for lam in lambdas:
        p = np.zeros(y.size)
        for j in range(k):
            te = fa == j
            if not te.any() or (~te).sum() < 2:
                continue
            p[te] = ST.predict_logreg(ST.fit_logreg(X[~te], y[~te], lam), X[te])
        ll = logloss(p, y)
        if ll < best_ll - 1e-12:
            best, best_ll = lam, ll
    return best


def stack_within_nested(cell, feats: list[str], seed: int = ST.SEED) -> tuple[list[float | None], list[float]]:
    X = ST.design(cell, feats)
    sc = np.asarray(cell.scorable, bool)
    y = cell.y[sc].astype(float)
    items = np.asarray(cell.items)[sc]
    fold = ST.item_folds(items, ST.K_FOLDS, seed)
    fa = np.array([fold[i] for i in items])
    p, lams = np.zeros(len(y)), []
    for k in range(ST.K_FOLDS):
        te = fa == k
        if not te.any():
            continue
        lam = pick_lambda(X[~te], y[~te], items[~te], seed)
        lams.append(lam)
        p[te] = ST.predict_logreg(ST.fit_logreg(X[~te], y[~te], lam), X[te])
    return ST._full(cell, p), lams


def stack_transfer_nested(train: list, test, feats: list[str], seed: int = ST.SEED, item_disjoint: bool = False
                          ) -> tuple[list[float | None], list[float]]:
    if not train:
        return [None] * len(test.correct), []
    Xt = ST.design(test, feats)
    sct = np.asarray(test.scorable, bool)
    Xs = [ST.design(c, feats) for c in train]
    ys = [c.y[np.asarray(c.scorable, bool)].astype(float) for c in train]
    its = [np.asarray(c.items)[np.asarray(c.scorable, bool)] for c in train]
    X, y = np.vstack(Xs), np.concatenate(ys)
    I = np.concatenate(its)
    groups = np.concatenate([[f"{ci}:{i}" for i in it] for ci, it in enumerate(its)])
    if not item_disjoint:
        lam = pick_lambda(X, y, groups, seed)
        return ST._full(test, ST.predict_logreg(ST.fit_logreg(X, y, lam), Xt)), [lam]
    titems = np.asarray(test.items)[sct]
    fold = ST.item_folds(titems, ST.K_FOLDS, seed)
    fa = np.array([fold[i] for i in titems])
    p, lams = np.zeros(len(titems)), []
    for k in range(ST.K_FOLDS):
        te = fa == k
        if not te.any():
            continue
        keep = np.array([fold.get(i, -1) != k for i in I])
        lam = pick_lambda(X[keep], y[keep], groups[keep], seed)
        lams.append(lam)
        p[te] = ST.predict_logreg(ST.fit_logreg(X[keep], y[keep], lam), Xt[te])
    return ST._full(test, p), lams


def rank_mean(cell, feats: list[str]) -> list[float | None]:
    """Unfitted pooling: mean of the tier's rank features (the length feature is not a confidence signal)."""
    use = [f for f in feats if f != "len"]
    X = ST.design(cell, use)
    return ST._full(cell, X.mean(1))


# =========================================================================== run

def to_units(cell, conf: Sequence[float | None]) -> list[tuple]:
    return [(str(it), "", math.nan if c is None else float(c), bool(y)) for it, c, y in zip(cell.items, conf, cell.correct)]


def run(cells: dict, tiers: Sequence[str] = TIERS_USED, b: int = U.B_DEFAULT, verbose: bool = True) -> dict[str, Any]:
    """-> {(scheme, tier): {"cells": [pseudo cells with points/draws], "lambdas": [...]}}"""
    out: dict[tuple[str, str], dict] = {}
    t0 = time.time()
    seed_i = 0
    for scheme in ST.SCHEMES:
        for tier in tiers:
            feats = ST.TIERS[tier][0]
            pcs, lams_all = [], []
            for (model, task), cell in sorted(cells.items(), key=lambda kv: (kv[0][1], kv[0][0])):
                if not ST.tier_applies(cell, tier):
                    continue
                if scheme == "within":
                    lr = ST.stack_within(cell, feats)
                    nest, lams = stack_within_nested(cell, feats)
                elif scheme == "loto":
                    fam = ST.FAMILY.get(task, task)
                    tr = [c for (m2, t2), c in cells.items() if m2 == model and ST.FAMILY.get(t2, t2) != fam and ST.tier_applies(c, tier)]
                    lr = ST.stack_transfer(tr, cell, feats)
                    nest, lams = stack_transfer_nested(tr, cell, feats)
                else:
                    tr = [c for (m2, t2), c in cells.items() if t2 == task and m2 != model and ST.tier_applies(c, tier)]
                    lr = ST.stack_transfer(tr, cell, feats, item_disjoint=True)
                    nest, lams = stack_transfer_nested(tr, cell, feats, item_disjoint=True)
                if all(c is None for c in lr):
                    continue
                be, bs = ST.best_of(cell, ST.EXPENSIVE), ST.best_of(cell, ST.SINGLE)
                units = {"lr_fixed": to_units(cell, lr), "lr_nested": to_units(cell, nest), "rank_mean": to_units(cell, rank_mean(cell, feats))}
                if bs:
                    units["best_single"] = to_units(cell, cell.conf(bs))
                if be:
                    units["best_expensive"] = to_units(cell, cell.conf(be))
                seed_i += 1
                res = V.analyse_lite(units, 1000 + seed_i, b)
                pcs.append({"task": task, "model": model, "cost": {}, "best_single": bs, "best_expensive": be, "n_err": cell.n_errors, **res})
                lams_all += lams
            out[(scheme, tier)] = {"cells": pcs, "lambdas": lams_all}
            if verbose:
                print(f"  {scheme}/{tier}: {len(pcs)} cells ({time.time() - t0:.0f}s)")
    return out


def pooled(pcs: list[dict], k: str, ref: str, seed: int) -> dict | None:
    if not pcs:
        return None
    P, D, Cst = PL.cell_arrays(pcs, k, METHODS)
    return PL.pooled_vs_reference(P, D, Cst, METHODS, None, seed=seed, run_min=0.0, tl=None, ref=ref)


def sig(s) -> str:
    return "*" if (not math.isnan(s["lo"]) and (s["lo"] > 0 or s["hi"] < 0)) else ""


def fmt(s) -> str:
    return "n/a" if s is None or math.isnan(s.get("d", math.nan)) else f"{s['d']:+.3f} [{s['lo']:+.3f}, {s['hi']:+.3f}]{sig(s)}"


def report(res: dict, n_cells_total: int) -> tuple[str, list[dict]]:
    L = ["# Stacking controls: rank-mean (no fit) and nested-CV lambda\n"]
    L.append("Generated by `python -m analysis.stacking_controls` from the stacking module's own cells and features (no API calls; "
             "`reports/stacking.md` and `stacking.csv` are untouched). Code agreement features now use the behaviour signatures filled by "
             "`analysis/code_signatures.py`. Cells: " f"{n_cells_total} model x task cells of the stacking study (4 models; kNN history tiers not rebuilt).\n")
    L.append("## What is compared\n")
    L.append("- **Stack, lambda = 1 (current)**: `stacking.stack_within` / `stack_transfer`, L2 logistic regression on percentile-rank features.")
    L.append(f"- **Stack, nested-CV lambda**: lambda from {{{', '.join(f'{x:g}' for x in LAMBDAS)}}} by inner {INNER_K}-fold CV (log-loss, folds grouped by item) inside every training set.")
    L.append("- **Rank-mean (no fit)**: mean of the tier's rank features (without `len`); identical in all three schemes because nothing is fitted.")
    L.append("- **Best single / best expensive**: the stacking study's in-sample picks (the best AUROC among the single methods / among SC and adversarial in that cell), optimistic baselines.")
    L.append(f"- Pooling: per (scheme, tier), the cells are pooled as in the map (two-stage bootstrap over cells and items, B = {B_POOL}); a difference is the mean over cells of (method - reference) with its 95% CI; `*` = CI excludes 0.\n")
    rows: list[dict] = []
    L.append("## Summary: pooled AUROC and coverage@95 and differences\n")
    for k in ("auroc", "cov95"):
        name = "AUROC" if k == "auroc" else "coverage@95% precision"
        L.append(f"### {name}\n")
        L.append("| Scheme | Tier | Cells | Best single | Stack, lambda=1 | Stack, nested lambda | Rank-mean | Nested - fixed [CI] | Rank-mean - fixed [CI] | Fixed - best single [CI] | Rank-mean - best single [CI] |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for (scheme, tier), v in res.items():
            pcs = v["cells"]
            r_fix = pooled(pcs, k, "lr_fixed", 5100 + len(rows))
            r_bs = pooled(pcs, k, "best_single", 5200 + len(rows))
            if not r_fix or not r_bs:
                continue
            st, sb = r_fix["stats"], r_bs["stats"]
            L.append(f"| {scheme} | {tier} | {len(pcs)} | {st['best_single']['mean']:.3f} | {st['lr_fixed']['mean']:.3f} | {st['lr_nested']['mean']:.3f} | "
                     f"{st['rank_mean']['mean']:.3f} | {fmt(st['lr_nested'])} | {fmt(st['rank_mean'])} | {fmt({**sb['lr_fixed']})} | {fmt(sb['rank_mean'])} |")
            for m in METHODS:
                rows.append({"scheme": scheme, "tier": tier, "metric": k, "method": m, "n_cells": len(pcs), "pooled_mean": round(st[m]["mean"], 5),
                             "diff_vs_fixed": round(st[m].get("d", 0.0), 5), "lo_vs_fixed": round(st[m].get("lo", 0.0), 5), "hi_vs_fixed": round(st[m].get("hi", 0.0), 5),
                             "diff_vs_best_single": round(sb[m].get("d", 0.0), 5), "lo_vs_best_single": round(sb[m].get("lo", 0.0), 5), "hi_vs_best_single": round(sb[m].get("hi", 0.0), 5)})
        L.append("")
    L.append("## Selected lambdas (nested CV)\n")
    L.append("| Scheme | Tier | " + " | ".join(f"lambda={x:g}" for x in LAMBDAS) + " | Share of selections at lambda=1 |")
    L.append("|---|---|" + "---|" * (len(LAMBDAS) + 1))
    for (scheme, tier), v in res.items():
        lams = v["lambdas"]
        if not lams:
            continue
        n = len(lams)
        L.append(f"| {scheme} | {tier} | " + " | ".join(f"{sum(abs(x - l) < 1e-9 for x in lams) / n:.0%}" for l in LAMBDAS) + f" | {sum(abs(x - 1) < 1e-9 for x in lams) / n:.0%} |")
    L.append("")
    return "\n".join(L) + "\n", rows


def reading(res: dict) -> list[str]:
    """Data-derived verdict lines for the md (computed, not hand-written)."""
    out = []
    for k, nm in (("auroc", "AUROC"), ("cov95", "coverage@95")):
        n_fix_beats_rm = n_rm_beats_fix = n_nested_better = n_nested_worse = n_fix_beats_bs = tot = 0
        for (scheme, tier), v in res.items():
            r = pooled(v["cells"], k, "lr_fixed", 5300)
            rb = pooled(v["cells"], k, "best_single", 5301)
            if not r or not rb:
                continue
            tot += 1
            s = r["stats"]
            n_fix_beats_rm += int(s["rank_mean"]["hi"] < 0)
            n_rm_beats_fix += int(s["rank_mean"]["lo"] > 0)
            n_nested_better += int(s["lr_nested"]["lo"] > 0)
            n_nested_worse += int(s["lr_nested"]["hi"] < 0)
            n_fix_beats_bs += int(rb["stats"]["lr_fixed"]["lo"] > 0)
        out.append(f"- {nm}: over {tot} scheme x tier combinations, the fixed-lambda stack is significantly better than the rank-mean in {n_fix_beats_rm}, "
                   f"significantly worse in {n_rm_beats_fix}; nested lambda is significantly better than fixed in {n_nested_better} and worse in {n_nested_worse}; "
                   f"the fixed-lambda stack beats best single (in-sample pick) significantly in {n_fix_beats_bs}.")
    return out


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--b", type=int, default=U.B_DEFAULT)
    args = ap.parse_args(argv)
    t0 = time.time()
    with results_lock():
        sel, preds = ST.load()
        cells = ST.build_cells(sel, preds)
        print(f"{len(cells)} stacking cells ({time.time() - t0:.0f}s)")
        res = run(cells, b=args.b)
        text, rows = report(res, len(cells))
        text += "\n## Reading (computed from the tables above)\n\n" + "\n".join(reading(res)) + "\n"
        text += ("\n## Caveats\n\n- Best single / best expensive are chosen in-sample per cell, so they are optimistic references; the stacks are out-of-sample.\n"
                 "- Rank-mean ignores `len` and treats binary agreement flags as 0/1 columns; a different feature set would change it.\n"
                 "- Inner CV for the transfer schemes groups by (training cell, item); with 5 inner folds and a few hundred training units the selected lambda is noisy.\n")
        (PAPER_DIR / "stacking_controls.md").write_text(text, encoding="utf-8")
        ST.write_csv(PAPER_DIR / "stacking_controls.csv", rows)
    print(f"wrote reports/stacking_controls.md ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
