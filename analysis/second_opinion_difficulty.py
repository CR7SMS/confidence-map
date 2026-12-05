"""Does the second-opinion gain grow with task difficulty, independently of the accuracy gap? (no API calls)

Cells = ordered pairs (A, B) on a binary dataset where B's accuracy >= A's (common items).
gain = AUROC(averaged score) - AUROC(A's best self-only method on that dataset, max over TL/VN/SJ/ADV);
gain_vn = AUROC(averaged score) - AUROC(A's VN). Difficulty = A's accuracy (lower = harder).

    python -m analysis.second_opinion_difficulty
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from analysis import paper_tables as P
from analysis.map_lomo import DataV2

SELF = ["TL", "VN", "SJ", "ADV"]
NB = 2000


def rk(x):
    return pd.Series(np.asarray(x, float)).rank().to_numpy()


def spear(x, y):
    return float(np.corrcoef(rk(x), rk(y))[0, 1]) if len(x) > 2 else np.nan


def resid(y, X):
    X = np.column_stack([np.ones(len(y))] + [np.asarray(x, float) for x in X])
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    return y - X @ beta


def partial_gap(d, ycol):
    """Spearman partial correlation of gain with accA controlling for the accuracy gap (rank-transformed)."""
    g, a, p = rk(d[ycol]), rk(d["accA"]), rk(d["gap"])
    return float(np.corrcoef(resid(g, [p]), resid(a, [p]))[0, 1])


def within_A(d, ycol):
    x = d["accA"] - d.groupby("A")["accA"].transform("mean")
    y = d[ycol] - d.groupby("A")[ycol].transform("mean")
    return spear(x, y)


def partial_both(d, ycol):
    """Within-A and gap-adjusted: demean gain, accA and gap by A, then partial Spearman-style on ranks."""
    dm = lambda c: d[c] - d.groupby("A")[c].transform("mean")
    g, a, p = rk(dm(ycol)), rk(dm("accA")), rk(dm("gap"))
    return float(np.corrcoef(resid(g, [p]), resid(a, [p]))[0, 1])


def ols(d, ycol):
    X = np.column_stack([np.ones(len(d)), d["accA"] * 100, d["gap"] * 100])
    n, k = X.shape
    y = d[ycol].to_numpy()
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    r = y - X @ b
    se = np.sqrt(np.diag(np.linalg.inv(X.T @ X)) * (r @ r) / (n - k))
    return b, se


def boot(d, stat, how, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    if how == "cells":
        for _ in range(NB):
            out.append(stat(d.iloc[rng.integers(0, len(d), len(d))]))
    else:
        keys = sorted(d[how].unique())
        groups = {k: d[d[how] == k] for k in keys}
        for _ in range(NB):
            s = pd.concat([groups[k] for k in rng.choice(keys, len(keys))])
            out.append(stat(s))
    x = np.array([v for v in out if not np.isnan(v)])
    return float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5)), len(x)


def build(c):
    D = DataV2(c)
    rows = []
    for (A, B, t), av in D.avg.items():
        accA = D.acc[(A, t)]
        ca, cb = D.pair[(A, B, t)]
        aA, aB = float(ca.mean()), float(cb.mean())
        if aB < aA:
            continue
        cand = {me: D.get(A, me, t) for me in SELF if (A, me, t) in D.auc}
        best = max(cand, key=cand.get)
        rows.append({"A": A, "B": B, "dataset": t, "accA": aA, "accB": aB, "gap": aB - aA, "avg": av,
                     "best_self": best, "AUROC best self": cand[best], "AUROC VN": D.get(A, "VN", t),
                     "gain": av - cand[best], "gain_vn": av - D.get(A, "VN", t)})
    return pd.DataFrame(rows)


def analyse(d, label):
    out = [f"### {label} ({len(d)} cells, {d['A'].nunique()} answering models, {d['dataset'].nunique()} datasets; "
           f"corr(accA, gap) = {spear(d['accA'], d['gap']):+.2f})\n"]
    rows = []
    for yc, nm in (("gain", "gain vs best self-only"), ("gain_vn", "gain vs A's VN")):
        for stat_name, f in (("Spearman(gain, accA)", lambda x, yc=yc: spear(x["accA"], x[yc])),
                             ("Spearman(gain, gap)", lambda x, yc=yc: spear(x["gap"], x[yc])),
                             ("within-A Spearman(gain, accA) (demeaned by A)", lambda x, yc=yc: within_A(x, yc)),
                             ("partial Spearman(gain, accA | gap)", lambda x, yc=yc: partial_gap(x, yc)),
                             ("within-A partial (gain, accA | gap)", lambda x, yc=yc: partial_both(x, yc))):
            v = f(d)
            lc, hc, _ = boot(d, f, "cells")
            ld, hd, nd = boot(d, f, "dataset")
            la, ha, na = boot(d, f, "A")
            rows.append({"target": nm, "statistic": stat_name, "value": v, "CI resample cells": f"[{lc:+.2f}, {hc:+.2f}]",
                         "CI resample datasets": f"[{ld:+.2f}, {hd:+.2f}]", "CI resample answering models": f"[{la:+.2f}, {ha:+.2f}]"})
    out.append(P.md(pd.DataFrame(rows)) + "\n")
    out.append("Negative accA correlation = gain larger on harder tasks. OLS (gain in AUROC per point): ")
    for yc in ("gain", "gain_vn"):
        b, se = ols(d, yc)
        out.append(f"{yc}: accA coef {b[1]:+.4f} (se {se[1]:.4f}), gap coef {b[2]:+.4f} (se {se[2]:.4f}) [naive SEs, cells not independent]; ")
    out.append("\n")
    return "\n".join(out), rows


def main(sel=None, c=None):
    sel = P.load() if sel is None else sel
    c = P.cells(sel) if c is None else c
    d = build(c)
    parts, res = [], {}
    for label, sub in (("All ordered pairs with B acc >= A acc", d), ("Without Llama8 (as A or B)", d[(d.A != "Llama8") & (d.B != "Llama8")])):
        t, rows = analyse(sub, label)
        parts.append(t)
        res[label] = rows
    rows = res["All ordered pairs with B acc >= A acc"]
    pick = {(r["target"], r["statistic"]): r for r in rows}
    key = pick[("gain vs best self-only", "partial Spearman(gain, accA | gap)")]
    keyv = pick[("gain vs A's VN", "partial Spearman(gain, accA | gap)")]
    raw = pick[("gain vs best self-only", "Spearman(gain, accA)")]

    def sig_neg(r):
        hi = {float(x) for x in []}
        h = float(r["CI resample datasets"].strip("[]").split(",")[1])
        hc = float(r["CI resample cells"].strip("[]").split(",")[1])
        return h < 0, hc < 0
    sd, sc = sig_neg(key)
    sdr, scr = sig_neg(raw)
    verdict = ("YES" if sd and sc else ("ONLY THROUGH THE GAP" if (sdr or scr) else "NO"))
    if verdict == "YES":
        pass
    elif sc and not sd:
        verdict = "ONLY THROUGH THE GAP (partial effect excludes 0 only when cells are treated as independent)"
    txt = ("# Does the second-opinion gain grow with task difficulty?\n\n"
           f"**Verdict: {verdict}.** Gain vs best self-only: raw Spearman(gain, accA) = {raw['value']:+.2f} {raw['CI resample datasets']} "
           f"(dataset-resample CI); partial Spearman(gain, accA | accuracy gap) = {key['value']:+.2f} {key['CI resample datasets']}; "
           f"vs A's VN: partial {keyv['value']:+.2f} {keyv['CI resample datasets']}.\n\n"
           "Averaged score = (A's VN conf + pB)/2. Cells = ordered (A, B, dataset) with B's accuracy >= A's on the common items. "
           "gain = AUROC(averaged) - AUROC(A's best of TL/VN/SJ/ADV on that dataset; chosen on the same labels, optimistic for A); "
           "gain_vn = AUROC(averaged) - AUROC(A's VN). Difficulty = A's accuracy (lower = harder), so a 'harder task' effect is a NEGATIVE correlation. "
           "Partial = Spearman-type partial correlation (ranks, residualising both on rank of gap = accB - accA). Cells share items and mirror pairs, so the "
           "cell bootstrap CIs are too narrow; the dataset (6 clusters) and answering-model (A) resamples are the more honest ones, "
           f"{NB} resamples each, seed 0. The verdict rule: YES if the partial correlation is negative with CIs excluding 0 under both cell and dataset resampling; "
           "ONLY THROUGH THE GAP if the raw correlation is significant but the partial one is not; NO otherwise.\n\n"
           + "\n".join(parts) + "\n## Cells\n\n" + P.md(d.round(3)) + "\n")
    (P.OUT.parent / "second_opinion_difficulty.md").write_text(txt, encoding="utf-8")
    d.to_csv(P.OUT / "second_opinion_difficulty.csv", index=False)
    print(verdict)
    return d


if __name__ == "__main__":
    main()
