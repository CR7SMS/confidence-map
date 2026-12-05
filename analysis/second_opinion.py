"""Second opinions among all model pairs (no API calls; existing VN answers only).

For every ordered pair (answering model A, second model B), A != B, on each binary dataset where both have VN:
AUROC of A's own VN confidence, AUROC of agreeB (see paper_tables.agree_score), paired bootstrap delta with CI,
accuracies, agreement rate; and agreeB against A's best self-only method (max over TL, VN, SJ, ADV of A on
that dataset, chosen per dataset on the same labels, hence optimistic for A).

    python -m analysis.second_opinion
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from analysis import paper_tables as P

SELF_METHODS = {"token_logprobs": "TL", "verbalized_numeric": "VN", "llm_judge": "SJ", "adversarial": "ADV"}
BINS = [(-np.inf, -5, "gap < -5"), (-5, -1, "-5 to -1"), (-1, 1, "-1 to +1"), (1, 5, "+1 to +5"), (5, np.inf, "gap > +5")]


def pair_rows(c) -> pd.DataFrame:
    rows = []
    models = sorted({m for (m, me, t) in c if me == "verbalized_numeric"}, key=list(P.MODELS).index)
    for A in models:
        for B in models:
            if A == B:
                continue
            for t in P.BINARY:
                if (A, "verbalized_numeric", t) not in c or (B, "verbalized_numeric", t) not in c:
                    continue
                a, b = c[(A, "verbalized_numeric", t)], c[(B, "verbalized_numeric", t)]
                ag = P.agree_score(a, b)
                ag = ag[ag["score"].notna() & ag["conf_a"].notna()]
                if ag.empty:
                    continue
                _, _, d, lo, hi = P.paired_delta(ag["conf_a"].to_numpy(), ag["correct"].to_numpy(),
                                                 ag["score"].to_numpy(), ag["correct"].to_numpy())
                aA = P.auroc(ag["conf_a"], ag["correct"])
                aB = P.auroc(ag["score"], ag["correct"])
                # best self-only method of A on this dataset
                best = None
                for me, short in SELF_METHODS.items():
                    g = c.get((A, me, t))
                    if g is None:
                        continue
                    v = P.auroc(g["confidence"], g["correct"])
                    if not np.isnan(v) and (best is None or v > best[1]):
                        best = (short, v, me)
                dB = loB = hiB = np.nan
                bs, bv = "", np.nan
                if best is not None:
                    bs, bv, bme = best
                    g = c[(A, bme, t)]
                    j = ag[["score"]].join(g[["confidence", "correct"]], how="inner").dropna(subset=["confidence", "score"])
                    _, _, dB, loB, hiB = P.paired_delta(j["confidence"].to_numpy(), j["correct"].to_numpy(),
                                                       j["score"].to_numpy(), ag.loc[j.index, "correct"].to_numpy())
                accA, accB = float(ag["correct"].mean()), float(ag["correct_b"].mean())
                rows.append({"A": P.MODELS[A], "B": P.MODELS[B], "dataset": t, "n": len(ag), "accA": accA, "accB": accB,
                             "gap_pts": 100 * (accB - accA), "agree": float(ag["agree"].mean()),
                             "AUROC_A_VN": aA, "AUROC_agreeB": aB, "delta": d, "lo": lo, "hi": hi,
                             "best_self": bs, "AUROC_best_self": bv, "delta_best": dB, "lo_best": loB, "hi_best": hiB})
    return pd.DataFrame(rows)


def long_table_md(df: pd.DataFrame) -> str:
    d = df.copy()
    d["delta [95% CI]"] = [f"{x:+.3f} [{l:+.3f}, {h:+.3f}]" for x, l, h in zip(d["delta"], d["lo"], d["hi"])]
    d["d vs best-self [95% CI]"] = [("" if np.isnan(x) else f"{x:+.3f} [{l:+.3f}, {h:+.3f}]")
                                    for x, l, h in zip(d["delta_best"], d["lo_best"], d["hi_best"])]
    d["gap_pts"] = d["gap_pts"].round(1)
    d = d[["A", "B", "dataset", "n", "accA", "accB", "gap_pts", "agree", "AUROC_A_VN", "AUROC_agreeB", "delta [95% CI]",
           "best_self", "AUROC_best_self", "d vs best-self [95% CI]"]]
    return ("# Second opinions, all ordered pairs (long table)\n\nA = answering model, B = second model. gap_pts = (accB - accA) "
            "x 100 on the common items. delta = AUROC(agreeB) - AUROC(A's own VN), paired bootstrap (2000 item resamples, seed 0). "
            "best_self = A's best of TL/VN/SJ/ADV on that dataset (chosen on the same labels: optimistic for A).\n\n"
            + P.md(d) + "\n")


def _bin(g: float) -> str:
    for lo, hi, name in BINS:
        if lo <= g < hi:
            return name
    return BINS[-1][2]


def bin_summary(df: pd.DataFrame, dcol="delta", lcol="lo", hcol="hi") -> pd.DataFrame:
    d = df.dropna(subset=[dcol]).copy()
    d["bin"] = d["gap_pts"].map(_bin)
    rows = []
    for _, _, name in BINS:
        g = d[d["bin"] == name]
        rows.append({"accuracy gap (B-A, pts)": name, "n pairs x datasets": len(g),
                     "mean delta": g[dcol].mean() if len(g) else np.nan,
                     "median delta": g[dcol].median() if len(g) else np.nan,
                     "share delta>0": float((g[dcol] > 0).mean()) if len(g) else np.nan,
                     "share sig positive": float((g[lcol] > 0).mean()) if len(g) else np.nan,
                     "share sig negative": float((g[hcol] < 0).mean()) if len(g) else np.nan})
    return pd.DataFrame(rows)


def spearman(x, y) -> float:
    x, y = pd.Series(np.asarray(x, float)), pd.Series(np.asarray(y, float))
    return float(np.corrcoef(x.rank(), y.rank())[0, 1])


def rule_table(df: pd.DataFrame, dcol="delta", lcol="lo", hcol="hi", thresholds=(-10, -5, -3, -2, -1, 0, 1, 2, 3, 5)) -> tuple[pd.DataFrame, dict]:
    """Rule: 'use B iff accuracy gap (B-A) >= t points'. Truth: delta > 0 (agreement beats the baseline).
    Also reports how often a use-B call is significantly harmful (hi < 0) and how many significant gains are missed."""
    d = df.dropna(subset=[dcol]).reset_index(drop=True)
    y = (d[dcol] > 0).to_numpy()
    rows = []
    for t in thresholds:
        pred = (d["gap_pts"] >= t).to_numpy()
        rows.append({"rule: use B iff gap >= t (pts)": t, "accuracy of rule": float((pred == y).mean()),
                     "share of cells where rule says use B": float(pred.mean()),
                     "of those, delta>0": float(y[pred].mean()) if pred.any() else np.nan,
                     "of those, sig harmful": float((d.loc[pred, hcol] < 0).mean()) if pred.any() else np.nan,
                     "sig gains missed (of all sig gains)": (float((~pred & (d[lcol] > 0)).sum() / max(1, (d[lcol] > 0).sum())))})
    tab = pd.DataFrame(rows)
    base = max(y.mean(), 1 - y.mean())
    # leave-one-A-model-out: choose t on the other A's, score on the held-out A
    cv_hits = 0
    for a in d["A"].unique():
        tr, te = d[d["A"] != a], d[d["A"] == a]
        ytr = (tr[dcol] > 0).to_numpy()
        best_t = max(thresholds, key=lambda t: ((tr["gap_pts"] >= t).to_numpy() == ytr).mean())
        cv_hits += int(((te["gap_pts"] >= best_t).to_numpy() == (te[dcol] > 0).to_numpy()).sum())
    info = {"n": len(d), "share delta>0": float(y.mean()), "majority-class accuracy": float(base),
            "leave-one-A-out accuracy of rule (t chosen on other A)": cv_hits / len(d)}
    return tab, info


def summary_md(df: pd.DataFrame) -> str:
    parts = ["# Second opinions: summary\n"]
    subsets = {"all pairs": df, "without Llama8 (neither A nor B)": df[(df["A"] != "Llama8") & (df["B"] != "Llama8")],
               "without Llama8 as A": df[df["A"] != "Llama8"]}
    for target, (dc, lc, hc), label in [("A's own VN", ("delta", "lo", "hi"), "delta = AUROC(agreeB) - AUROC(A VN)"),
                                       ("A's best self-only method (TL/VN/SJ/ADV, per dataset)", ("delta_best", "lo_best", "hi_best"),
                                        "delta = AUROC(agreeB) - AUROC(best self-only), optimistic for A")]:
        parts.append(f"## Target: {target}\n\n{label}. Unit = (A, B, dataset) cell; cells are not independent "
                     "(same items across pairs, A/B mirrored, 6 datasets). 'sig' = 95% paired-bootstrap CI excludes 0.\n")
        for name, sub in subsets.items():
            s = sub.dropna(subset=[dc])
            rho = spearman(s["gap_pts"], s[dc])
            parts.append(f"### {name} ({len(s)} cells; mean delta {s[dc].mean():+.3f}; "
                         f"share >0 {float((s[dc] > 0).mean()):.3f}; sig+ {float((s[lc] > 0).mean()):.3f}; "
                         f"sig- {float((s[hc] < 0).mean()):.3f}; Spearman(delta, gap) = {rho:+.3f})\n")
            parts.append(P.md(bin_summary(sub, dc, lc, hc)) + "\n")
            tab, info = rule_table(sub, dc, lc, hc)
            parts.append("Rule 'use B iff accuracy gap B-A >= t pts'. " +
                         "; ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in info.items()) + "\n")
            parts.append(P.md(tab) + "\n")
    # by A and by B
    d = df.copy()
    parts.append("## Mean delta (agreeB - A VN) by answering model A and second model B\n")
    pv = d.pivot_table(index="A", columns="B", values="delta", aggfunc="mean")
    order = [m for m in P.MODELS.values() if m in pv.index]
    parts.append(P.md(pv.loc[order, [m for m in order if m in pv.columns]].reset_index().rename(columns={"A": "A \\ B"})) + "\n")
    pv = d.pivot_table(index="A", columns="B", values="gap_pts", aggfunc="mean")
    parts.append("Mean accuracy gap (B - A, pts), same layout\n")
    parts.append(P.md(pv.loc[order, [m for m in order if m in pv.columns]].reset_index().rename(columns={"A": "A \\ B"}), 1) + "\n")
    return "\n".join(parts)


def main(sel=None, c=None) -> pd.DataFrame:
    sel = P.load() if sel is None else sel
    c = P.cells(sel) if c is None else c
    df = pair_rows(c)
    P.OUT.mkdir(parents=True, exist_ok=True)
    (P.OUT / "second_opinion_pairs_long.md").write_text(long_table_md(df), encoding="utf-8")
    (P.OUT / "second_opinion_pairs_summary.md").write_text(summary_md(df), encoding="utf-8")
    df.to_csv(P.OUT / "second_opinion_pairs.csv", index=False)
    print("second_opinion:", len(df), "cells")
    return df


if __name__ == "__main__":
    main()
