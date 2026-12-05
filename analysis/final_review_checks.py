"""ADDED after the third mock ARR review round (2026-12-05). Descriptive, NOT pre-registered; cached results only,
no API calls. Two questions both reviewers asked:

    F  Held-out: does the FIXED 50/50 Peer Check, s = (VN + p_B)/2 (no fitting), beat (i) the answering model's
       fitted SELF stack and (ii) its best single self method chosen on the calibration half? Same halves, zones and
       records as the registered version (a) analysis; tests 2 and 3.
    G  Test 3 label budget: SELF+P - SELF when both stacks are fit on only m labelled items drawn from the
       calibration half (m = 25, 50, 100, 200; full half ~ 400-500 as registered). Two zone rules:
         zone-full  the peer zone is still decided on the full calibration half (isolates the fitting budget);
         zone-m     the zone is decided on the same m labels (the whole procedure runs on m labels).

    python -m analysis.final_review_checks      -> reports/final_review_checks.md
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from analysis import heldout2_prereg as H2
from analysis import heldout3_prereg as H3
from analysis import paper_tables as P
from analysis import review_checks as R

OUT_MD = P.ROOT / "reports" / "final_review_checks.md"
BUDGETS = (25, 50, 100, 200)


def fmt(d: dict) -> str:
    if not d or d.get("n_records", 0) == 0:
        return "no records"
    return (f"{d['est']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}], p {d['p_one_sided']:.4f}; {d['n_records']} rec, "
            f"{d['n_cells']} cells, {d['n_datasets']} ds")


def mixed(y) -> bool:
    return bool(y.any() and (~y).any())


def run_test(tasks, budgets: bool) -> pd.DataFrame:
    c = H2.load(tasks)
    units = H2.build_units(c, tasks, H2.MODELS6)
    rows = []
    for u in units:
        y, yb, X, p = u["y"], u["yb"], u["X"], u["p"]
        Xp = np.column_stack([X, p])
        pc = (u["vn"] + u["pB"]) / 2
        for sd, fold, cal, ev in H2.halves(len(y)):
            if not (mixed(y[cal]) and mixed(y[ev])):
                continue
            ye = y[ev]
            gap = 100 * (yb[cal].mean() - y[cal].mean())
            a_pc = R.auroc(pc[ev], ye)
            a_self = R.auroc(H2.eta(H2.fit_logistic(X[cal], y[cal]), X[ev]), ye)
            a_peer = R.auroc(H2.eta(H2.fit_logistic(Xp[cal], y[cal]), Xp[ev]), ye)
            # best single self method, chosen on the calibration half
            cal_auc = [R.auroc(X[cal][:, j], y[cal]) for j in range(X.shape[1])]
            jb = int(np.nanargmax(cal_auc))
            a_best = R.auroc(X[ev][:, jb], ye)
            r = {"t": u["t"], "A": u["A"], "B": u["B"], "seed": sd, "fold": fold, "gap": float(gap),
                 "pc_vs_self": a_pc - a_self, "pc_vs_best": a_pc - a_best, "best_key": u["keys"][jb],
                 "d_full": a_peer - a_self, "pc_vs_vn": a_pc - R.auroc(u["vn"][ev], ye)}
            if budgets:
                rng = np.random.default_rng(1000 * sd + fold)
                for m in BUDGETS:
                    sub = cal[rng.permutation(len(cal))[:m]] if m < len(cal) else cal
                    if not mixed(y[sub]):
                        r[f"d_{m}"], r[f"gap_{m}"] = np.nan, np.nan
                        continue
                    s0 = H2.eta(H2.fit_logistic(X[sub], y[sub]), X[ev])
                    s1 = H2.eta(H2.fit_logistic(Xp[sub], y[sub]), Xp[ev])
                    r[f"d_{m}"] = R.auroc(s1, ye) - R.auroc(s0, ye)
                    r[f"gap_{m}"] = 100 * (yb[sub].mean() - y[sub].mean())
            rows.append(r)
    return pd.DataFrame(rows)


def recs(Hh: pd.DataFrame, col: str, zone_col: str = "gap", lo: float = 0.0, hi: float = 2.0) -> pd.DataFrame:
    Z = Hh[(Hh[zone_col].abs() >= lo) & (Hh[zone_col].abs() < hi) & Hh[col].notna()]
    g = Z.groupby(["t", "A", "B"])
    T = g[col].mean().to_frame("d")
    T["nh"] = g.size()
    T = T[T["nh"] >= H2.MIN_HALVES].reset_index()
    T["cell"] = [t + "|" + "|".join(sorted((a, b))) for t, a, b in zip(T["t"], T["A"], T["B"])]
    return T


def weaker(Hh: pd.DataFrame, col: str) -> pd.DataFrame:
    Z = Hh[(Hh["gap"] >= H2.WEAK_LO) & (Hh["gap"] <= -2) & Hh[col].notna()]
    g = Z.groupby(["t", "A", "B"])
    T = g[col].mean().to_frame("d")
    T["nh"] = g.size()
    T = T[T["nh"] >= H2.MIN_HALVES].reset_index()
    T["cell"] = [t + "|" + "|".join(sorted((a, b))) for t, a, b in zip(T["t"], T["A"], T["B"])]
    return T


def main() -> int:
    H2t = run_test(H2.HELDOUT2, budgets=False)
    H3t = run_test(H3.HELDOUT3, budgets=True)
    L = ["# Final review-round checks (ADDED, descriptive, not pre-registered)\n",
         "Method: analysis/final_review_checks.py; cached results only. Halves, zones (|gap| < 2 on the calibration half), "
         "records (>= 10 of 40 halves) and the two-way bootstrap (datasets x answerers) are the registered version (a) "
         "machinery of analysis/heldout2_prereg.py.\n",
         "## F. Fixed 50/50 Peer Check against the answering model's own signals, held-out\n",
         "| Contrast (peer zone) | Test 2 | Test 3 |", "|---|---|---|"]
    for col, lab in (("pc_vs_vn", "50/50 - stated confidence (check)"),
                     ("pc_vs_best", "50/50 - best single self method (chosen on the calibration half)"),
                     ("pc_vs_self", "50/50 - fitted SELF stack"),
                     ("d_full", "SELF+P - SELF (registered primary, check)")):
        L.append(f"| {lab} | {fmt(H2.pooled(recs(H2t, col), 'd'))} | {fmt(H2.pooled(recs(H3t, col), 'd'))} |")
    for nm, Hh in (("test 2", H2t), ("test 3", H3t)):
        z = Hh[Hh["gap"].abs() < 2]
        sh = z["best_key"].value_counts(normalize=True).round(2).to_dict()
        L.append(f"\nBest single self method chosen in peer-zone halves, {nm}: {sh}")
    L += ["\nWith a weaker peer (-10 <= gap <= -2), test 3: 50/50 - best single self "
          f"{fmt(H2.pooled(weaker(H3t, 'pc_vs_best'), 'd'))}; 50/50 - SELF {fmt(H2.pooled(weaker(H3t, 'pc_vs_self'), 'd'))}.\n",
          "## G. Test 3 label budget: SELF+P - SELF fit on m labelled items\n",
          "| Labels used to fit (m) | Zone decided on the full calibration half | Zone decided on the same m labels |",
          "|---|---|---|"]
    for m in BUDGETS:
        L.append(f"| {m} | {fmt(H2.pooled(recs(H3t, f'd_{m}'), 'd'))} | "
                 f"{fmt(H2.pooled(recs(H3t, f'd_{m}', zone_col=f'gap_{m}'), 'd'))} |")
    L.append(f"| full half (~400-500, registered) | {fmt(H2.pooled(recs(H3t, 'd_full'), 'd'))} | same |")
    OUT_MD.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
