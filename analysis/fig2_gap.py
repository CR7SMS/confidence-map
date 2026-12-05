"""Figure 2: AUROC gain of Peer Check over A's VN vs the accuracy gap A - B (A = the more accurate model of the pair),
one point per unordered model pair x dataset cell (peer-zone policy, as in reports/v3_results.md Section B).

Filled markers: fixed 50/50 Peer Check s = (c_A + p_B)/2. Open markers: s_w with the leave-one-dataset-out weight per
5-bin gap bin (analysis.review_checks.lodo_weights). Dotted lines at the bin edges 1, 2, 5, 10 points.

    python -m analysis.fig2_gap            # final figure -> paper/latex/figures/fig2_gap.pdf
    python -m analysis.fig2_gap --legacy   # old figure (ordered pairs, agreement-only, gap B - A)
"""

from __future__ import annotations

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from analysis import paper_tables as P

OUT = P.ROOT / "paper" / "latex" / "figures" / "fig2_gap.pdf"
C_FIXED, C_LEARNED = "#1f6fb4", "#b5651d"   # validated pair (dataviz validate_palette.js, light mode: all checks pass)


def final_cells() -> pd.DataFrame:
    from analysis import review_checks as R
    from analysis import v3_results as V
    sel = V.load_sel()
    c = P.cells(sel)
    cells_ = R.build_cells(c)
    H = R.headline_frame(cells_)
    H["bin"] = H["gap"].map(V.bin5)
    L = R.lodo_weights(cells_, H)
    return H.merge(L[["pair", "dataset", "AUROC_sw"]], on=["pair", "dataset"]).assign(gain_sw=lambda d: d["AUROC_sw"] - d["AUROC_A_VN"])


def legacy() -> None:
    from analysis import second_opinion as S
    df = S.pair_rows(P.cells(P.load())).dropna(subset=["delta"])
    fig, ax = plt.subplots(figsize=(3.1, 2.5))
    ax.scatter(df["gap_pts"], df["delta"], s=9, color=C_FIXED, alpha=0.65, linewidths=0)
    ax.axhline(0, color="#444444", lw=0.8)
    ax.set_xlabel("Accuracy gap, B $-$ A (points)")
    ax.set_ylabel("AUROC gain over A's VN")
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT)


def main() -> None:
    plt.rcParams.update({"font.size": 8, "font.family": "serif"})
    if "--legacy" in sys.argv:
        legacy()
        print("wrote", OUT, "(legacy)")
        return
    df = final_cells()
    print("cells:", len(df))
    fig, ax = plt.subplots(figsize=(3.1, 2.5))
    for x in (1, 2, 5, 10):
        ax.axvline(x, color="#bbbbbb", lw=0.6, ls=":", zorder=0)
    ax.axhline(0, color="#444444", lw=0.8, zorder=1)
    ax.scatter(df["gap"], df["gain_sw"], s=14, marker="o", facecolor="none", edgecolor=C_LEARNED, linewidths=0.7,
               label="learned weight (held-out datasets)", zorder=2)
    ax.scatter(df["gap"], df["gain"], s=10, marker="o", color=C_FIXED, alpha=0.75, linewidths=0,
               label="Peer Check, 50/50", zorder=3)
    ax.set_xscale("symlog", linthresh=2, linscale=1.0)
    ax.set_xticks([0, 1, 2, 5, 10, 20, 40])
    ax.set_xticklabels(["0", "1", "2", "5", "10", "20", "40"])
    ax.set_xlim(-0.2, max(45, df["gap"].max() * 1.1))
    ax.set_xlabel("Accuracy gap A $-$ B (points)")
    ax.set_ylabel("AUROC gain over A's VN")
    ax.legend(loc="lower left", fontsize=6, frameon=False, handletextpad=0.2, borderaxespad=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(pad=0.3)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT)
    fig.savefig(OUT.with_suffix(".png"), dpi=200)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
