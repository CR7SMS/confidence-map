"""Figure 1: decision guide (redraw of reports/figures/fig1_guide.svg with costs from reports/tables/cost.md).

    python -m analysis.fig1_guide
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from analysis import paper_tables as P

OUT = P.ROOT / "paper" / "latex" / "figures" / "fig1_guide.pdf"


def box(ax, x, y, w, h, lines, fc="#ffffff", ec="#444444", lw=0.8, bold_first=True, fs=6.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.8", fc=fc, ec=ec, lw=lw))
    n = len(lines)
    step = h / (n + 0.6)
    for i, t in enumerate(lines):
        ax.text(x + w / 2, y + h - step * (i + 0.85), t, ha="center", va="center", fontsize=fs,
                fontweight="bold" if (i == 0 and bold_first) else "normal", color="#111111")


def arrow(ax, p, q, label=None, off=(0, 0)):
    ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>", color="#444444", lw=0.8, shrinkA=0, shrinkB=0))
    if label:
        ax.text((p[0] + q[0]) / 2 + off[0], (p[1] + q[1]) / 2 + off[1], label, fontsize=6, fontweight="bold",
                color="#555555", ha="center", va="center")


def main() -> None:
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"]})
    fig, ax = plt.subplots(figsize=(6.3, 3.5))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 55.5)
    ax.axis("off")

    box(ax, 30, 48, 40, 7, ["Budget for one extra call per item?", "(cost or latency; it can run in parallel)"])
    box(ax, 3, 36, 37, 7, ["Token probabilities available", "and not saturated?"])
    box(ax, 58, 36, 39, 7, ["Can you call a different model", "at least as capable?"])
    arrow(ax, (40, 48), (25, 43), "NO", (-2.2, 0.8))
    arrow(ax, (60, 48), (75, 43), "YES", (2.4, 0.8))

    # leaves
    box(ax, 0.5, 14, 19.5, 18, ["Token", "probabilities", "free with the answer", "$0.30 / 1k items", "saturation: warning", "sign, not a sure rule"],
        fc="#f1f1f1", fs=6)
    box(ax, 22, 14, 19.5, 18, ["Stated", "confidence", "answer call only", "$0.50 / 1k items", "quality varies by", "model (AUROC .57-.87)"],
        fc="#f1f1f1", fs=6)
    box(ax, 44, 8, 30, 24, ["SECOND OPINION", "B answers independently;", "score = mean(A's confidence,", "B's agreement score)",
                            "1 parallel call; cost = B's answer", "call (e.g. $1.11/1k Sonnet,", "$2.35/1k Opus)", "best measured; no judge needed"],
        fc="#dcebf7", ec="#1f4e79", lw=1.6, fs=6.2)
    box(ax, 76, 14, 23.5, 18, ["Self-critique", "fallback (one vendor,", "privacy, or strongest", "model)", "merged: 1 call, $1.55/1k", "adversarial: 2 calls, $2.70/1k"],
        fc="#f1f1f1", fs=6)
    arrow(ax, (14, 36), (10.5, 32), "YES", (-2.5, 0))
    arrow(ax, (30, 36), (31.5, 32), "NO", (2.2, 0))
    arrow(ax, (65, 36), (60, 32), "YES", (-2.5, 0))
    arrow(ax, (90, 36), (88, 32), "NO", (2.2, 0))

    ax.text(44, 4.8, "! B clearly weaker (more than ~5 points less accurate): worse than A alone", fontsize=6, color="#8a2b2b", ha="left")
    ax.text(44, 2.4, "! errors both models share cannot be caught by agreement", fontsize=6, color="#8a2b2b", ha="left")
    ax.text(0.5, 4.8, "Costs per 1k items at GPT-4.1 list prices\n(answer call included; batch APIs halve them).", fontsize=5.6, color="#333333", ha="left", va="center", linespacing=1.3)
    fig.subplots_adjust(0.005, 0.005, 0.995, 0.995)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT)
    fig.savefig(OUT.with_suffix(".png"), dpi=130)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
