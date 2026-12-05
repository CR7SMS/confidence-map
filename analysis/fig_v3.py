"""Figures for draft v3 (paper/latex_v3/figures/), drawn from the data rows of the Claude Doc's chart widgets.

    .venv\\Scripts\\python.exe analysis\\fig_v3.py

fig1_evidence_map.pdf  -- the 2x2 evidence map (Figure 1)
fig_selfassess_heatmap.pdf -- Section 3.1, models x self-assessment methods, mean AUROC over six datasets
fig_gap.pdf            -- Section 3.2, cross-fitted gain over stated confidence by accuracy-gap bin
                          (values = reports/v3_results.md Section B1/B2)
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch, Rectangle

OUT = Path(__file__).resolve().parents[1] / "paper" / "latex_v3" / "figures"
ACCENT = "#1f6fb4"   # validated with the grey below for light mode (see fig2_gap.py)
MUTED = "#a3a3a3"
INK = "#1a1a1a"
QUIET = "#5c5c5c"
EDGE = "#8a8a8a"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 8, "pdf.fonttype": 42, "axes.edgecolor": EDGE, "axes.linewidth": 0.6,
})


# ---------------------------------------------------------------- Figure 1: evidence map
def fig_map() -> None:
    fig, ax = plt.subplots(figsize=(5.5, 2.55))
    ax.set_xlim(0, 760)
    ax.set_ylim(372, 64)   # inverted, widget coordinates
    ax.axis("off")
    W, H, xa, xb, ya, yb = 262, 112, 196, 474, 96, 224

    def cell(x, y, main, name, lines):
        ax.add_patch(FancyBboxPatch((x + 4, y + 4), W - 8, H - 8, boxstyle="round,pad=0,rounding_size=8",
                                    fc=(ACCENT if main else "white"), alpha=(0.12 if main else 1), lw=0, zorder=1))
        ax.add_patch(FancyBboxPatch((x + 4, y + 4), W - 8, H - 8, boxstyle="round,pad=0,rounding_size=8",
                                    fc="none", ec=(ACCENT if main else EDGE), lw=(1.4 if main else 0.8), zorder=2))
        ax.text(x + 16, y + 24, name, fontsize=8.5, fontweight="bold", color=INK, va="baseline")
        for k, t in enumerate(lines):
            ax.text(x + 16, y + 44 + 16 * k, t, fontsize=7.5, color=INK, va="baseline")

    ax.text(xa + W / 2, 84, "Peer available (within ~2 pts)", ha="center", fontweight="bold", fontsize=8.5, color=INK)
    ax.text(xb + W / 2, 84, "No peer", ha="center", fontweight="bold", fontsize=8.5, color=INK)
    for y, l1, l2, l3 in ((ya, "Informative token", "probabilities", "(open models)"),
                          (yb, "No or saturated", "token probabilities", "(closed APIs, GPT-4.1)")):
        ax.text(24, y + 44, l1, fontweight="bold", fontsize=8.5, color=INK, va="baseline")
        ax.text(24, y + 60, l2, fontweight="bold", fontsize=8.5, color=INK, va="baseline")
        ax.text(24, y + 78, l3, fontsize=7.5, color=QUIET, va="baseline")
    cell(xa, ya, True, "Peer + token probabilities",
         ["Beats the TL + stated-confidence", "average in 12 of 17 peer-zone cells"])
    cell(xb, ya, False, "Token probabilities alone", ["0.71–0.78 AUROC"])
    cell(xa, yb, True, "Peer + stated confidence",
         ["Beats stated confidence by 0.057", "AUROC; best self method by 0.020", "when within 1 point"])
    cell(xb, yb, False, "Self-assessment by tier",
         ["Strong: stated confidence,", "0.84–0.87; self-rating adds a little",
          "Mid-tier: self-critique, +0.07–0.10", "over stated confidence, 4.5–5.6× the cost"])
    ax.text(24, 362, "Gain shrinks ~0.005 AUROC per point of gap; with a learned weight, a much weaker peer is "
            "ignored, not harmful.", fontsize=7.5, color=QUIET, va="baseline")
    fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig(OUT / "fig1_evidence_map.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- Section 3.1 heatmap
MODELS = [("Opus 5.5", 0.943), ("Sonnet 5.5", 0.932), ("GPT-4.1", 0.908), ("Qwen3-235B", 0.891),
          ("DeepSeek-V3.2", 0.881), ("Qwen3-30B", 0.823), ("Llama-3.1-8B", 0.751)]
METHODS = ["VN", "TL", "SJ", "ADV", "MRG"]
CELLS = {
    ("Opus 5.5", "VN"): 0.869,
    ("Sonnet 5.5", "VN"): 0.837, ("Sonnet 5.5", "SJ"): 0.855, ("Sonnet 5.5", "MRG"): 0.842,
    ("GPT-4.1", "VN"): 0.735, ("GPT-4.1", "TL"): 0.694, ("GPT-4.1", "SJ"): 0.731, ("GPT-4.1", "ADV"): 0.804,
    ("GPT-4.1", "MRG"): 0.795,
    ("DeepSeek-V3.2", "VN"): 0.685, ("DeepSeek-V3.2", "SJ"): 0.756, ("DeepSeek-V3.2", "ADV"): 0.787,
    ("Qwen3-235B", "VN"): 0.681, ("Qwen3-235B", "TL"): 0.781, ("Qwen3-235B", "SJ"): 0.751, ("Qwen3-235B", "ADV"): 0.769,
    ("Qwen3-30B", "VN"): 0.645, ("Qwen3-30B", "TL"): 0.732, ("Qwen3-30B", "SJ"): 0.714, ("Qwen3-30B", "ADV"): 0.738,
    ("Llama-3.1-8B", "VN"): 0.565, ("Llama-3.1-8B", "TL"): 0.706, ("Llama-3.1-8B", "SJ"): 0.596,
    ("Llama-3.1-8B", "ADV"): 0.534,
}


def fig_heatmap() -> None:
    cmap = LinearSegmentedColormap.from_list("blue_seq", ["#f2f7fc", "#9cc3e4", "#2f7bbf", "#0b3d73"])
    lo, hi = 0.5, 0.9
    fig, ax = plt.subplots(figsize=(4.6, 2.75))
    nr, nc = len(MODELS), len(METHODS)
    for i, (m, _) in enumerate(MODELS):
        vals = [CELLS[(m, k)] for k in METHODS if (m, k) in CELLS]
        best = max(vals)
        for j, k in enumerate(METHODS):
            v = CELLS.get((m, k))
            if v is None:
                ax.add_patch(Rectangle((j + 0.04, i + 0.06), 0.92, 0.88, fc="white", ec="#c8c8c8", lw=0.6, ls=(0, (2, 2))))
                ax.text(j + 0.5, i + 0.5, "–", ha="center", va="center", color="#b0b0b0", fontsize=8)
                continue
            t = (v - lo) / (hi - lo)
            ax.add_patch(Rectangle((j + 0.04, i + 0.06), 0.92, 0.88, fc=cmap(t), ec="none"))
            if v == best:
                ax.add_patch(Rectangle((j + 0.04, i + 0.06), 0.92, 0.88, fc="none", ec=INK, lw=1.3))
            ax.text(j + 0.5, i + 0.52, f"{v:.3f}".lstrip("0"), ha="center", va="center", fontsize=8,
                    color=("white" if t > 0.62 else INK), fontweight=("bold" if v == best else "normal"))
    ax.set_xlim(0, nc)
    ax.set_ylim(nr, 0)
    ax.set_xticks([j + 0.5 for j in range(nc)])
    ax.set_xticklabels(METHODS, fontweight="bold")
    ax.xaxis.tick_top()
    ax.set_yticks([i + 0.5 for i in range(nr)])
    ax.set_yticklabels([f"{m}  ({a:.3f})".replace("(0.", "(.") for m, a in MODELS])
    ax.tick_params(length=0, pad=3)
    for s in ax.spines.values():
        s.set_visible(False)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(lo, hi))
    cb = fig.colorbar(sm, ax=ax, fraction=0.045, pad=0.03, ticks=[0.5, 0.6, 0.7, 0.8, 0.9])
    cb.set_label("AUROC", fontsize=7.5)
    cb.ax.tick_params(labelsize=7, length=2)
    cb.outline.set_visible(False)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "fig_selfassess_heatmap.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- Section 3.2 gap chart
GAP_ROWS = [  # bin, cells, pairs, cf, lo, hi, sw, wlo, whi, peer
    ("0–1", 22, 12, 0.062, 0.034, 0.114, 0.064, 0.031, 0.122, 1),
    ("1–2", 13, 11, 0.050, 0.027, 0.081, 0.052, 0.025, 0.089, 1),
    ("2–5", 34, 21, 0.027, 0.019, 0.041, 0.028, 0.017, 0.046, 0),
    ("5–10", 25, 16, 0.007, -0.012, 0.023, 0.017, 0.001, 0.030, 0),
    (">10", 32, 16, -0.047, -0.070, -0.001, 0.008, -0.000, 0.029, 0),
]


def fmt(v: float) -> str:
    return ("+" if v > 0.0005 else "−" if v < -0.0005 else "") + f"{abs(v):.3f}"


def fig_gap() -> None:
    fig, ax = plt.subplots(figsize=(5.5, 2.55))
    n = len(GAP_ROWS)
    ax.axvspan(-0.5, 1.5, color=ACCENT, alpha=0.07, lw=0, zorder=0)
    ax.text(0.5, -0.088, "peer zone (gap under 2 points)", ha="center", va="center", color=ACCENT, fontsize=7.5)
    ax.axhline(0, color="#555555", lw=0.7, zorder=1)
    dx = 0.17
    for i, (b, c, p, cf, lo, hi, sw, wlo, whi, peer) in enumerate(GAP_ROWS):
        x = i - dx
        ax.bar(x, cf, width=0.28, color=(ACCENT if peer else MUTED), zorder=2)
        ax.errorbar(x, cf, yerr=[[cf - lo], [hi - cf]], fmt="none", ecolor=INK, elinewidth=0.8, capsize=2.5, zorder=3)
        ax.text(x, (hi + 0.006) if cf >= 0 else (lo - 0.006), fmt(cf), ha="center",
                va=("bottom" if cf >= 0 else "top"), fontsize=7, fontweight="bold", color=INK)
        xw = i + dx
        ax.errorbar(xw, sw, yerr=[[sw - wlo], [whi - sw]], fmt="o", ms=4.5, mfc="white", mec=INK, mew=1.0,
                    ecolor=QUIET, elinewidth=0.8, capsize=2.5, zorder=3)
        ax.text(xw, whi + 0.006, fmt(sw), ha="center", va="bottom", fontsize=7, color=QUIET)
    ax.set_xticks(range(n))
    ax.set_xticklabels([f"{r[0]}\n{r[1]} cells, {r[2]} pairs" for r in GAP_ROWS], fontsize=7.5)
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(-0.098, 0.142)
    ax.set_yticks([-0.08, -0.04, 0, 0.04, 0.08, 0.12])
    ax.set_yticklabels(["−0.08", "−0.04", "0", "+0.04", "+0.08", "+0.12"])
    ax.set_ylabel("AUROC gain over stated confidence")
    ax.set_xlabel("Accuracy gap between the two models (points; the more accurate model answers)")
    ax.tick_params(length=2)
    ax.spines[["top", "right"]].set_visible(False)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    h = [Patch(fc=ACCENT, label="Fixed 50/50 weight (grey outside the peer zone)"),
         Line2D([], [], marker="o", ls="none", ms=4.5, mfc="white", mec=INK, label="Learned weight, fitted on held-out halves")]
    ax.legend(handles=h, loc="upper right", fontsize=7, frameon=False, handletextpad=0.4)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "fig_gap.pdf")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig_map()
    fig_heatmap()
    fig_gap()
    print("wrote", *sorted(p.name for p in OUT.glob("*.pdf")))


if __name__ == "__main__":
    main()
