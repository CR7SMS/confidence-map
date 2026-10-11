"""Write report.md and plots for one run directory."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"
BLUE = "#2a78d6"
ORANGE = "#eb6834"


def _fmt(v: Any, pct: bool = False, nd: int = 3) -> str:
    if v is None:
        return "n/a"
    if pct:
        return f"{100 * v:.1f}%"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_reliability(m: dict, path: Path, title: str) -> None:
    rows = m["buckets_uniform"]
    fig, ax = plt.subplots(figsize=(5.2, 5), dpi=150)
    _style(ax)
    ax.plot([0, 1], [0, 1], ls="--", color=INK_2, lw=1, label="perfect calibration")
    if rows:
        xs = [r["mean_conf"] for r in rows]
        ys = [r["accuracy"] for r in rows]
        ns = [r["n"] for r in rows]
        width = 1 / 10
        ax.bar([(r["lo"] + r["hi"]) / 2 for r in rows], ys, width=width * 0.92,
               color=BLUE, alpha=0.35, edgecolor="none", label="accuracy per bin")
        ax.plot(xs, ys, marker="o", ms=6, color=BLUE, lw=2, label="(mean conf, accuracy)")
        for x, yv, n in zip(xs, ys, ns):
            ax.annotate(f"n={n}", (x, yv), textcoords="offset points", xytext=(0, 7),
                        ha="center", fontsize=8, color=INK_2)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.08)
    ax.set_xlabel("stated confidence", color=INK)
    ax.set_ylabel("observed accuracy", color=INK)
    ax.set_title(f"{title}\nECE={_fmt(m['ece'])}  Brier={_fmt(m['brier'])}", fontsize=10, color=INK)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_risk_coverage(m: dict, path: Path, title: str) -> None:
    curve = sorted(m["risk_coverage_curve"], key=lambda p: p["coverage"])
    fig, ax = plt.subplots(figsize=(5.6, 4.2), dpi=150)
    _style(ax)
    if curve:
        ax.plot([p["coverage"] for p in curve], [p["precision"] for p in curve],
                color=BLUE, lw=2, marker="o", ms=5, label="auto-approve if conf >= t (one point per t)")
        last_x = None
        for p in curve:  # label thresholds, skipping points too close to the last label
            if last_x is not None and abs(p["coverage"] - last_x) < 0.06:
                continue
            last_x = p["coverage"]
            ax.annotate(f"t={p['threshold']:.2f}", (p["coverage"], p["precision"]),
                        textcoords="offset points", xytext=(0, -12), ha="center", fontsize=7, color=INK_2)
    for c in m["coverage_at_precision"]:
        tgt = c["target_precision"]
        ax.axhline(tgt, color=ORANGE if tgt >= 0.95 else INK_2, ls=":", lw=1)
        ax.text(0.01, tgt + 0.005, f"precision {int(tgt * 100)}%: coverage {_fmt(c['coverage'], pct=True)}"
                + (f" (t={c['threshold']:.2f})" if c["threshold"] is not None else ""),
                fontsize=8, color=INK_2)
    ax.set_xlim(0, 1.02)
    lo = min([p["precision"] for p in curve] + [0.85]) - 0.03
    ax.set_ylim(max(0, lo), 1.02)
    ax.set_xlabel("coverage (share of all items auto-approved)", color=INK)
    ax.set_ylabel("precision of approved items", color=INK)
    ax.set_title(f"{title}\nrisk-coverage", fontsize=10, color=INK)
    ax.legend(fontsize=8, frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _bucket_md(rows: list[dict], mono: dict) -> str:
    lines = ["| bucket | conf range | n | mean conf | accuracy |", "|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['bucket']} | {r['lo']:.2f}-{r['hi']:.2f} | {r['n']} | "
                     f"{r['mean_conf']:.3f} | {r['accuracy']:.3f} |")
    lines.append("")
    lines.append(f"Monotonic (accuracy non-decreasing with confidence): **{mono['monotonic']}** "
                 f"({mono['n_inversions']} inversions over {mono['n_buckets']} non-empty buckets)")
    return "\n".join(lines)


def write_report(run_dir: Path, m: dict, meta: dict) -> None:
    title = f"{meta['task']} / {meta['method']} / {meta['model']}"
    plot_reliability(m, run_dir / "reliability.png", title)
    plot_risk_coverage(m, run_dir / "risk_coverage.png", title)
    cost = m["cost"]
    cov = {c["target_precision"]: c for c in m["coverage_at_precision"]}
    status = "COMPLETE" if meta["complete"] else f"PARTIAL ({m['n']}/{meta['n_requested']} items)"

    def cov_cell(t):
        c = cov.get(t)
        if not c:
            return "n/a"
        thr = "none reaches it" if c["threshold"] is None else f"t >= {c['threshold']:.2f}"
        return f"{_fmt(c['coverage'], pct=True)} ({thr})"

    md = f"""# {title}

Run `{meta['run_id']}` — status: **{status}**

Prompt version `{meta['prompt_version']}`, seed {meta['seed']}, temperature {meta['temperature']}, generated {meta['generated_at']}.

## Metrics

| metric | value |
|---|---|
| items scored | {m['n']} |
| accuracy | {_fmt(m['accuracy'], pct=True)} |
| AUROC (conf: correct vs incorrect) | {_fmt(m['auroc'])}{'' if m['auroc_note'] is None else ' — ' + m['auroc_note']} |
| Brier score | {_fmt(m['brier'])} |
| ECE (10 equal-width bins) | {_fmt(m['ece'])} |
| mean confidence | {_fmt(m['mean_confidence'], pct=True)} |
| share of items with confidence >= 90 | {_fmt(m['share_conf_ge_90'], pct=True)} |
| distinct confidence values | {m['n_distinct_confidences']} |
| coverage @ precision >= 95% | {cov_cell(0.95)} |
| coverage @ precision >= 90% | {cov_cell(0.90)} |
| parse failures / invalid answers / missing conf | {m['n_parse_failures']} / {m['n_invalid_answer']} / {m['n_missing_confidence']} |
| avg calls per item | {_fmt(cost['avg_calls'], nd=1)} |
| avg input / output tokens per item | {_fmt(cost['avg_input_tokens'], nd=0)} / {_fmt(cost['avg_output_tokens'], nd=1)} |
| avg latency per item (s) | {_fmt(cost['avg_latency_s'], nd=2)} |

Confidence histogram (value: count): `{m['confidence_histogram']}`

## Bucket table — equal-width bins (reliability)

{_bucket_md(m['buckets_uniform'], m['buckets_uniform_monotonicity'])}

## Bucket table — quantile buckets (~deciles; ties kept together)

{_bucket_md(m['buckets_quantile'], m['buckets_quantile_monotonicity'])}

## Plots

![reliability](reliability.png)

![risk-coverage](risk_coverage.png)
"""
    (run_dir / "report.md").write_text(md, encoding="utf-8")
