"""Cross-run tables and plots, built only from results/runs.csv and
results/predictions.parquet (no API calls).

    python -m analysis.compare

Writes (human-facing outputs, in paper/)
- paper/comparison.md / .csv   one row per run (everything)
- paper/matrix1.md             Matrix 1: rows = task (x model), cols = method,
                               cell = AUROC / ECE / cov@95 / cov@90 / acc / calls
                               per item; plus a raw-vs-calibrated table
- paper/matrix2.md / .csv      Matrix 2: classifier by number of classes k,
                               mean [min-max] over random label subsets
- paper/matrix3.md / .csv      Matrix 3: easy vs hard label subsets at the same k
- paper/figures/m1_risk_coverage__<task>__<model>.png   methods overlaid
- paper/figures/m2_by_k.png    AUROC, ECE, cov@90, accuracy, granularity,
                               invalid-label rate vs k
- paper/figures/m3_easy_hard.png
- spend summary (paid APIs) at the end of comparison.md

Run selection: Matrix 1 uses full-label-set runs with the largest n <= 200
(n is shown if it is not 200). Matrix 2 uses, per (task variant, method,
model), the run with the most scored items among n_requested in [50, 100];
partial runs are marked with *.
"""

from __future__ import annotations

import csv
from functools import lru_cache
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from analysis.aggregate import aggregate_by_k, fmt_summary, pick_runs  # noqa: E402
from analysis.confusability import confusability  # noqa: E402
from analysis.label_sets import load_label_sets, mean_pair_confusion  # noqa: E402
from harness import metrics as M  # noqa: E402
from harness import pricing, store  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
PAPER_DIR = ROOT / "paper"
FIG_DIR = PAPER_DIR / "figures"

METHOD_ORDER = ["verbalized_numeric", "verbalized_categorical", "self_consistency", "p_true", "token_logprobs"]
# fixed categorical slots (color follows the method, never its rank)
METHOD_COLOR = {"verbalized_numeric": "#2a78d6", "verbalized_categorical": "#eb6834",
                "self_consistency": "#1baf7a", "p_true": "#eda100", "token_logprobs": "#e87ba4"}
MODEL_STYLE = [("-", "o"), ("--", "s"), (":", "^")]
INK, INK_2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

COLUMNS = [
    "agent_type", "task", "variant", "k", "subset_id", "method", "model", "prompt_version", "n",
    "n_requested", "complete", "accuracy", "auroc", "ece", "brier", "mean_confidence",
    "cov_at_p95", "thr_at_p95", "cov_at_p90", "thr_at_p90", "n_distinct", "invalid_rate",
    "ece_platt", "ece_isotonic", "cov_at_p90_platt", "cov_at_p90_isotonic",
    "quantile_monotonic", "parse_failures", "avg_calls", "avg_calls_total", "avg_in_tokens",
    "avg_out_tokens", "avg_latency_s", "usd", "confusability", "selection", "pair_confusion", "run_id",
]


def _cov(cov_list, t):
    for c in cov_list or []:
        if abs(c["target_precision"] - t) < 1e-9:
            return c
    return {}


@lru_cache(maxsize=None)
def _frozen_label_sets(task: str) -> dict | None:
    try:
        return load_label_sets(task)
    except FileNotFoundError:
        return None


@lru_cache(maxsize=1)
def _predictions() -> dict[str, list[dict]]:
    return store.load_predictions()


def row_from(d: dict) -> dict:
    """One comparison row from a run as store.load_runs() returns it."""
    meta, m = d["meta"], d["metrics"]
    c = m["cost"]
    cal = m.get("calibrated") or {}
    labels = meta.get("labels")
    frozen = _frozen_label_sets(meta["task"])
    return {
        "selection": meta.get("label_selection", "random"),
        "pair_confusion": mean_pair_confusion(labels, frozen) if labels and frozen else None,
        "agent_type": meta.get("agent_type"), "task": meta["task"],
        "variant": meta.get("variant", meta["task"]), "k": meta.get("k"),
        "subset_id": meta.get("subset_id"), "label_subsampled": bool(meta.get("label_subsampled")),
        "method": meta["method"], "model": meta["model"], "prompt_version": meta["prompt_version"],
        "n": m["n"], "n_requested": meta.get("n_requested", m["n"]), "complete": meta["complete"],
        "accuracy": m["accuracy"], "auroc": m["auroc"], "ece": m["ece"], "brier": m["brier"],
        "mean_confidence": m["mean_confidence"],
        "cov_at_p95": _cov(m["coverage_at_precision"], 0.95).get("coverage"),
        "thr_at_p95": _cov(m["coverage_at_precision"], 0.95).get("threshold"),
        "cov_at_p90": _cov(m["coverage_at_precision"], 0.90).get("coverage"),
        "thr_at_p90": _cov(m["coverage_at_precision"], 0.90).get("threshold"),
        "n_distinct": m.get("n_distinct_confidences"),
        "invalid_rate": m.get("invalid_rate", m.get("n_invalid_answer", 0) / max(m["n"], 1)),
        "ece_platt": (cal.get("platt") or {}).get("ece"),
        "ece_isotonic": (cal.get("isotonic") or {}).get("ece"),
        "brier_platt": (cal.get("platt") or {}).get("brier"),
        "cov_at_p95_platt": _cov((cal.get("platt") or {}).get("coverage_at_precision"), 0.95).get("coverage"),
        "cov_at_p90_platt": _cov((cal.get("platt") or {}).get("coverage_at_precision"), 0.90).get("coverage"),
        "cov_at_p90_isotonic": _cov((cal.get("isotonic") or {}).get("coverage_at_precision"), 0.90).get("coverage"),
        "quantile_monotonic": m["buckets_quantile_monotonicity"]["monotonic"],
        "parse_failures": m["n_parse_failures"],
        "avg_calls": c["avg_calls"], "avg_calls_total": c.get("avg_calls_total", c["avg_calls"]),
        "avg_in_tokens": c["avg_input_tokens"], "avg_out_tokens": c["avg_output_tokens"],
        "avg_latency_s": c["avg_latency_s"], "usd": meta.get("usd"),
        "confusability": confusability(labels) if labels else None,
        "run_id": meta["run_id"], "_curve": m["risk_coverage_curve"],
    }


def fmt(v) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, float):
        return f"{v:.3f}"
    return str(v)


def pct(v) -> str:
    return "n/a" if v is None else f"{100 * v:.0f}%"


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _method_sort(m):
    return METHOD_ORDER.index(m) if m in METHOD_ORDER else len(METHOD_ORDER)


# --------------------------------------------------------------------------- Matrix 1

def matrix1(rows: list[dict]) -> str:
    full = [r for r in rows if not r["label_subsampled"] and r["n_requested"] >= 100]
    sel = pick_runs(full, n_cap=200)
    if not sel:
        return "# Matrix 1\n\nNo runs yet.\n"
    methods = sorted({r["method"] for r in sel}, key=_method_sort)
    tm = sorted({(r["task"], r["model"]) for r in sel})
    by = {(r["task"], r["model"], r["method"]): r for r in sel}
    hdr = "| task (k) | model | " + " | ".join(methods) + " |"
    lines = [hdr, "|---|---|" + "---|" * len(methods)]
    for task, model in tm:
        k = next(r["k"] for r in sel if r["task"] == task and r["model"] == model)
        cells = []
        for meth in methods:
            r = by.get((task, model, meth))
            if r is None:
                cells.append("—")
                continue
            note = ("" if r["n"] == 200 else f" (n={r['n']})") + ("" if r["complete"] else "*")
            cells.append(f"{fmt(r['auroc'])} / {fmt(r['ece'])} / {pct(r['cov_at_p95'])} / {pct(r['cov_at_p90'])} / "
                         f"{pct(r['accuracy'])} / {r['avg_calls_total']:g}{note}")
        lines.append(f"| {task} ({k}) | {model} | " + " | ".join(cells) + " |")
    cal = ["| task | model | method | ECE raw | ECE Platt | ECE isotonic | Brier raw | Brier Platt | "
           "cov@95 raw / Platt | cov@90 raw / Platt / iso | mean conf | distinct values |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(sel, key=lambda r: (r["task"], r["model"], _method_sort(r["method"]))):
        cal.append(f"| {r['task']} | {r['model']} | {r['method']} | {fmt(r['ece'])} | {fmt(r['ece_platt'])} | "
                   f"{fmt(r['ece_isotonic'])} | {fmt(r['brier'])} | {fmt(r['brier_platt'])} | "
                   f"{pct(r['cov_at_p95'])} / {pct(r['cov_at_p95_platt'])} | "
                   f"{pct(r['cov_at_p90'])} / {pct(r['cov_at_p90_platt'])} / {pct(r['cov_at_p90_isotonic'])} | "
                   f"{pct(r['mean_confidence'])} | {r['n_distinct']} |")
    for task, model in tm:
        plot_m1_overlay([r for r in sel if r["task"] == task and r["model"] == model], task, model)
    return ("# Matrix 1: confidence method × agent type\n\nGenerated by `python -m analysis.compare`. "
            "Cell = **AUROC / ECE / coverage@95% precision / coverage@90% precision / accuracy / calls per item** "
            "(calls include an answer call re-used from verbalized_numeric for p_true). "
            "Full label set, n = 200 unless noted; * = partial run.\n\n" + "\n".join(lines)
            + "\n\n## Raw vs post-hoc calibrated (2-fold cross-fit Platt / isotonic, no extra calls)\n\n"
            + "\n".join(cal) + "\n\nRisk–coverage overlays: `figures/m1_risk_coverage__<task>__<model>.png`.\n")


def plot_m1_overlay(rs: list[dict], task: str, model: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=150)
    _style(ax)
    lo = 1.0
    for r in sorted(rs, key=lambda r: _method_sort(r["method"])):
        curve = sorted(r["_curve"], key=lambda p: p["coverage"])
        if not curve:
            continue
        xs, ys = [p["coverage"] for p in curve], [p["precision"] for p in curve]
        lo = min(lo, min(ys))
        ax.plot(xs, ys, color=METHOD_COLOR.get(r["method"], INK_2), lw=2, marker="o", ms=4,
                label=f"{r['method']} (AUROC {fmt(r['auroc'])}, n={r['n']})")
    for t in (0.95, 0.90):
        ax.axhline(t, color=INK_2, ls=":", lw=1)
        ax.text(1.0, t + 0.004, f"{int(t * 100)}% precision", fontsize=7, color=INK_2, ha="right")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(max(0, lo - 0.03), 1.01)
    ax.set_xlabel("coverage (share of all items auto-approved at conf ≥ t)", color=INK, fontsize=9)
    ax.set_ylabel("precision of auto-approved items", color=INK, fontsize=9)
    ax.set_title(f"{task} / {model}: risk–coverage by confidence method", fontsize=10, color=INK)
    ax.legend(fontsize=7, frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"m1_risk_coverage__{task}__{model}.png")
    plt.close(fig)


# --------------------------------------------------------------------------- Matrix 2

M2_METRICS = ["accuracy", "mean_confidence", "auroc", "ece", "cov_at_p95", "cov_at_p90",
              "n_distinct", "invalid_rate", "confusability", "ece_platt"]


def matrix2_runs(rows: list[dict]) -> list[dict]:
    """Random-label-subset classifier runs (plus full tasks) with 50 <= n <= 100."""
    cand = [r for r in rows if r["agent_type"] == "classifier" and r["k"] is not None
            and r["selection"] == "random" and 50 <= r["n_requested"] <= 100]
    return pick_runs(cand, n_cap=100)


def add_pooled(agg: list[dict], sel: list[dict], keys: tuple[str, ...]) -> None:
    """a["pooled"]: metrics over the items of all subsets of a group pooled
    (more items; AUROC defined even when a single small-k subset has no errors)."""
    for a in agg:
        recs = []
        for r in sel:
            if all(r.get(c) == a.get(c) for c in keys):
                recs += _predictions()[r["run_id"]]
        conf = [x["confidence"] for x in recs]
        y = [bool(x["correct"]) for x in recs]
        have = [i for i, v in enumerate(conf) if v is not None]
        curve = M.risk_coverage_curve(conf, y)
        a["pooled"] = {
            "n": len(recs),
            "accuracy": (sum(y) / len(y)) if y else None,
            "auroc": M.auroc([conf[i] for i in have], [y[i] for i in have])[0] if have else None,
            "ece": M.ece([conf[i] for i in have], [y[i] for i in have]) if have else None,
            "cov90": M.coverage_at_precision(curve, 0.90)["coverage"],
            "cov95": M.coverage_at_precision(curve, 0.95)["coverage"],
        }


def matrix2(rows: list[dict]) -> tuple[str, list[dict]]:
    sel = matrix2_runs(rows)
    agg = aggregate_by_k(sel, M2_METRICS)
    if not agg:
        return "# Matrix 2\n\nNo runs yet.\n", []
    add_pooled(agg, sel, ("task", "method", "model", "k"))
    out = ["# Matrix 2: classifier by number of classes k\n",
           "Generated by `python -m analysis.compare`. Each Banking77 row with k < 77 aggregates S random label "
           "subsets (only the subset's labels are in the prompt, only items whose gold label is in "
           "the subset); cells are **mean [min–max] over subsets**. AUROC is undefined for a subset with no "
           "errors, so the AUROC cell says (m/S) when only m subsets have one. k=77 is full Banking77, k=150 is full "
           "CLINC150 (different dataset, in-scope only). Items per subset up to 100 (k=2 subsets have at most "
           "80 items). Confusability = mean pairwise cosine similarity of label-name embeddings (all-MiniLM-L6-v2). "
           "`*` = some runs partial.\n"]
    for (method, model) in sorted({(a["method"], a["model"]) for a in agg}, key=lambda x: (_method_sort(x[0]), x[1])):
        out.append(f"\n## {method} / {model}\n")
        out.append("| dataset | k | subsets | items/subset | accuracy | mean conf | AUROC | ECE | ECE (Platt) | "
                   "cov@95 | cov@90 | distinct conf values | invalid-label rate | confusability | "
                   "pooled: n / AUROC / ECE / cov@90 |")
        out.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for a in sorted([a for a in agg if a["method"] == method and a["model"] == model],
                        key=lambda a: (a["k"], a["task"])):
            out.append(
                f"| {a['task']} | {a['k']} | {a['n_subsets']}{'' if a['all_complete'] else '*'} | "
                f"{fmt_summary(a['items_per_subset'], nd=0)} | {fmt_summary(a['accuracy'], pct=True)} | "
                f"{fmt_summary(a['mean_confidence'], pct=True)} | {fmt_summary(a['auroc'])}"
                f"{'' if a['auroc']['n'] == a['n_subsets'] else ' (' + str(a['auroc']['n']) + '/' + str(a['n_subsets']) + ')'} | "
                f"{fmt_summary(a['ece'])} | {fmt_summary(a['ece_platt'])} | {fmt_summary(a['cov_at_p95'], pct=True)} | "
                f"{fmt_summary(a['cov_at_p90'], pct=True)} | {fmt_summary(a['n_distinct'], nd=1)} | "
                f"{fmt_summary(a['invalid_rate'], pct=True)} | {fmt_summary(a['confusability'])} | "
                f"{a['pooled']['n']} / {fmt(a['pooled']['auroc'])} / {fmt(a['pooled']['ece'])} / {pct(a['pooled']['cov90'])} |")
    out.append("\nPlots: `figures/m2_by_k.png`.\n")
    plot_m2(agg)
    return "\n".join(out), agg


def plot_m2(agg: list[dict]) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    # AUROC is plotted pooled over subsets (a single small-k subset often has
    # no errors, so its own AUROC is undefined); the rest are mean over subsets
    for a in agg:
        a["pooled_auroc"] = {"mean": a["pooled"]["auroc"], "min": a["pooled"]["auroc"],
                             "max": a["pooled"]["auroc"], "n": 1}
    panels = [("pooled_auroc", "AUROC (pooled over subsets)"), ("ece", "ECE (lower = better)"),
              ("cov_at_p90", "coverage @ 90% precision"), ("accuracy", "accuracy"),
              ("n_distinct", "distinct confidence values"), ("invalid_rate", "invalid-label rate")]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.2), dpi=150)
    models = sorted({a["model"] for a in agg})
    for ax, (key, title) in zip(axes.flat, panels):
        _style(ax)
        for (method, model) in sorted({(a["method"], a["model"]) for a in agg}, key=lambda x: (_method_sort(x[0]), x[1])):
            ls, mk = MODEL_STYLE[models.index(model) % len(MODEL_STYLE)]
            color = METHOD_COLOR.get(method, INK_2)
            for task, filled in (("banking77", True), ("clinc150", False)):
                pts = sorted([a for a in agg if a["method"] == method and a["model"] == model
                              and a["task"] == task and a[key]["mean"] is not None], key=lambda a: a["k"])
                if not pts:
                    continue
                xs = [a["k"] for a in pts]
                ys = [a[key]["mean"] for a in pts]
                err = [[y - a[key]["min"] for y, a in zip(ys, pts)], [a[key]["max"] - y for y, a in zip(ys, pts)]]
                ax.errorbar(xs, ys, yerr=err, color=color, ls=ls if filled else "none", marker=mk, ms=6,
                            mfc=color if filled else "white", lw=2, capsize=3, elinewidth=1,
                            label=f"{method} / {model}" + ("" if filled else " (CLINC150)"))
        ax.set_xscale("log")
        ax.set_xticks([2, 5, 10, 20, 40, 77, 150])
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.minorticks_off()
        ax.set_xlabel("number of classes k (log scale)", fontsize=8, color=INK)
        ax.set_title(title, fontsize=10, color=INK)
    h, lab = axes.flat[0].get_legend_handles_labels()
    for ax in axes.flat[1:]:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in lab:
                h.append(hh)
                lab.append(ll)
    fig.legend(h, lab, loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.suptitle("Matrix 2: confidence quality vs number of classes (mean over label subsets, bars = min–max; "
                 "hollow = CLINC150)", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0.08, 1, 0.96))
    fig.savefig(FIG_DIR / "m2_by_k.png")
    plt.close(fig)


# --------------------------------------------------------------------------- Matrix 3

M3_METRICS = M2_METRICS + ["pair_confusion"]
M3_KS = (10, 20)
SEL_ORDER = ["easy", "random", "hard"]


def _delta(x, y, pct_=False) -> str:
    if x is None or y is None:
        return "n/a"
    d = y - x
    return f"{100 * d:+.0f} pp" if pct_ else f"{d:+.3f}"


def matrix3(rows: list[dict]) -> tuple[str, list[dict]]:
    """Easy vs hard (vs random) label subsets at the same k, plus matched-accuracy
    comparison against Matrix 2's random-subset k-curve."""
    eh = pick_runs([r for r in rows if r["selection"] in ("easy", "hard") and 50 <= r["n_requested"] <= 100],
                   n_cap=100)
    if not eh:
        return "# Matrix 3\n\nNo easy/hard runs yet.\n", []
    rnd = matrix2_runs(rows)
    pairs = {(r["method"], r["model"]) for r in eh}
    sel = eh + [r for r in rnd if (r["method"], r["model"]) in pairs]
    keys = ("task", "method", "model", "k", "selection")
    agg = aggregate_by_k(sel, M3_METRICS, extra_keys=("selection",))
    add_pooled(agg, sel, keys)
    get = {tuple(a[c] for c in keys): a for a in agg}
    frozen = _frozen_label_sets("banking77") or {}

    out = ["# Matrix 3: easy vs hard label subsets at the same k\n",
           "Generated by `python -m analysis.compare`. Banking77, gpt-4.1-mini. For k = 10 and 20, **easy** subsets are labels "
           "that are rarely confused (and have dissimilar names) and **hard** subsets are labels that are often "
           "confused with each other, selected greedily by `analysis/label_sets.py` from the confusion statistics of all "
           "earlier gpt-4.1-mini Banking77 runs (+0.1 × label-name cosine as a tie-breaker), frozen in "
           "`tasks/label_sets/banking77.json`. The items those statistics came from are held out, so easy/hard "
           "subsets are scored on items never used to pick them. **random** = Matrix 2's random subsets (same k, "
           "same items/subset and round-robin class balance, but not held out). Same n = 100 items per subset "
           "(k=10: 10 per label, k=20: 5 per label). Cells = mean [min–max] over subsets; *pooled* = all items of "
           "the subsets of a cell pooled. Pair confusion = mean over label pairs of the pairwise confusion rate "
           "(from the frozen statistics; in-sample for random subsets). `*` = some runs partial.\n"]

    # label sets
    out.append("\n## Label sets\n")
    out.append("| set | mean pair confusion | pairs with errors | name cosine | labels |")
    out.append("|---|---|---|---|---|")
    for name, s in sorted((frozen.get("sets") or {}).items(), key=lambda kv: (kv[1]["k"], kv[1]["selection"], kv[1]["subset"])):
        out.append(f"| {name} | {s['mean_pair_confusion_rate']:.4f} | {s['pairs_with_errors']} | "
                   f"{s['mean_pair_cosine']:.3f} | {', '.join(s['labels'])} |")

    methods = sorted(pairs, key=lambda x: (_method_sort(x[0]), x[1]))
    for method, model in methods:
        out.append(f"\n## {method} / {model}\n")
        out.append("| k | subsets | selection | items/subset | accuracy | mean conf | AUROC | ECE | ECE (Platt) | cov@95 | "
                   "cov@90 | distinct conf values | invalid-label rate | pair confusion | name cosine | "
                   "pooled: n / acc / AUROC / ECE / cov@90 |")
        out.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for k in M3_KS:
            for s in SEL_ORDER:
                a = get.get(("banking77", method, model, k, s))
                if a is None:
                    out.append(f"| {k} | — | {s} | not run |" + " |" * 12)
                    continue
                p = a["pooled"]
                out.append(
                    f"| {k} | {a['n_subsets']}{'' if a['all_complete'] else '*'} | **{s}** | "
                    f"{fmt_summary(a['items_per_subset'], nd=0)} | {fmt_summary(a['accuracy'], pct=True)} | "
                    f"{fmt_summary(a['mean_confidence'], pct=True)} | {fmt_summary(a['auroc'])}"
                    f"{'' if a['auroc']['n'] == a['n_subsets'] else ' (' + str(a['auroc']['n']) + '/' + str(a['n_subsets']) + ')'} | "
                    f"{fmt_summary(a['ece'])} | {fmt_summary(a['ece_platt'])} | {fmt_summary(a['cov_at_p95'], pct=True)} | "
                    f"{fmt_summary(a['cov_at_p90'], pct=True)} | {fmt_summary(a['n_distinct'], nd=1)} | "
                    f"{fmt_summary(a['invalid_rate'], pct=True)} | {fmt_summary(a['pair_confusion'], nd=4)} | "
                    f"{fmt_summary(a['confusability'])} | {p['n']} / {pct(p['accuracy'])} / {fmt(p['auroc'])} / "
                    f"{fmt(p['ece'])} / {pct(p['cov90'])} |")

    # effect sizes: easy -> hard at fixed k vs random k -> k
    out.append("\n## Effect size: label confusability at fixed k vs number of classes k\n")
    out.append("Differences of the subset means (pooled AUROC). *easy→hard* holds k fixed; *random k→k'* "
               "is Matrix 2's k effect on random subsets (77 = full Banking77).\n")
    out.append("| method | metric | easy→hard @k=10 | easy→hard @k=20 | random 10→20 | random 10→40 | random 10→77 |")
    out.append("|---|---|---|---|---|---|---|")
    flat = []
    for method, model in methods:
        g = lambda k, s: get.get(("banking77", method, model, k, s))  # noqa: E731
        rk = {k: g(k, "random") for k in (10, 20, 40, 77)}
        for key, label, is_pct in (("accuracy", "accuracy", True), ("ece", "ECE", False),
                                   ("cov_at_p90", "cov@90", True), ("cov_at_p95", "cov@95", True),
                                   ("pooled_auroc", "AUROC (pooled)", False)):
            def val(a, key=key):
                if a is None:
                    return None
                return a["pooled"]["auroc"] if key == "pooled_auroc" else a[key]["mean"]
            cells = [_delta(val(g(k, "easy")), val(g(k, "hard")), is_pct) for k in M3_KS]
            cells += [_delta(val(rk[10]), val(rk[k2]), is_pct) for k2 in (20, 40, 77)]
            out.append(f"| {method} | {label} | " + " | ".join(cells) + " |")
            flat.append({"method": method, "model": model, "metric": label,
                         **{f"easy_to_hard_k{k}": (None if val(g(k, 'easy')) is None or val(g(k, 'hard')) is None
                                                   else val(g(k, 'hard')) - val(g(k, 'easy'))) for k in M3_KS},
                         **{f"random_k10_to_k{k2}": (None if val(rk[10]) is None or val(rk[k2]) is None
                                                     else val(rk[k2]) - val(rk[10])) for k2 in (20, 40, 77)}})

    # matched accuracy against the random-subset k-curve (incl. CLINC150)
    out.append("\n## Matched accuracy: easy/hard cells vs the random-subset cell with the closest accuracy\n")
    out.append("Does a hard k=10 subset look like a random subset at larger k with the same accuracy? "
               "Candidates: every Matrix 2 cell of the same method/model (Banking77 random subsets at "
               "k = 2…77 and CLINC150 at k = 150). Accuracy and ECE / coverage are subset means.\n")
    out.append("| method | cell | accuracy | ECE | cov@90 | cov@95 | AUROC (pooled) | closest random cell | its accuracy | "
               "its ECE | its cov@90 | its cov@95 | its AUROC (pooled) |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    rnd_agg = aggregate_by_k(rnd, M2_METRICS)
    add_pooled(rnd_agg, rnd, ("task", "method", "model", "k"))
    for method, model in methods:
        cands = [c for c in rnd_agg if c["method"] == method and c["model"] == model and c["accuracy"]["mean"] is not None]
        for k in M3_KS:
            for s in ("easy", "hard"):
                a = get.get(("banking77", method, model, k, s))
                if a is None or not cands:
                    continue
                c = min(cands, key=lambda c: abs(c["accuracy"]["mean"] - a["accuracy"]["mean"]))
                out.append(f"| {method} | {s} k={k} | {pct(a['accuracy']['mean'])} | {fmt(a['ece']['mean'])} | "
                           f"{pct(a['cov_at_p90']['mean'])} | {pct(a['cov_at_p95']['mean'])} | {fmt(a['pooled']['auroc'])} | "
                           f"{c['task']} random k={c['k']} | {pct(c['accuracy']['mean'])} | {fmt(c['ece']['mean'])} | "
                           f"{pct(c['cov_at_p90']['mean'])} | {pct(c['cov_at_p95']['mean'])} | {fmt(c['pooled']['auroc'])} |")
    out.append("\nPlot: `figures/m3_easy_hard.png`.\n")
    plot_m3(agg, rnd_agg, methods)
    return "\n".join(out), flat


SEL_STYLE = {"easy": ("v", "white"), "hard": ("^", None)}  # marker, face (None = method color)


def plot_m3(agg: list[dict], rnd_agg: list[dict], methods: list[tuple[str, str]]) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    panels = [("accuracy", "accuracy"), ("ece", "ECE (lower = better)"), ("cov_at_p90", "coverage @ 90% precision")]
    fig, axes = plt.subplots(len(panels), len(methods), figsize=(3.0 * len(methods), 7.6), dpi=150,
                             sharey="row", squeeze=False)
    for j, (method, model) in enumerate(methods):
        color = METHOD_COLOR.get(method, INK_2)
        for i, (key, title) in enumerate(panels):
            ax = axes[i][j]
            _style(ax)
            pts = sorted([a for a in rnd_agg if a["method"] == method and a["model"] == model
                          and a["task"] == "banking77" and a[key]["mean"] is not None], key=lambda a: a["k"])
            if pts:
                ax.plot([a["k"] for a in pts], [a[key]["mean"] for a in pts], color=color, lw=2, alpha=0.45,
                        marker="o", ms=4, label="random subsets (Matrix 2)")
            for s, (mk, face) in SEL_STYLE.items():
                q = sorted([a for a in agg if a["method"] == method and a["model"] == model and a["selection"] == s
                            and a[key]["mean"] is not None], key=lambda a: a["k"])
                if not q:
                    continue
                xs = [a["k"] * (0.93 if s == "easy" else 1.07) for a in q]
                ys = [a[key]["mean"] for a in q]
                err = [[y - a[key]["min"] for y, a in zip(ys, q)], [a[key]["max"] - y for y, a in zip(ys, q)]]
                ax.errorbar(xs, ys, yerr=err, color=color, ls="none", marker=mk, ms=8, mfc=face or color,
                            mec=color, mew=1.5, capsize=3, elinewidth=1, label=f"{s} subsets")
            ax.set_xscale("log")
            ax.set_xticks([2, 5, 10, 20, 40, 77])
            ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
            ax.minorticks_off()
            if i == 0:
                ax.set_title(method, fontsize=10, color=INK)
            if j == 0:
                ax.set_ylabel(title, fontsize=9, color=INK)
            if i == len(panels) - 1:
                ax.set_xlabel("k (log scale)", fontsize=8, color=INK)
    h, lab = axes[0][0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.suptitle("Matrix 3: easy vs hard label subsets at k = 10, 20 vs random subsets over k "
                 "(Banking77, gpt-4.1-mini; bars = min–max over subsets)", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(FIG_DIR / "m3_easy_hard.png")
    plt.close(fig)


# --------------------------------------------------------------------------- main

def spend_md() -> str:
    s = pricing.cache_spend(ROOT / "cache")
    lines = ["| model | calls | input tokens | output tokens | USD |", "|---|---|---|---|---|"]
    for m, d in sorted(s.items()):
        lines.append(f"| {m} | {d['calls']} | {d['input_tokens']:,} | {d['output_tokens']:,} | "
                     f"{'unknown price' if d['usd'] is None else f'${d['usd']:.3f}'} |")
    return ("\n## API usage over all cached calls (pricing.py list prices; Gemini = free tier)\n\n"
            + "\n".join(lines) + "\n")


def main() -> None:
    rows = [row_from(d) for d in store.load_runs()]  # sorted by run_id
    rows.sort(key=lambda r: (r["agent_type"] or "", r["task"], r["k"] or 0, r["subset_id"] or 0,
                             r["method"], r["model"], r["n"]))
    if not rows:
        print(f"No runs found in {store.RESULTS_DIR / store.RUNS}.")
        return
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    with (PAPER_DIR / "comparison.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    md = ["| " + " | ".join(COLUMNS) + " |", "|" + "---|" * len(COLUMNS)]
    md += ["| " + " | ".join(fmt(r[c]) for c in COLUMNS) + " |" for r in rows]
    (PAPER_DIR / "comparison.md").write_text(
        "# Comparison across runs\n\nGenerated by `python -m analysis.compare`. "
        "cov_at_p95 = share of all items auto-approvable while keeping precision >= 95% "
        "(thr = confidence threshold). See matrix1.md / matrix2.md for the matrices.\n\n"
        + "\n".join(md) + "\n" + spend_md(), encoding="utf-8")
    m1 = matrix1(rows)
    (PAPER_DIR / "matrix1.md").write_text(m1, encoding="utf-8")
    m2, agg = matrix2(rows)
    (PAPER_DIR / "matrix2.md").write_text(m2, encoding="utf-8")
    flat = []
    for a in agg:
        d = {k: a[k] for k in ("task", "method", "model", "k", "n_subsets", "all_complete")}
        for m in M2_METRICS + ["items_per_subset"]:
            for s in ("mean", "min", "max"):
                d[f"{m}_{s}"] = a[m][s]
        for m in ("n", "auroc", "ece", "cov90"):
            d[f"pooled_{m}"] = a["pooled"][m]
        flat.append(d)
    if flat:
        with (PAPER_DIR / "matrix2.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(flat[0]))
            w.writeheader()
            w.writerows(flat)
    m3, m3_flat = matrix3(rows)
    (PAPER_DIR / "matrix3.md").write_text(m3, encoding="utf-8")
    if m3_flat:
        with (PAPER_DIR / "matrix3.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(m3_flat[0]))
            w.writeheader()
            w.writerows(m3_flat)
    print(m1)
    print(m2)
    print(m3)
    print(spend_md())
    print(f"Wrote comparison.md/.csv, matrix1.md, matrix2.md/.csv, matrix3.md/.csv and figures/ in {PAPER_DIR} ({len(rows)} runs)")


if __name__ == "__main__":
    main()
