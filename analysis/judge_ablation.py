"""Judge ablation: is the cross-model judge's gain over the self-judge INDEPENDENCE or judge STRENGTH?

    python -m analysis.judge_ablation

llm_judge (self-judge) = the answering model rates its own VN answer; llm_judge_x = DeepSeek-V3.2 rates every
model's answer (stronger than all of them). This module compares both with llm_judge_by_<judge> runs (same
prompt, judge never sees gold, same items and same VN answers) where the judge is one of the four study models,
so each pair differs from the self-judge in judge model / family / strength in a known way.

For every judge -> answerer pair and each task-type row (+ pooled): paired AUROC and coverage@95 difference vs
the answerer's self-judge, with the map's pooled analysis (analysis/map_pool.pooled_vs_reference: two-stage
cluster bootstrap over cells and items, the map's per-cell paired item draws). The DeepSeek judge is computed
on the same cells as a reference. Pairs are then grouped into design cells (same / cross family x judge
stronger / weaker-or-similar than the answerer; strength = the size order Llama-8B < Qwen3-30B < Llama-70B <
Qwen3-235B). Finally a per-(pair, task) regression of the AUROC gain on a cross-family indicator and the
judge-minus-answerer accuracy on that task (strength gap), with a cluster bootstrap over benchmarks.

Outputs: reports/judge_ablation.md, reports/judge_ablation.csv, reports/figures/judge_ablation_gain_vs_gap.png.
No API calls.
"""

from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from analysis import explore as E
from analysis import map as M
from analysis import map_pool as PL
from analysis.aggregate import drop_superseded, pick_runs
from analysis.diagnostics import MODELS as DIAG
from methods.llm_judge import JUDGE_BY_MODELS

PAPER_DIR = M.PAPER_DIR
SELF, XJ = "llm_judge", "llm_judge_x"
SHORT_MODEL = {"llama8b": "Llama-3.1-8B", "qwen30b": "Qwen3-30B", "llama70b": "Llama-3.3-70B", "qwen235b": "Qwen3-235B"}
RANK = {"Llama-3.1-8B": 0, "Qwen3-30B": 1, "Llama-3.3-70B": 2, "Qwen3-235B": 3}
FAMILY = {"Llama-3.1-8B": "Llama", "Llama-3.3-70B": "Llama", "Qwen3-30B": "Qwen", "Qwen3-235B": "Qwen"}
# (judge, answerer), in the priority order they were run (first 7 = the requested core grid, rest = extras)
PAIRS = [("llama70b", "llama8b"), ("qwen235b", "qwen30b"), ("qwen235b", "llama8b"), ("llama70b", "qwen30b"),
         ("llama70b", "qwen235b"), ("qwen30b", "llama70b"), ("llama8b", "qwen235b"),
         ("qwen235b", "llama70b"), ("llama8b", "llama70b"), ("qwen30b", "qwen235b"), ("llama8b", "qwen30b")]
DESIGNS = ["same family, stronger judge", "cross family, stronger judge", "cross family, similar/weaker judge",
           "same family, weaker judge"]
B_REG = 4000
SEED = 20261103


def jkey(j: str) -> str:
    return f"llm_judge_by_{j}"


def design_of(j: str, a: str) -> str:
    jm, am = SHORT_MODEL[j], SHORT_MODEL[a]
    same = FAMILY[jm] == FAMILY[am]
    strong = RANK[jm] > RANK[am]
    if same:
        return DESIGNS[0] if strong else DESIGNS[3]
    return DESIGNS[1] if strong else DESIGNS[2]


def bench_of(task: str) -> str:
    return task[:-5] if task.endswith("-flip") else task


# =========================================================================== data
def build_cells() -> tuple[list[dict], list[str]]:
    rows = E.load_run_rows()
    keep_m = {"verbalized_numeric", SELF, XJ, *[jkey(j) for j in JUDGE_BY_MODELS]}
    full = drop_superseded([r for r in rows if not r["label_subsampled"] and r["n_requested"] >= 100])
    sel = [r for r in pick_runs(full, n_cap=M.N_CAP)
           if r["variant"] in M.ROW_OF and r["model"] in M.MODEL_FULL.values() and r["method"] in keep_m]
    units = E.load_units(sel)
    by: dict[tuple[str, str], dict[str, dict]] = {}
    for r in sel:
        by.setdefault((r["variant"], DIAG[r["model"]]), {})[r["method"]] = r
    lp, problems, cells = defaultdict(bool), [], []
    for i, key in enumerate(sorted(by, key=lambda k: (M.TASK_ORDER.index(k[0]), M.MODEL_ORDER.index(k[1])))):
        runs = by[key]
        nval = {m: sum(not math.isnan(u[2]) for u in units[r["run_id"]]) for m, r in runs.items()}
        top = max(nval.values())
        ok = {m: r for m, r in runs.items() if nval[m] >= 0.8 * top}
        for m in set(runs) - set(ok):
            problems.append(f"{key[0]} / {key[1]} / {m}: partial run dropped")
        if SELF not in ok or len(ok) < 2:
            continue
        res = M.analyse_cell({m: units[r["run_id"]] for m, r in ok.items()}, M.SEED + i, lp, defaultdict(float))
        cells.append({"task": key[0], "row": M.ROW_OF[key[0]], "model": key[1], "methods": list(ok), **res})
    return cells, problems


def pseudo(cells: list[dict], pairs: list[tuple[str, str]], with_ds: bool = True) -> list[dict]:
    """One pseudo-cell per (judge, answerer, task) with methods self / judge / ds (paired draws of that cell)."""
    out = []
    for j, a in pairs:
        for c in cells:
            if c["model"] != SHORT_MODEL[a] or jkey(j) not in c["methods"]:
                continue
            ms = {"self": SELF, "judge": jkey(j)}
            if with_ds and XJ in c["methods"]:
                ms["ds"] = XJ
            out.append({"row": c["row"], "task": c["task"], "judge": j, "answerer": a,
                        "points": {k: {n: c["points"][k].get(m) for n, m in ms.items()} for k in M.METRICS},
                        "draws": {k: {n: c["draws"][k][m] for n, m in ms.items() if m in c["draws"][k]} for k in M.METRICS},
                        "cost": {}})
    return out


def pooled(cs: list[dict], k: str, seed: int) -> dict | None:
    cs = [c for c in cs if c["points"][k].get("judge") is not None and c["points"][k].get("self") is not None]
    if not cs:
        return None
    ms = ["self", "judge", "ds"]
    P, D, Cst = PL.cell_arrays(cs, k, ms)
    res = PL.pooled_vs_reference(P, D, Cst, ms, ref="self", tl=None, seed=seed, run_min=0.0)
    st = res["stats"]
    out = {"n_cells": len(cs), "self": st["self"]["mean"], "judge": st["judge"]["mean"], "d": st["judge"]["d"],
           "lo": st["judge"]["lo"], "hi": st["judge"]["hi"]}
    if "ds" in st:
        out.update({"ds": st["ds"]["mean"], "d_ds": st["ds"]["d"], "lo_ds": st["ds"]["lo"], "hi_ds": st["ds"]["hi"],
                    "n_ds": st["ds"]["n_both"]})
    return out


# =========================================================================== regression
def ols(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.linalg.lstsq(X, y, rcond=None)[0]


def regression(recs: list[dict], specs: dict[str, list[str]], seed: int = SEED) -> dict[str, dict]:
    """recs: per (pair, task) {gain, cross, gap, self_auroc, bench}. Cluster bootstrap over benchmarks."""
    rng = np.random.default_rng(seed)
    benches = sorted({r["bench"] for r in recs})
    idx_of = {b: [i for i, r in enumerate(recs) if r["bench"] == b] for b in benches}
    y = np.array([r["gain"] for r in recs])
    out = {}
    for name, cols in specs.items():
        X = np.column_stack([np.ones(len(recs))] + [[float(r[c]) for r in recs] for c in cols])
        beta = ols(X, y)
        draws = []
        for _ in range(B_REG):
            pick = rng.integers(0, len(benches), len(benches))
            ii = [i for p in pick for i in idx_of[benches[p]]]
            Xb, yb = X[ii], y[ii]
            if np.linalg.matrix_rank(Xb) < X.shape[1]:
                continue
            draws.append(ols(Xb, yb))
        draws = np.array(draws)
        lo, hi = np.percentile(draws, [2.5, 97.5], axis=0)
        p = [float(min(1.0, 2 * min((draws[:, j] <= 0).mean(), (draws[:, j] >= 0).mean()))) for j in range(X.shape[1])]
        out[name] = {"cols": ["intercept"] + cols, "beta": beta, "lo": lo, "hi": hi, "p": p, "n": len(recs),
                     "r2": float(1 - ((y - X @ beta) ** 2).sum() / ((y - y.mean()) ** 2).sum())}
    return out


# =========================================================================== output
def f(x, nd=3, sign=False) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def ci(s: dict | None, d="d", lo="lo", hi="hi") -> str:
    if not s or d not in s:
        return "n/a"
    return f"{f(s[d], 3, True)} [{f(s[lo], 3, True)}, {f(s[hi], 3, True)}]"


def make_figure(recs: list[dict], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"same": "#2a6fbb", "cross": "#d9822b"}
    fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=150)
    for fam, lab in (("same", "same family"), ("cross", "cross family")):
        pts = [(r["gap"], r["gain"]) for r in recs if (r["cross"] == 1) == (fam == "cross")]
        if not pts:
            continue
        x, y = np.array(pts).T
        ax.scatter(x, y, s=22, color=col[fam], alpha=0.75, edgecolor="white", linewidth=0.6, label=f"{lab} (n={len(x)})")
        if len(x) > 3 and np.ptp(x) > 0:
            b = np.polyfit(x, y, 1)
            xs = np.linspace(x.min(), x.max(), 20)
            ax.plot(xs, np.polyval(b, xs), color=col[fam], lw=2)
    ax.axhline(0, color="#888", lw=0.8)
    ax.axvline(0, color="#888", lw=0.8, ls=":")
    ax.set_xlabel("judge accuracy - answerer accuracy on the task (strength gap)")
    ax.set_ylabel("AUROC gain over the answerer's self-judge")
    ax.set_title("Judge gain vs judge strength, by family", fontsize=11, loc="left")
    ax.grid(True, color="#e5e5e5", lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc="best")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    cells, problems = build_cells()
    by_ct = {(c["task"], c["model"]): c for c in cells}
    csv_rows: list[dict] = []
    present = [(j, a) for j, a in PAIRS if any(jkey(j) in c["methods"] and c["model"] == SHORT_MODEL[a] for c in cells)]
    # ---- coverage / skipped
    cov_lines, skipped = [], []
    for j, a in present:
        have = {c["task"] for c in cells if c["model"] == SHORT_MODEL[a] and jkey(j) in c["methods"]}
        miss = [t for t in M.TASK_ORDER if t not in have]
        cov_lines.append(f"| {SHORT_MODEL[j]} -> {SHORT_MODEL[a]} | {len(have)} | {', '.join(miss) or 'none'} |")
    for a in SHORT_MODEL:
        selfs = {c["task"] for c in cells if c["model"] == SHORT_MODEL[a]}
        for t in M.TASK_ORDER:
            if t not in selfs:
                skipped.append(f"{t} / {SHORT_MODEL[a]}")
    rows_order = list(M.ROWS) + [M.POOLED]
    # ---- per pair x row
    pair_tabs = {k: [] for k in M.METRICS}
    seed = PL.POOL_SEED
    for pi, (j, a) in enumerate(present):
        pcs = pseudo(cells, [(j, a)])
        for k in M.METRICS:
            line = {"pair": f"{SHORT_MODEL[j]} -> {SHORT_MODEL[a]}", "design": design_of(j, a)}
            for ri, row in enumerate(rows_order):
                cs = [c for c in pcs if row == M.POOLED or c["row"] == row]
                s = pooled(cs, k, seed + 100 * pi + ri)
                line[row] = s
                if s:
                    csv_rows.append({"level": "pair_row", "metric": k, "judge": SHORT_MODEL[j], "answerer": SHORT_MODEL[a],
                                     "design": design_of(j, a), "row": row, "n_cells": s["n_cells"], "self": s["self"],
                                     "judge_value": s["judge"], "diff": s["d"], "lo": s["lo"], "hi": s["hi"],
                                     "ds_value": s.get("ds"), "ds_diff": s.get("d_ds"), "ds_lo": s.get("lo_ds"),
                                     "ds_hi": s.get("hi_ds")})
            pair_tabs[k].append(line)
    # ---- design cells (pooled over all rows)
    design_res = {}
    for di, d in enumerate(DESIGNS):
        prs = [(j, a) for j, a in present if design_of(j, a) == d]
        if not prs:
            continue
        pcs = pseudo(cells, prs)
        for k in M.METRICS:
            s = pooled(pcs, k, seed + 5000 + 10 * di + (k == "auroc"))
            design_res[(d, k)] = (s, prs)
            if s:
                csv_rows.append({"level": "design", "metric": k, "design": d, "row": M.POOLED, "n_cells": s["n_cells"],
                                 "pairs": "; ".join(f"{SHORT_MODEL[j]}->{SHORT_MODEL[a]}" for j, a in prs),
                                 "self": s["self"], "judge_value": s["judge"], "diff": s["d"], "lo": s["lo"], "hi": s["hi"],
                                 "ds_value": s.get("ds"), "ds_diff": s.get("d_ds"), "ds_lo": s.get("lo_ds"), "ds_hi": s.get("hi_ds")})
    # same-vs-cross at equal strength, and stronger-vs-weaker within cross, as paired contrasts of design pools
    # ---- per-cell records + regression
    recs = []
    for pc in pseudo(cells, present, with_ds=False):
        j, a, t = pc["judge"], pc["answerer"], pc["task"]
        g = pc["points"]["auroc"]["judge"] - pc["points"]["auroc"]["self"] if None not in (
            pc["points"]["auroc"]["judge"], pc["points"]["auroc"]["self"]) else None
        jc, ac = by_ct.get((t, SHORT_MODEL[j])), by_ct.get((t, SHORT_MODEL[a]))
        if g is None or jc is None or ac is None:
            continue
        gap = jc["info"][SELF]["accuracy"] - ac["info"][SELF]["accuracy"]
        recs.append({"judge": SHORT_MODEL[j], "answerer": SHORT_MODEL[a], "task": t, "row": pc["row"], "bench": bench_of(t),
                     "design": design_of(j, a), "gain": g, "cross": int(FAMILY[SHORT_MODEL[j]] != FAMILY[SHORT_MODEL[a]]),
                     "gap": gap, "self_auroc": pc["points"]["auroc"]["self"],
                     "judge_acc": jc["info"][SELF]["accuracy"], "answerer_acc": ac["info"][SELF]["accuracy"]})
        csv_rows.append({"level": "cell", "metric": "auroc", "judge": SHORT_MODEL[j], "answerer": SHORT_MODEL[a],
                         "design": design_of(j, a), "row": pc["row"], "task": t, "self": pc["points"]["auroc"]["self"],
                         "judge_value": pc["points"]["auroc"]["judge"], "diff": g, "strength_gap_acc": gap,
                         "cross_family": recs[-1]["cross"]})
    specs = {"gain ~ cross": ["cross"], "gain ~ strength gap": ["gap"], "gain ~ cross + strength gap": ["cross", "gap"],
             "gain ~ cross + strength gap + answerer self-judge AUROC": ["cross", "gap", "self_auroc"]}
    reg = regression(recs, specs) if len(recs) > 10 else {}
    for name, r in reg.items():
        for c, b, lo, hi, p in zip(r["cols"], r["beta"], r["lo"], r["hi"], r["p"]):
            csv_rows.append({"level": "regression", "metric": "auroc", "design": name, "row": c, "n_cells": r["n"],
                             "diff": float(b), "lo": float(lo), "hi": float(hi), "p": p, "r2": r["r2"]})
    sub = {}
    for fam in (0, 1):
        rs = [r for r in recs if r["cross"] == fam]
        if len(rs) > 8:
            sub[fam] = (len(rs), E.spearman([r["gap"] for r in rs], [r["gain"] for r in rs]))
    make_figure(recs, PAPER_DIR / "figures" / "judge_ablation_gain_vs_gap.png")
    M.write_csv(PAPER_DIR / "judge_ablation.csv", csv_rows)
    # ---- markdown
    md = ["# Judge ablation: independence or strength?", "",
          "Generated by `python -m analysis.judge_ablation` from results/runs.csv + predictions.parquet (no API calls). "
          "Self-judge = `llm_judge` (the answering model rates its own VN answer); `llm_judge_by_<judge>` = the same "
          "prompt, same VN answers, same items, with one of the study models as judge (never sees gold); DeepSeek = "
          "`llm_judge_x` (DeepSeek-V3.2, stronger than every answerer). All differences are judge minus the answerer's "
          "self-judge, pooled with the practitioner map's two-stage cluster bootstrap (cells, then paired item draws; "
          f"{PL.POOL_B} resamples, 95% percentile CI). A difference is a mean over cells; rows with 1-4 cells have wide CIs.", "",
          "Strength order used for design cells: Llama-3.1-8B < Qwen3-30B-A3B < Llama-3.3-70B < Qwen3-235B. "
          "The strength gap in the regression is the judge model's minus the answerer's own accuracy on that task "
          "(VN answers), so it is task-specific.", "",
          "## Coverage", "", "| pair | tasks run | tasks without a run |", "|---|---|---|", *cov_lines, "",
          "Cells without a verbalized_numeric answer (no self-judge either) are absent for every pair: "
          + (", ".join(skipped) or "none") + ".", ""]
    if problems:
        md += ["Data notes: " + "; ".join(problems), ""]
    md += ["## Design cells", "",
           "Pooled over every task row. Self = mean metric of the answerers' self-judges on the same cells; Judge = the "
           "ablation judge; DeepSeek = llm_judge_x on those same cells (reference).", ""]
    for k in M.METRICS:
        md += [f"### {M.METRIC_NAME[k]}", "", "| design cell | pairs | cells | self-judge | judge | judge - self [95% CI] | "
               "DeepSeek - self [95% CI] |", "|---|---|---|---|---|---|---|"]
        for d in DESIGNS:
            if (d, k) not in design_res or design_res[(d, k)][0] is None:
                continue
            s, prs = design_res[(d, k)]
            md.append(f"| {d} | {', '.join(f'{SHORT_MODEL[j]}->{SHORT_MODEL[a]}' for j, a in prs)} | {s['n_cells']} | "
                      f"{f(s['self'])} | {f(s['judge'])} | {ci(s)} | {ci(s, 'd_ds', 'lo_ds', 'hi_ds')} |")
        md.append("")
    md += ["## Regression of the per-cell AUROC gain", "",
           f"{len(recs)} (pair, task) cells (the DeepSeek judge is excluded: no answers of its own to measure a strength gap). "
           f"OLS; 95% CIs from a cluster bootstrap over benchmarks ({B_REG} resamples; a benchmark and its A/B-flip twin "
           "are one cluster); p = bootstrap two-sided.", "",
           "| model | term | coefficient | 95% CI | p | R2 |", "|---|---|---|---|---|---|"]
    for name, r in reg.items():
        for c, b, lo, hi, p in zip(r["cols"], r["beta"], r["lo"], r["hi"], r["p"]):
            md.append(f"| {name} | {c} | {b:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {p:.3f} | {r['r2']:.2f} |")
    md += ["", "Gap in accuracy points: a coefficient of 0.10 means +0.10 AUROC gain per +1.00 (100 points) of strength "
           "gap; multiply by the typical gap (about 0.1-0.3) to read effect sizes. cross = 1 for a different family "
           "from the answerer.", ""]
    both = reg.get("gain ~ cross + strength gap")
    if both:
        c_sig = both["lo"][1] > 0 or both["hi"][1] < 0
        g_sig = both["lo"][2] > 0 or both["hi"][2] < 0
        md += ["**Reading.** With both terms in the model, the cross-family coefficient is "
               f"{both['beta'][1]:+.3f} [{both['lo'][1]:+.3f}, {both['hi'][1]:+.3f}] "
               f"({'distinguishable from' if c_sig else 'not distinguishable from'} 0) and the strength-gap coefficient is "
               f"{both['beta'][2]:+.3f} [{both['lo'][2]:+.3f}, {both['hi'][2]:+.3f}] "
               f"({'distinguishable from' if g_sig else 'not distinguishable from'} 0). "
               + ("The gain tracks judge strength, not independence." if g_sig and not c_sig else
                  "Both matter." if g_sig and c_sig else "Independence matters more than strength." if c_sig else
                  "Neither is clearly separated from 0 here."), ""]
    for fam, (n, rho) in sub.items():
        md.append(f"- Spearman(gain, strength gap) within {'cross' if fam else 'same'}-family cells: rho = {rho:+.2f} (n = {n}).")
    md += ["", "![gain vs gap](figures/judge_ablation_gain_vs_gap.png)", ""]
    for k in M.METRICS:
        md += [f"## Per pair, by task row: {M.METRIC_NAME[k]} (judge - self-judge [95% CI]; DeepSeek on the same cells in brackets)", "",
               "| pair (design) | " + " | ".join(rows_order) + " |", "|---|" + "---|" * len(rows_order)]
        for line in pair_tabs[k]:
            cells_md = []
            for row in rows_order:
                s = line[row]
                cells_md.append("n/a" if not s else f"{ci(s)} (DS {f(s.get('d_ds'), 3, True)}; n={s['n_cells']})")
            md.append(f"| {line['pair']} ({line['design']}) | " + " | ".join(cells_md) + " |")
        md.append("")
    (PAPER_DIR / "judge_ablation.md").write_text("\n".join(md), encoding="utf-8")
    print("wrote reports/judge_ablation.md, judge_ablation.csv, figures/judge_ablation_gain_vs_gap.png")
    for name, r in reg.items():
        print(name, [(c, round(float(b), 3), f"[{lo:+.3f},{hi:+.3f}]") for c, b, lo, hi in zip(r["cols"], r["beta"], r["lo"], r["hi"])])
    for d in DESIGNS:
        for k in M.METRICS:
            if (d, k) in design_res and design_res[(d, k)][0]:
                print(d, k, ci(design_res[(d, k)][0]), "DS", ci(design_res[(d, k)][0], "d_ds", "lo_ds", "hi_ds"))


if __name__ == "__main__":
    main()
