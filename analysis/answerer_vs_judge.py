"""Small answerer + strong judge (A) versus the big model answering and scoring itself (B).

    python -m analysis.answerer_vs_judge

No API calls: built from results/runs.csv + predictions.parquet (the per-task caches' stored form).

Systems (one per task cell, all on the SAME resampled items, so every difference is a paired difference)
- B ("big self"): a big model (Llama-3.3-70B / Qwen3-235B) answering with its own confidence method: token
  logprobs (TL), its best no-logprob method (picked per big model and task group by pooled coverage@95 over
  the group's tasks, among methods run on every task of the group; a slightly optimistic pick for B, so the
  verdict is conservative towards B), or any other cached method (all in the CSV).
- A ("small + judge"): a small model's verbalized-numeric (VN) answer, scored by a stronger judge = the
  judge-ablation runs llm_judge_by_<judge> (Llama-3.3-70B / Qwen3-235B) or llm_judge_x (DeepSeek-V3.2).
- B+DS: the big model's VN answer scored by DeepSeek-V3.2 (llm_judge_x on the big answerer).

Metrics: accuracy of the answer, AUROC, coverage@95 / @90 precision (analysis.uncertainty.weighted_metrics:
the repo's rule, same as the practitioner map), cost per 1,000 items = answer + confidence, from the stored
usage and harness.pricing. Rows are pooled over tasks like analysis.map_pool (two-stage cluster bootstrap:
tasks, then paired item draws; 4000 resamples, 95% percentile CI). Task groups: short answer
(classification, extraction, judging) vs long answer (code, bfcl_mt, when2call).

Outputs: reports/answerer_vs_judge.md, reports/answerer_vs_judge.csv, reports/figures/answerer_vs_judge_pareto.png.
"""

from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from analysis import explore as E
from analysis import map as M
from analysis import map_pool as PL
from analysis import uncertainty as U
from analysis.aggregate import drop_superseded, pick_runs
from analysis.diagnostics import MODELS as DIAG
from methods.llm_judge import JUDGE_BY_MODELS

PAPER_DIR = M.PAPER_DIR
B_DRAWS = M.B
SEED = 20261108
BIG = ["Llama-3.3-70B", "Qwen3-235B"]
SMALL = ["Llama-3.1-8B", "Qwen3-30B"]
JUDGE_KEY = {"Llama-3.3-70B": "llm_judge_by_llama70b", "Qwen3-235B": "llm_judge_by_qwen235b"}
DS = "DeepSeek-V3.2"
DSKEY = "llm_judge_x"
GROUP_OF_ROW = {"Classification": "short", "Extraction": "short", "Judging": "short",
                "Code": "long", "Tool use: whether to call": "long", "Tool use: calling correctly": "long"}
GROUPS = ("short", "long", "all")
GROUP_NAME = {"short": "short answer (classification, extraction, judging)",
              "long": "long answer (code, bfcl_mt, when2call)", "all": "all tasks"}
SINGLE_CALL = {"token_logprobs", "single_call", "verbalized_numeric", "verbalized_categorical", "verbalized_top2"}
STAT_KEYS = ("acc", "auroc", "cov95", "cov90")
LABEL = {"token_logprobs": "TL", "single_call": "S1", "verbalized_numeric": "VN", "verbalized_categorical": "VC",
         "self_consistency": "SC", "p_true": "SP", "llm_judge": "SJ", "adversarial": "ADV", "p_true_bc": "PT-BC",
         "verbalized_bc": "VB-BC", "verbalized_top2": "VT2"}
# B references: tag -> method (None = the per-group best no-logprob method); md tables show TL / best / S1, the CSV all of them
B_REFS = {"TL": "token_logprobs", "best": None, "S1": "single_call", "VN": "verbalized_numeric", "SJ": "llm_judge"}
MD_TAGS = (*B_REFS, "DS")
SHORT_MODEL = {"Llama-3.1-8B": "L8B", "Qwen3-30B": "Q30B", "Llama-3.3-70B": "L70B", "Qwen3-235B": "Q235B"}


def group_of(task: str) -> str:
    return GROUP_OF_ROW[M.ROW_OF[task]]


def in_group(task: str, group: str) -> bool:
    return group == "all" or group_of(task) == group


# =========================================================================== pure helpers
def split_cost(method: str, own: float, reused: float, vn: float) -> tuple[float, float]:
    """(answer, confidence) USD split of one run. Judge-style runs re-use the VN answer call (their own cost
    is the confidence call only); single-call methods get their confidence as a by-product of the answer call;
    the rest (self-consistency ...) pay the VN-sized answer plus the surplus."""
    if reused and reused > 0.5:
        return vn, own
    if method in SINGLE_CALL:
        return own, 0.0
    return vn, max(own - vn, 0.0)


def pareto_front(points: Sequence[tuple[float, float]]) -> list[int]:
    """Indices of non-dominated points (lower cost AND higher value is better), sorted by cost."""
    keep = []
    for i, (c, v) in enumerate(points):
        if any((c2 <= c and v2 >= v) and (c2 < c or v2 > v) for j, (c2, v2) in enumerate(points) if j != i):
            continue
        keep.append(i)
    return sorted(keep, key=lambda i: (points[i][0], -points[i][1]))


def point_stats(conf: Sequence[float], correct: Sequence[bool]) -> dict[str, float | None]:
    p = U.point_metrics([None if math.isnan(c) else c for c in conf], list(correct))
    have = np.array([c for c in conf if not math.isnan(c)], float)
    yh = np.array([v for c, v in zip(conf, correct) if not math.isnan(c)], bool)
    if have.size and np.unique(have).size == 1:           # constant confidence ranks nothing
        p["auroc"] = 0.5 if (yh.any() and (~yh).any()) else None
    return {"acc": p["accuracy"], "auroc": p["auroc"], "cov95": p["cov95"], "cov90": p["cov90"]}


def paired_draws(units: dict[str, list], seed: int, b: int = B_DRAWS) -> dict[str, dict[str, np.ndarray]]:
    """units: system -> [(item_id, unit, conf|nan, correct)], all systems on the same item set.
    One shared item-cluster resample per call, so draws are paired across systems."""
    universe = sorted(set().union(*[{u[0] for u in us} for us in units.values()]), key=str)
    counts = U.cluster_draws(len(universe), b, seed)
    out = {}
    for s, us in units.items():
        conf = [None if math.isnan(u[2]) else u[2] for u in us]
        y = [bool(u[3]) for u in us]
        dr = U.weighted_metrics(conf, y, U.unit_weights([u[0] for u in us], universe, counts))
        have = np.array([c for c in conf if c is not None], float)
        yh = np.array([v for c, v in zip(conf, y) if c is not None], bool)
        if have.size and np.unique(have).size == 1:
            dr["auroc"] = np.where(dr["n_errors"] > 0, 0.5, np.nan)
        out[s] = {"acc": dr["accuracy"], "auroc": dr["auroc"], "cov95": dr["cov95"], "cov90": dr["cov90"]}
    return out


def pool_arrays(cells: list[dict], k: str, systems: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    nb = len(next(iter(cells[0]["draws"].values()))[k])
    P = np.full((len(cells), len(systems)), np.nan)
    D = np.full((len(cells), len(systems), nb), np.nan)
    for i, c in enumerate(cells):
        for j, s in enumerate(systems):
            if s in c["draws"] and c["points"][s][k] is not None:
                P[i, j] = c["points"][s][k]
                D[i, j] = c["draws"][s][k]
    return P, D


def pooled_pair(cells: list[dict], k: str, a: str, ref: str, seed: int) -> dict[str, float] | None:
    """Pooled (mean over the cells holding BOTH systems) values of a and ref and a - ref with the map's
    two-stage cluster bootstrap. None when no cell has both."""
    cs = [c for c in cells if a in c["draws"] and ref in c["draws"]
          and c["points"][a][k] is not None and c["points"][ref][k] is not None]
    if not cs:
        return None
    P, D = pool_arrays(cs, k, [ref, a])
    res = PL.pooled_vs_reference(P, D, np.zeros_like(P), [ref, a], ref=ref, tl=None, seed=seed, run_min=0.0)
    st = res["stats"]
    return {"n": len(cs), "ref": st[ref]["mean"], "val": st[a]["mean"], "d": st[a]["d"], "lo": st[a]["lo"], "hi": st[a]["hi"]}


def pooled_mean_ci(cells: list[dict], k: str, s: str, seed: int) -> dict[str, float] | None:
    cs = [c for c in cells if s in c["draws"] and c["points"][s][k] is not None]
    if not cs:
        return None
    P, D = pool_arrays(cs, k, [s])
    rng = np.random.default_rng(seed)
    C = len(cs)
    idx = rng.integers(0, C, size=(PL.POOL_B, C))
    jj = rng.integers(0, D.shape[2], size=(PL.POOL_B, C))
    lo, hi = PL._pct(PL.pooled_draws(D, idx, jj)[:, 0], (2.5, 97.5))
    return {"n": C, "mean": float(np.nanmean(P[:, 0])), "lo": lo, "hi": hi}


# =========================================================================== data
def build_cells() -> tuple[list[dict], list[str]]:
    lp = M.needs_logprobs()
    rows = E.load_run_rows()
    keep_m = set(M.METHODS) | set(JUDGE_KEY.values())
    full = drop_superseded([r for r in rows if not r["label_subsampled"] and r["n_requested"] >= 100])
    sel = [r for r in pick_runs(full, n_cap=M.N_CAP)
           if r["variant"] in M.ROW_OF and r["model"] in M.MODEL_FULL.values() and r["method"] in keep_m]
    units = E.load_units(sel)
    rc = M.run_costs(sel)
    by: dict[tuple[str, str], dict[str, dict]] = {}
    for r in sel:
        by.setdefault((r["variant"], DIAG[r["model"]]), {})[r["method"]] = r
    problems: list[str] = []
    cells: list[dict] = []
    for task in M.TASK_ORDER:
        sysruns: dict[str, dict] = {}     # system -> {run, answerer, method, kind, judge, vn_run}
        for model in M.MODEL_ORDER:
            runs = by.get((task, model))
            if not runs or "verbalized_numeric" not in runs:
                if runs:
                    problems.append(f"{task} / {model}: no verbalized_numeric run -> model absent from this task")
                continue
            nval = {m: sum(not math.isnan(u[2]) for u in units[r["run_id"]]) for m, r in runs.items()}
            top = max(nval.values())
            ok = {m: r for m, r in runs.items() if nval[m] >= 0.8 * top}
            vn = ok.get("verbalized_numeric")
            if vn is None:
                continue
            for m, r in ok.items():
                if model in BIG and m != DSKEY and m not in JUDGE_KEY.values():
                    sysruns[f"{model} | {m}"] = {"run": r, "answerer": model, "method": m, "kind": "B_self", "judge": None, "vn": vn}
                elif model in SMALL and m in ("token_logprobs", "verbalized_numeric"):
                    sysruns[f"{model} | {m}"] = {"run": r, "answerer": model, "method": m, "kind": "small_self", "judge": None, "vn": vn}
                if m == DSKEY:
                    sysruns[f"{model} + {DS}"] = {"run": r, "answerer": model, "method": m,
                                                  "kind": "B_DS" if model in BIG else "A", "judge": DS, "vn": vn}
                for j, jk in JUDGE_KEY.items():
                    if m == jk and model in SMALL:
                        sysruns[f"{model} + {j}"] = {"run": r, "answerer": model, "method": m, "kind": "A", "judge": j, "vn": vn}
        if not sysruns:
            continue
        # strict pairing: only items scored by every system of the task
        item_sets = [{u[0] for u in units[s["run"]["run_id"]]} for s in sysruns.values()]
        common = set.intersection(*item_sets)
        dropped = max(len(x) for x in item_sets) - len(common)
        if dropped:
            problems.append(f"{task}: {dropped} item(s) not scored by every system dropped from the paired set")
        us = {name: [u for u in units[s["run"]["run_id"]] if u[0] in common] for name, s in sysruns.items()}
        draws = paired_draws(us, SEED + M.TASK_ORDER.index(task))
        points, meta = {}, {}
        for name, s in sysruns.items():
            conf = [u[2] for u in us[name]]
            points[name] = point_stats(conf, [u[3] for u in us[name]])
            c, vnc = rc[s["run"]["run_id"]], rc[s["vn"]["run_id"]]["own_usd"]
            ans, cf = split_cost(s["method"], c["own_usd"], c["reused"], vnc)
            meta[name] = {"answerer": s["answerer"], "method": s["method"], "kind": s["kind"], "judge": s["judge"],
                          "lp": bool(lp.get(s["method"], False)), "cost_ans": 1000 * ans, "cost_conf": 1000 * cf,
                          "n_items": len(common)}
        cells.append({"task": task, "row": M.ROW_OF[task], "group": group_of(task), "points": points,
                      "draws": draws, "meta": meta})
    return cells, problems


def best_nolp(cells: list[dict], big: str, group: str) -> str | None:
    """Big model's best no-logprob own method for a task group: highest pooled coverage@95 over the group's tasks,
    among methods run on every task of the group (ties: cheaper, then name)."""
    cs = [c for c in cells if in_group(c["task"], group)]
    cand = None
    for c in cs:
        ms = {n for n, m in c["meta"].items() if m["answerer"] == big and m["kind"] == "B_self" and not m["lp"]}
        cand = ms if cand is None else cand & ms
    if not cand:
        return None

    def score(n):
        v = [c["points"][n]["cov95"] for c in cs]
        cost = [c["meta"][n]["cost_ans"] + c["meta"][n]["cost_conf"] for c in cs]
        return (-float(np.mean(v)), float(np.mean(cost)), n)
    return sorted(cand, key=score)[0]


def sysname(big: str, method: str) -> str:
    return f"{big} | {method}"


# =========================================================================== output
def f(x, nd=3, sign=False) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def cid(r: dict | None) -> str:
    return "n/a" if not r else f"{f(r['d'], 3, True)} [{f(r['lo'], 3, True)}, {f(r['hi'], 3, True)}]"


def sys_label(name: str, cells: list[dict]) -> str:
    meta = next((c["meta"][name] for c in cells if name in c["meta"]), None)
    if not meta:
        return name
    if meta["kind"] in ("A",):
        return f"{meta['answerer']} + {meta['judge']} judge"
    if meta["kind"] == "B_DS":
        return f"{meta['answerer']} + {DS} judge"
    return f"{meta['answerer']} self {LABEL.get(meta['method'], meta['method'])}"


def group_cost(cells: list[dict], name: str) -> tuple[float, float] | None:
    cs = [c["meta"][name] for c in cells if name in c["meta"]]
    if not cs:
        return None
    return float(np.mean([m["cost_ans"] for m in cs])), float(np.mean([m["cost_conf"] for m in cs]))


def comparisons(best: dict[tuple[str, str], str | None]) -> list[tuple[str, str, str, str]]:
    """(comparison id, group-independent tag, A system, B system); B system may be a template resolved per group."""
    out = []
    for big in BIG:
        for small in SMALL:
            for tag, mth in B_REFS.items():
                bref = f"BEST:{big}" if mth is None else sysname(big, mth)
                out.append(("main: big self vs small + same big as judge", tag, f"{small} + {big}", bref))
                out.append(("big self vs small + DeepSeek judge", tag, f"{small} + {DS}", bref))
            out.append(("small + DeepSeek vs big + DeepSeek", "DS", f"{small} + {DS}", f"{big} + {DS}"))
    return out


def main() -> None:
    cells, problems = build_cells()
    tasks = [c["task"] for c in cells]
    csv_rows: list[dict] = []
    all_names = sorted({n for c in cells for n in c["meta"]})
    # ---- per task: system values with item-bootstrap CIs
    for c in cells:
        for n in sorted(c["meta"]):
            m = c["meta"][n]
            row = {"level": "task_system", "group": c["group"], "task": c["task"], "system": n,
                   "answerer": m["answerer"], "confidence": m["method"], "judge": m["judge"], "kind": m["kind"],
                   "n_cells": 1, "n_items": m["n_items"], "cost_answer_per_1k": m["cost_ans"],
                   "cost_conf_per_1k": m["cost_conf"], "cost_total_per_1k": m["cost_ans"] + m["cost_conf"]}
            for k in STAT_KEYS:
                v = c["points"][n][k]
                lo, hi = U.ci(c["draws"][n][k])[:2]
                row[k], row[f"{k}_lo"], row[f"{k}_hi"] = v, lo, hi
            csv_rows.append(row)
    best = {(b, g): best_nolp(cells, b, g) for b in BIG for g in GROUPS}
    # ---- pooled systems and comparisons
    seedc = [0]

    def nseed() -> int:
        seedc[0] += 1
        return SEED + 1000 * seedc[0]

    sys_tab: dict[str, list[dict]] = {}
    cmp_tab: dict[str, list[dict]] = {}
    pareto_pts: dict[str, list[dict]] = {}
    for g in GROUPS:
        gc = [c for c in cells if in_group(c["task"], g)]
        names = sorted({n for c in gc for n in c["meta"]})
        srows = []
        for n in names:
            vals = {k: pooled_mean_ci(gc, k, n, nseed()) for k in STAT_KEYS}
            cost = group_cost(gc, n)
            meta = next(c["meta"][n] for c in gc if n in c["meta"])
            r = {"system": n, "label": sys_label(n, gc), "kind": meta["kind"], "answerer": meta["answerer"],
                 "method": meta["method"], "n": vals["cov95"]["n"] if vals["cov95"] else 0, "cost": cost, "vals": vals,
                 "best_of": [b for b in BIG if best[(b, g)] and sysname(b, best[(b, g)]) == n]}
            srows.append(r)
            row = {"level": "pooled_system", "group": g, "task": "pooled", "system": n, "answerer": meta["answerer"],
                   "confidence": meta["method"], "judge": meta["judge"], "kind": meta["kind"], "n_cells": r["n"]}
            if cost:
                row.update({"cost_answer_per_1k": cost[0], "cost_conf_per_1k": cost[1], "cost_total_per_1k": sum(cost)})
            for k in STAT_KEYS:
                if vals[k]:
                    row[k], row[f"{k}_lo"], row[f"{k}_hi"] = vals[k]["mean"], vals[k]["lo"], vals[k]["hi"]
            csv_rows.append(row)
        sys_tab[g] = srows
        pareto_pts[g] = srows
        crows = []
        for cid_, tag, a, bref in comparisons(best):
            bname = bref
            if bref.startswith("BEST:"):
                bm = best[(bref[5:], g)]
                if bm is None:
                    continue
                bname = sysname(bref[5:], bm)
            if a not in names or bname not in names:
                continue
            res = {k: pooled_pair(gc, k, a, bname, nseed()) for k in STAT_KEYS}
            if not res["cov95"]:
                continue
            # cost on the cells both systems share
            both = [c for c in gc if a in c["meta"] and bname in c["meta"]]
            ca = np.mean([[c["meta"][a]["cost_ans"], c["meta"][a]["cost_conf"]] for c in both], 0)
            cb = np.mean([[c["meta"][bname]["cost_ans"], c["meta"][bname]["cost_conf"]] for c in both], 0)
            r = {"cmp": cid_, "tag": tag, "A": a, "B": bname, "res": res, "ca": ca, "cb": cb, "n": res["cov95"]["n"],
                 "A_label": sys_label(a, gc), "B_label": sys_label(bname, gc)}
            crows.append(r)
            row = {"level": "comparison", "group": g, "task": "pooled", "comparison": cid_, "A": a, "B": bname,
                   "n_cells": r["n"], "A_cost_answer_per_1k": ca[0], "A_cost_conf_per_1k": ca[1],
                   "B_cost_answer_per_1k": cb[0], "B_cost_conf_per_1k": cb[1]}
            for k in STAT_KEYS:
                if res[k]:
                    row.update({f"{k}_B": res[k]["ref"], f"{k}_A": res[k]["val"], f"{k}_diff": res[k]["d"],
                                f"{k}_diff_lo": res[k]["lo"], f"{k}_diff_hi": res[k]["hi"]})
            csv_rows.append(row)
        cmp_tab[g] = crows
    # per-task comparisons of the main matchups (item bootstrap, paired draws)
    task_cmp = []
    for c in cells:
        for cid_, tag, a, bref in comparisons(best):
            bname = bref if not bref.startswith("BEST:") else (sysname(bref[5:], best[(bref[5:], "all")]) if best[(bref[5:], "all")] else None)
            if bname is None or a not in c["draws"] or bname not in c["draws"]:
                continue
            row = {"level": "task_comparison", "group": c["group"], "task": c["task"], "comparison": cid_, "A": a,
                   "B": bname, "n_cells": 1}
            for k in STAT_KEYS:
                d = c["draws"][a][k] - c["draws"][bname][k]
                lo, hi = U.ci(d)[:2]
                pa, pb = c["points"][a][k], c["points"][bname][k]
                row.update({f"{k}_A": pa, f"{k}_B": pb, f"{k}_diff": None if None in (pa, pb) else pa - pb,
                            f"{k}_diff_lo": lo, f"{k}_diff_hi": hi})
            task_cmp.append(row)
            csv_rows.append(row)
    make_figure(pareto_pts, PAPER_DIR / "figures" / "answerer_vs_judge_pareto.png")
    write_csv(PAPER_DIR / "answerer_vs_judge.csv", csv_rows)
    md = write_md(cells, problems, best, sys_tab, cmp_tab, task_cmp)
    (PAPER_DIR / "answerer_vs_judge.md").write_text(md, encoding="utf-8")
    print("wrote reports/answerer_vs_judge.md, .csv, figures/answerer_vs_judge_pareto.png")
    for g in GROUPS:
        print("==", g, {b: best[(b, g)] for b in BIG})
        for r in cmp_tab[g]:
            if r["cmp"].startswith("main"):
                print(f"{r['A_label']:<42} vs {r['B_label']:<28} n={r['n']} cov95 {cid(r['res']['cov95'])} "
                      f"cost A {r['ca'].sum():.2f} B {r['cb'].sum():.2f}")


def write_csv(path: Path, rows: list[dict]) -> None:
    M.write_csv(path, rows)


def sysrow_md(r: dict) -> str:
    v = r["vals"]
    c = r["cost"]
    return (f"| {r['label']}{' (best no-logprob)' if r['best_of'] else ''} | {r['n']} | {f(v['acc']['mean']) if v['acc'] else 'n/a'} | "
            f"{f(v['auroc']['mean']) if v['auroc'] else 'n/a'} | {f(v['cov95']['mean']) if v['cov95'] else 'n/a'} "
            f"[{f(v['cov95']['lo']) if v['cov95'] else ''}, {f(v['cov95']['hi']) if v['cov95'] else ''}] | "
            f"{f(v['cov90']['mean']) if v['cov90'] else 'n/a'} | {f(c[0], 2) if c else 'n/a'} | {f(c[1], 2) if c else 'n/a'} | "
            f"{f(sum(c), 2) if c else 'n/a'} |")


def write_md(cells, problems, best, sys_tab, cmp_tab, task_cmp) -> str:
    L = ["# Small answerer + judge vs the big model answering itself", "",
         "Generated by `python -m analysis.answerer_vs_judge` from results/runs.csv + predictions.parquet "
         "(cached results only, no API calls).", "",
         "**Systems.** *B* = a big model (Llama-3.3-70B or Qwen3-235B) answers and scores its own confidence "
         "(token logprobs TL, its best no-logprob method, or any other cached method). *A* = a small model "
         "(Llama-3.1-8B or Qwen3-30B) answers (its verbalized-numeric run) and a stronger judge scores it "
         "(`llm_judge_by_<judge>` from the judge ablation: Llama-3.3-70B or Qwen3-235B; or `llm_judge_x` = DeepSeek-V3.2). "
         "*Big + DeepSeek* = `llm_judge_x` on the big model's answers.", "",
         "**Metrics.** Accuracy of the answering model's answers; AUROC; coverage@95 and @90 = the fraction of ALL items "
         "auto-accepted at the best confidence threshold that keeps >= 95% (90%) of accepted items correct "
         "(`analysis.uncertainty.weighted_metrics`, the practitioner map's rule; 0 if the precision is unreachable). "
         "Coverage@95 is the fair headline: it folds accuracy and ranking quality into one operational number. "
         "Pooled rows are the mean over tasks (as in `analysis/map_pool.py`: two-stage cluster bootstrap over tasks "
         f"then paired item draws, {PL.POOL_B} resamples, 95% percentile CI). Every system of a task is evaluated on "
         "the same items and the same resampled items, so differences are paired. Differences are always **A minus B** "
         "(positive = small + judge better), computed on the tasks that hold both systems.", "",
         "**Cost** = USD per 1,000 items from the stored token usage and `harness/pricing.py` (DeepInfra list prices): "
         "answer cost + confidence cost. For judge systems the answer cost is the small (or big) model's verbalized-numeric "
         "run (the answer call, which also carries a stated confidence) and the confidence cost is the judge call only. "
         "For single-call methods (TL, S1, VN, VC) confidence is a by-product of the answer call (confidence cost 0). "
         "For other methods that re-use the VN answer (self-judge, p_true ...), answer = the VN run and confidence = their own calls; "
         "for self-consistency, confidence = total minus the VN-sized answer.", "",
         "**Groups.** Short answer = classification (banking77, clinc150), extraction (sroie, bc5cdr), judging "
         "(rewardbench, mtbench_human, each plus its A/B-flip twin) = 8 tasks. Long answer = code (humanevalplus, mbppplus), "
         "bfcl_mt, when2call = 4 tasks.", ""]
    miss = [p for p in problems if "no verbalized_numeric" in p]
    L += ["## Coverage and caveats", ""]
    L += ["- Qwen3-30B has no verbalized-numeric answer run (and no judge runs) on when2call and bfcl_mt, so every "
          "Qwen3-30B system is absent there: its long-answer pools hold only the 2 code tasks and are noisy. "
          "Llama-3.1-8B systems cover all 12 tasks. Qwen3-30B and Llama-3.1-8B comparisons in the long-answer group are "
          "therefore over different task sets; each comparison row states its n (tasks).",
          "- The big model's best no-logprob method is chosen per big model and task group by pooled coverage@95 on the same "
          "data it is then compared on, so B is slightly favoured (winner's curse); where small + judge still wins or ties, "
          "the conclusion is robust to this.",
          "- Accuracy differs between systems because the answering model differs (and, for B with TL, the TL run's own answers "
          "differ slightly from the VN run's). That is the point of the comparison; coverage@95 absorbs it.",
          "- Costs are DeepInfra list prices at the time of the runs; the 70B and 235B models are cheap relative to DeepSeek-V3.2 "
          "per input token here, which drives several conclusions.",
          "- Items: per task, only items scored by every system are used (drops are listed under data notes)."]
    if problems:
        L += ["", "Data notes: " + "; ".join(problems), ""]
    L += [""]
    # verdict placeholder filled below
    verdict = verdict_lines(sys_tab, cmp_tab)
    L += ["## Verdict", ""] + verdict + [""]
    for g in ("short", "long", "all"):
        L += [f"## Main comparison: {GROUP_NAME[g]}", ""]
        for cmpname in ("main: big self vs small + same big as judge", "big self vs small + DeepSeek judge",
                        "small + DeepSeek vs big + DeepSeek"):
            rows = [r for r in cmp_tab[g] if r["cmp"] == cmpname and r["tag"] in MD_TAGS]
            if not rows:
                continue
            L += [f"### {cmpname}", "",
                  "| A (small + judge) | B | tasks | acc A / B | cov@95 A / B | cov@95 A - B [95% CI] | cov@90 A - B [95% CI] | "
                  "AUROC A - B [95% CI] | cost A ans+conf=tot | cost B ans+conf=tot |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
            for r in rows:
                res = r["res"]
                L.append(f"| {r['A_label']} | {r['B_label']}{' (best)' if r['tag'] == 'best' else ''} | {r['n']} | "
                         f"{f(res['acc']['val'])} / {f(res['acc']['ref'])} | {f(res['cov95']['val'])} / {f(res['cov95']['ref'])} | "
                         f"{cid(res['cov95'])} | {cid(res['cov90'])} | {cid(res['auroc'])} | "
                         f"{r['ca'][0]:.2f}+{r['ca'][1]:.2f}={r['ca'].sum():.2f} | {r['cb'][0]:.2f}+{r['cb'][1]:.2f}={r['cb'].sum():.2f} |")
            L.append("")
    L += ["## All systems, pooled (each over its own tasks)", "",
          "Cost in USD per 1,000 items; coverage@95 with a 95% CI on the pooled mean. n = tasks (Qwen3-30B systems have fewer).", ""]
    for g in GROUPS:
        L += [f"### {GROUP_NAME[g]}", "",
              "| system | n | accuracy | AUROC | cov@95 [95% CI] | cov@90 | answer $ | confidence $ | total $ |",
              "|---|---|---|---|---|---|---|---|---|"]
        L += [sysrow_md(r) for r in sorted(sys_tab[g], key=lambda r: -(r["vals"]["cov95"]["mean"] if r["vals"]["cov95"] else -1))
              if r["kind"] != "small_self" or True]
        L.append("")
    L += ["## Per task: coverage@95 of the main systems", ""]
    keys = []
    for big in BIG:
        keys += [sysname(big, "token_logprobs"), f"BEST:{big}", f"Llama-3.1-8B + {big}", f"Qwen3-30B + {big}"]
    keys += [f"Llama-3.1-8B + {DS}", f"Qwen3-30B + {DS}"] + [f"{b} + {DS}" for b in BIG]
    L += ["Best no-logprob method per big model = the 'all tasks' pick: "
          + ", ".join(f"{b}: {LABEL.get(best[(b, 'all')], best[(b, 'all')])}" for b in BIG) + ".", ""]

    def col(k):
        if k.startswith("BEST:"):
            b = k[5:]
            return f"{b} self {LABEL.get(best[(b, 'all')], best[(b, 'all')])} (best)"
        return k if " | " not in k else f"{k.split(' | ')[0]} self {LABEL[k.split(' | ')[1]]}"
    L += ["| task | acc range | " + " | ".join(col(k) for k in keys) + " |", "|---|---|" + "---|" * len(keys)]
    for c in cells:
        vals, accs = [], []
        for k in keys:
            n = sysname(k[5:], best[(k[5:], "all")]) if k.startswith("BEST:") else k
            p = c["points"].get(n)
            vals.append(f(p["cov95"], 2) if p else "-")
            if p and p["acc"] is not None:
                accs.append(p["acc"])
        L.append(f"| {c['task']} | {min(accs):.2f}-{max(accs):.2f} | " + " | ".join(vals) + " |")
    L += ["", "## Cost vs coverage@95 (Pareto view)", "",
          "![pareto](figures/answerer_vs_judge_pareto.png)", "",
          "Each point is a system pooled over the group's tasks (x = total USD per 1,000 items, log scale; y = coverage@95). "
          "The line joins the non-dominated systems (no other system is both cheaper and higher). Hollow markers = Qwen3-30B "
          "systems, which are pooled over fewer tasks (they are left out of the frontier line and the Pareto list below when "
          "that group has tasks they lack). Small faint squares = the big models' other cached methods; * = best no-logprob method.", ""]
    L += ["### Pareto-optimal systems", ""]
    for g in GROUPS:
        rs0 = [r for r in sys_tab[g] if r["cost"] and r["vals"]["cov95"]]
        nmax = max(r["n"] for r in rs0)
        rs = [r for r in rs0 if r["n"] == nmax]
        pts = [(sum(r["cost"]), r["vals"]["cov95"]["mean"]) for r in rs]
        fr = pareto_front(pts)
        L.append(f"- {GROUP_NAME[g]} (systems pooled over all {nmax} tasks): " + "; ".join(f"{rs[i]['label']} (${pts[i][0]:.2f}, cov@95 {pts[i][1]:.3f})" for i in fr))
    L += ["", "## Per-task paired differences (A - B, item bootstrap)", "",
          "Main matchup only: small + same big model as judge vs the big model's TL and best no-logprob method "
          "(best = the 'all tasks' pick). Full list incl. DeepSeek comparisons in the CSV (`level = task_comparison`).", "",
          "| task | A | B | cov@95 A - B [95% CI] |", "|---|---|---|---|"]
    for r in task_cmp:
        if r["comparison"].startswith("main") and r["A"].startswith("Llama-3.1-8B"):
            L.append(f"| {r['task']} | {r['A']} | {r['B']} | {f(r['cov95_diff'], 3, True)} "
                     f"[{f(r['cov95_diff_lo'], 3, True)}, {f(r['cov95_diff_hi'], 3, True)}] |")
    return "\n".join(L) + "\n"


def tally(rows: list[dict]) -> str:
    wins = sum(r["res"]["cov95"]["lo"] > 0 for r in rows)
    loses = sum(r["res"]["cov95"]["hi"] < 0 for r in rows)
    pt = sum(r["res"]["cov95"]["d"] > 0 for r in rows)
    cheaper = sum(r["ca"].sum() < r["cb"].sum() for r in rows)
    return (f"{len(rows)} matchups: small + judge significantly better in {wins}, significantly worse in {loses}, "
            f"inconclusive in {len(rows) - wins - loses} (point estimate higher in {pt}); cheaper in {cheaper}")


def verdict_lines(sys_tab, cmp_tab) -> list[str]:
    """Verdict: tallies computed from the numbers, then the plain-language reading of this run."""
    out = ["Tallies of coverage@95, small + judge (A) against the big model's own confidence (B). A matchup = 2 small models x "
           "2 big models x {same big model as judge, DeepSeek judge}; 'significantly' = the 95% CI of A - B excludes 0.", ""]
    sets = [("logprob confidence (TL, S1)", ("TL", "S1")), ("best no-logprob method", ("best",)),
            ("plain no-logprob confidence (VN, self-judge)", ("VN", "SJ"))]
    for g in ("short", "long"):
        for name, tags in sets:
            rows = [r for r in cmp_tab[g] if r["tag"] in tags and r["cmp"] != "small + DeepSeek vs big + DeepSeek"]
            if rows:
                out.append(f"- {g}, vs big model with {name}: {tally(rows)}.")
    out += ["",
            "**Reading (this run).**",
            "",
            "1. **Small + judge does not beat the big model answering with logprobs, and does not beat its best no-logprob "
            "method, on any task group.** A confidence judge cannot create accuracy: the 8B answers are right about 55% of "
            "the time (62% on short, 39% on long tasks) against 70-79% for the big models, and with that many errors a 95%-precision "
            "bar is almost never reachable (coverage@95 of 8B + any judge is 0.00-0.05). The judge does improve ranking "
            "(AUROC of 8B + 70B judge is above the 70B's own TL AUROC), but ranking quality does not rescue coverage when "
            "the base accuracy is far from 95%. AUROC is therefore the misleading number here; coverage@95 is the fair one.",
            "2. **The one case where small + judge is competitive is a small model that is nearly as accurate as the big one**: "
            "Qwen3-30B (accuracy 0.74 pooled) + DeepSeek-V3.2 judge matches or slightly exceeds the big Llama-70B's own-confidence "
            "coverage@95 in point estimate (short tasks 0.23 vs TL 0.24; all tasks 0.27 vs 0.19; far above its VN / self-judge), but every CI includes 0. It never "
            "beats Qwen3-235B's TL. Against the big models' weak no-logprob confidences (verbalized number, self-judge) the "
            "judged small model is higher in point estimate, but not significantly, and the big model's TL is free of any "
            "extra confidence call.",
            "3. **Cost: small + judge is usually MORE expensive, not cheaper.** In this price table the big open models are cheap "
            "(DeepInfra Llama-70B 0.10/0.32, Qwen3-235B 0.09/0.55 USD per 1M tokens in/out), TL needs no second call, and "
            "the judge call costs about as much as the answer. On short tasks the big model answering with TL costs ~$0.06 "
            "per 1,000 items; small + same big model as judge costs $0.10-0.20 and + DeepSeek $0.22-0.30. Only on long-answer "
            "tasks (code, bfcl_mt, when2call) is the small answerer cheaper than the big one (long outputs are priced at the "
            "answerer's output rate): e.g. Llama-8B + 70B judge $1.01 vs 70B alone $2.82 per 1,000 items, but at coverage@95 "
            "of ~0 for both, so the saving buys nothing usable.",
            "4. **When would small + judge win?** Only if (a) the small model's accuracy is within a few points of the big one's, "
            "and (b) the big model offers no logprobs (a closed API) so its only confidence is a verbalized/self-judged number. "
            "That is the situation of the 'DeepSeek vs big + DeepSeek' and 'vs VN/SJ' rows, where the difference is positive "
            "but not significant. With logprobs available, use the big model's own TL.",
            "5. Swapping the judge helps the big model too: big + DeepSeek judge has the same answerer accuracy as big + TL but "
            "does not beat TL on coverage@95 for Llama-70B or Qwen3-235B, so the extra judge call is not worth paying "
            "when logprobs exist."]
    return out

# =========================================================================== figure
def make_figure(pts: dict[str, list[dict]], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"Llama-3.1-8B": "#2a6fbb", "Qwen3-30B": "#2a9d8f", "Llama-3.3-70B": "#d9822b", "Qwen3-235B": "#9b3d8f"}
    mk = {"small_self": "v", "A": "o", "B_self": "s", "B_DS": "D"}
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=150, sharey=False)
    for ax, g in zip(axes, ("short", "long")):
        rs = [r for r in pts[g] if r["cost"] and r["vals"]["cov95"]]
        nmax = max(r["n"] for r in rs)
        xy = [(max(sum(r["cost"]), 1e-3), r["vals"]["cov95"]["mean"]) for r in rs]
        key_m = {"token_logprobs", "single_call", "verbalized_numeric", "llm_judge"}
        for r, (x, y) in zip(rs, xy):
            hollow = r["answerer"] == "Qwen3-30B"
            key = r["kind"] != "B_self" or r["method"] in key_m or bool(r["best_of"])
            ax.scatter(x, y, s=46 if key else 14, marker=mk[r["kind"]], facecolor="none" if hollow else col[r["answerer"]],
                       edgecolor=col[r["answerer"]], linewidth=1.4 if key else 0.6, alpha=1 if key else 0.35, zorder=3)
            if key:
                lab = r["label"].replace(" judge", "").replace("Llama-3.1-8B", "L8B").replace("Qwen3-30B", "Q30B") \
                    .replace("Llama-3.3-70B", "L70B").replace("Qwen3-235B", "Q235B").replace("DeepSeek-V3.2", "DS") \
                    .replace(" self", "").replace("(best no-logprob)", "")
                ax.annotate(lab + ("*" if r["best_of"] else ""), (x, y), textcoords="offset points", xytext=(4, 3), fontsize=6.5,
                            color="#333")
        full = [i for i, r in enumerate(rs) if r["n"] == nmax]      # frontier only over systems pooled over the same (full) task set
        fr = [full[i] for i in pareto_front([xy[i] for i in full])]
        ax.step([xy[i][0] for i in fr], [xy[i][1] for i in fr], where="post", color="#555", lw=1.2, zorder=2)
        ax.set_xscale("log")
        ax.set_xlabel("USD per 1,000 items (answer + confidence, log scale)")
        ax.set_ylabel("coverage @ 95% precision (mean over tasks)")
        ax.set_title(GROUP_NAME[g], fontsize=10.5, loc="left")
        ax.grid(True, color="#e5e5e5", lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="s", ls="", color="#777", label="big model, own confidence"),
         Line2D([], [], marker="o", ls="", color="#777", label="small model + judge"),
         Line2D([], [], marker="D", ls="", color="#777", label="big model + DeepSeek judge"),
         Line2D([], [], marker="v", ls="", color="#777", label="small model, own confidence"),
         Line2D([], [], marker="o", ls="", mfc="none", color="#777", label="hollow = Qwen3-30B (long panel: 2 code tasks only, off the frontier)")]
    h += [Line2D([], [], marker="o", ls="", color=c, label=m) for m, c in col.items()]
    fig.legend(handles=h, loc="lower center", ncol=5, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
