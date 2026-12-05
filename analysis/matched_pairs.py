"""Task hardness at matched task kind -> reports/matched_pairs.md.

Pair A (sentiment): SST-2 (easy) vs DynaSent R2 (hard). Pair B (entailment): MNLI (easy) vs ANLI (hard).
Three models, seven methods (token_logprobs, single_call, p_true_bc, verbalized_numeric, llm_judge, llm_judge_x,
adversarial). Seed 0; the same items for every model within a dataset.

Key statistic: difference-in-differences
    DiD_M = (AUROC_M - AUROC_TL on hard) - (AUROC_M - AUROC_TL on easy),
positive = hardness favours M relative to token logprobs. Bootstrap = 2000 draws, items resampled with replacement
WITHIN each dataset, the easy and hard datasets resampled independently (different seeds); within a dataset all
methods share the draw (paired) and, for a given dataset, all models share it too (same items), which is what makes
the capability-interaction contrast (DiD of one model minus DiD of another) a paired quantity.
Run: python -m analysis.matched_pairs
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from analysis.binary_qwen235 import aurc_step
from analysis.uncertainty import B_DEFAULT, SEED, ci, cluster_draws, point_metrics, unit_weights, weighted_metrics

ROOT = Path(__file__).resolve().parent.parent
MODELS = {
    "Qwen235": "deepinfra/Qwen/Qwen3-235B-A22B-Instruct-2507",
    "Qwen30": "deepinfra/Qwen/Qwen3-30B-A3B",
    "Llama8": "deepinfra/meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
}
# dataset -> (task name in runs.csv, expected n)
DATASETS = {"sst2": ("sst2", 1000), "dynasent_r2": ("dynasent_r2", 480), "mnli": ("mnli", 1000),
            "anli": ("anli", 1000)}
PAIRS = {"A (sentiment)": ("sst2", "dynasent_r2"), "B (entailment)": ("mnli", "anli")}
METHODS = ["token_logprobs", "single_call", "p_true_bc", "verbalized_numeric", "adversarial", "llm_judge",
           "llm_judge_x"]
SHORT = {"token_logprobs": "TL", "single_call": "S1", "p_true_bc": "PT-BC", "verbalized_numeric": "VN",
         "adversarial": "ADV", "llm_judge": "SJ", "llm_judge_x": "XJ"}
DID_METHODS = ["adversarial", "llm_judge", "llm_judge_x", "p_true_bc", "single_call", "verbalized_numeric"]
LOW_POWER = 30
READING: list[str] = [   # written after the run; numbers refer to the tables above
    "## 6. Reading (task hardness kept separate from model capability)", "",
    "- Task hardness, within a model. Pair B (MNLI -> ANLI) shows a clear hardness effect for ADV and XJ on the two Qwen "
    "models (XJ DiD +0.20 on 235B, +0.26 on 30B; ADV +0.16 and +0.09; all CIs exclude 0). Pair A (SST-2 -> DynaSent R2) "
    "agrees in sign for XJ on all three models (+0.06, +0.10, +0.08) but only the 30B and 8B CIs exclude 0, and ADV is "
    "significant only on 30B (+0.09). Self-judge (SJ) and S1 show no consistent hardness effect; VN gets worse "
    "relative to TL on the hard side for the Qwens in pair A (DiD about -0.10). So hardness favours the "
    "adversarial/external-judge methods over token logprobs more often than not, but the size varies by pair and the "
    "sentiment pair is mostly within noise for 235B.",
    "- Hardness x capability. There is no clean interaction. In pair B the effect for ADV and XJ is larger on 235B than on "
    "Llama-8B (235B minus 8B: ADV +0.16, XJ +0.14, CIs exclude 0), but 30B has the largest XJ effect (+0.26), so it is "
    "not monotone in capability, and 235B minus 30B is not significant. In pair A the sign of 235B minus 8B is negative "
    "(ADV -0.08, XJ -0.02, CIs include 0): the weak model shows as much or more hardness gain. The 8B ADV method is "
    "below TL everywhere (-0.11 to -0.25) and its DiD is about 0 in pair B, so 'ADV benefits from hardness only for "
    "capable models' holds for pair B and not for pair A.",
    "- XJ along both axes. XJ minus TL rises with hardness in every model for both pairs (point estimates), and is lowest "
    "for 235B on every dataset (8B / 30B / 235B: sst2 +0.08/0.00/-0.07, dynasent +0.16/+0.09/-0.01, mnli +0.14/-0.04/-0.13, "
    "anli +0.20/+0.22/+0.07; monotone in capability except 30B >= 8B on anli). "
    "The XJ advantage is therefore largest for weak-model/hard-task cells (Llama8/anli +0.20, Qwen30/anli +0.22) and "
    "absent or negative for strong-model/easy-task cells, which is consistent with XJ being a stronger independent "
    "judge scoring a weaker answerer. The hardness gain itself is not confined to weak models, though (235B pair B +0.20).",
    "- Caveats. (1) Domain: SST-2 is movie-review snippets, DynaSent R2 is a human-adversarial set of mostly "
    "Yelp-style reviews, so pair A mixes hardness with domain and with adversarial construction. (2) MNLI vs ANLI differ "
    "in premise length and source (ANLI premises are longer Wikipedia-style passages, adversarially written against "
    "models), so pair B also mixes hardness with format. (3) Power: SST-2 on 235B has 24 VN / 26 TL errors (< 30), so "
    "pair A's easy-side AUROCs for 235B are low-power, which widens its DiD CIs; every other cell has at least 34 errors. "
    "DynaSent R2 has only 480 items. (4) 235B MNLI has 31 items (3%) with no valid verbalized_numeric answer (null "
    "answers counted as errors, no confidence, so the judges cannot score them); this inflates the VN error count "
    "(95) relative to TL (68) on that cell. (5) AUROC is computed on each method's own answers, so a method's error set "
    "differs slightly across methods (TL vs VN) within a cell. (6) Six comparisons per cell and 12 cells: CIs are "
    "unadjusted, so isolated significant cells should not be over-read.",
]


def fmt(x, nd=3):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def did_draws(hard: dict, easy: dict, method: str, ref: str = "token_logprobs") -> np.ndarray:
    """Per-draw (AUROC_M - AUROC_ref on hard) - (AUROC_M - AUROC_ref on easy); hard/easy map method -> AUROC draws."""
    return (np.asarray(hard[method]) - np.asarray(hard[ref])) - (np.asarray(easy[method]) - np.asarray(easy[ref]))


def point_did(hard: dict, easy: dict, method: str, ref: str = "token_logprobs") -> float | None:
    """Same quantity from point AUROCs (None if any is undefined)."""
    v = [hard.get(method), hard.get(ref), easy.get(method), easy.get(ref)]
    if any(x is None or np.isnan(x) for x in v):
        return None
    return float((v[0] - v[1]) - (v[2] - v[3]))


def fmt_ci(point, draws):
    lo, hi, _ = ci(draws)
    if point is None or lo is None:
        return "n/a"
    return f"{point:+.3f} [{lo:+.3f}, {hi:+.3f}]{' *' if lo > 0 or hi < 0 else ''}"


def load(pred, runs, model, task, n):
    """method -> dict(item_ids, conf, correct, parse_ok) for the seed-0 run with n items (own-model judge only)."""
    out = {}
    for m in METHODS:
        r = runs[(runs.task == task) & (runs.method == m) & (runs.model == model) & (runs.n == n) & (runs.seed == 0)]
        if m == "llm_judge":
            r = r[~r.run_id.str.contains("_judge-")]
        if r.empty:
            continue
        row = r.iloc[-1]
        d = pred[pred.run_id == row.run_id].drop_duplicates("item_id", keep="last").sort_values("item_id")
        out[m] = {"ids": d.item_id.tolist(),
                  "conf": [None if pd.isna(v) else float(v) for v in d.confidence],
                  "y": [bool(v) for v in d.correct], "ok": [bool(v) for v in d.parse_ok],
                  "complete": bool(row.complete), "usd": float(row.usd), "n_run": int(row.n)}
    return out


def cell_stats(data, ds_index, b=B_DEFAULT):
    """Point AUROC / AURC_step and bootstrap AUROC draws per method for one (dataset, model)."""
    universe = sorted(set().union(*[set(v["ids"]) for v in data.values()]), key=str)
    counts = cluster_draws(len(universe), b, SEED + 101 * (ds_index + 1))
    res = {}
    for m, v in data.items():
        dr = weighted_metrics(v["conf"], v["y"], unit_weights(v["ids"], universe, counts))["auroc"]
        pm = point_metrics(v["conf"], v["y"])
        res[m] = {"auroc": pm["auroc"], "draws": dr, "aurc": aurc_step(v["conf"], v["y"]),
                  "errors": int(sum(1 for y in v["y"] if not y)), "acc": float(np.mean(v["y"])),
                  "parse_fail": int(sum(1 for o in v["ok"] if not o)),
                  "missing": int(sum(1 for c in v["conf"] if c is None)),
                  "complete": v["complete"], "n": len(v["y"]), "usd": v["usd"]}
    return res


def main():
    pred = pd.read_parquet(ROOT / "results" / "predictions.parquet")
    runs = pd.read_csv(ROOT / "results" / "runs.csv")
    stats = {}   # (dataset, model key) -> method -> stats
    for di, (ds, (task, n)) in enumerate(DATASETS.items()):
        for mk, model in MODELS.items():
            data = load(pred, runs, model, task, n)
            if len(data) < len(METHODS):
                print(f"skip {ds}/{mk}: {len(data)}/{len(METHODS)} methods")
                continue
            stats[(ds, mk)] = cell_stats(data, di)
    out = ["# Task hardness at matched task kind (2 pairs x 3 models)", "",
           "Pair A (sentiment): SST-2 (easy) vs DynaSent R2 (hard, all 480 pool items). Pair B (entailment): MNLI "
           "(easy) vs ANLI (hard); 1,000 items each, seed 0. Models: Qwen3-235B-A22B-Instruct-2507, Qwen3-30B-A3B, "
           "Llama-3.1-8B-Instruct-Turbo (DeepInfra, temperature 0). Seven methods; each is scored on its own "
           "answers (SJ = llm_judge with the run's own model as judge, XJ = DeepSeek-V3.2 judge, ADV = adversarial; "
           "the judge-style methods and PT-BC score the model's verbalized_numeric answers). Items with no "
           "confidence are excluded from AUROC. Bootstrap = 2000 draws, 95% percentile CIs; items resampled within "
           "each dataset, easy and hard independently; methods and models share the draw within a dataset "
           "(`analysis/uncertainty.py`). `*` = CI excludes 0.", ""]
    # ------------------------------------------------------------------ accuracy / errors
    out += ["## 1. Accuracy and error counts", "",
            f"Errors of the verbalized_numeric answers (what the judges score) and of the token_logprobs answers. "
            f"LOW-POWER = fewer than {LOW_POWER} errors for the method's answers.", "",
            "| dataset | model | n | acc (VN) | errors (VN) | acc (TL) | errors (TL) | power |", "|---|---|---|---|---|---|---|---|"]
    for ds in DATASETS:
        for mk in MODELS:
            if (ds, mk) not in stats:
                continue
            s = stats[(ds, mk)]
            lp = min(s["verbalized_numeric"]["errors"], s["token_logprobs"]["errors"]) < LOW_POWER
            out.append(f"| {ds} | {mk} | {s['verbalized_numeric']['n']} | {fmt(s['verbalized_numeric']['acc'])} | "
                       f"{s['verbalized_numeric']['errors']} | {fmt(s['token_logprobs']['acc'])} | "
                       f"{s['token_logprobs']['errors']} | {'LOW-POWER' if lp else 'ok'} |")
    out.append("")
    # ------------------------------------------------------------------ AUROC tables
    out += ["## 2. AUROC [95% CI] and AURC_step per method", "",
            "Each cell: AUROC [CI] / AURC_step (lower is better).", ""]
    for pname, (easy, hard) in PAIRS.items():
        for mk in MODELS:
            if (easy, mk) not in stats or (hard, mk) not in stats:
                continue
            e, h = stats[(easy, mk)], stats[(hard, mk)]
            out += [f"**Pair {pname}, {mk}** (easy = {easy}, {e['token_logprobs']['errors']} TL errors / "
                    f"{e['verbalized_numeric']['errors']} VN errors; hard = {hard}, {h['token_logprobs']['errors']} / "
                    f"{h['verbalized_numeric']['errors']})", "",
                    f"| method | {easy} (easy) AUROC [CI] | AURC | {hard} (hard) AUROC [CI] | AURC |", "|---|---|---|---|---|"]
            for m in METHODS:
                cs = []
                for st in (e, h):
                    lo, hi, _ = ci(st[m]["draws"])
                    cs += [f"{fmt(st[m]['auroc'])} [{fmt(lo)}, {fmt(hi)}]", fmt(st[m]["aurc"], 4)]
                out.append(f"| {SHORT[m]} | " + " | ".join(cs) + " |")
            out.append("")
    # ------------------------------------------------------------------ DiD
    out += ["## 3. Difference-in-differences (hard minus easy) of AUROC_M - AUROC_TL", "",
            "DiD = (AUROC_M - AUROC_TL on hard) - (AUROC_M - AUROC_TL on easy). Positive = hardness favours M relative "
            "to token logprobs. Point estimate [95% bootstrap CI].", ""]
    did = {}   # (pair, model, method) -> (point, draws)
    for pname, (easy, hard) in PAIRS.items():
        out += [f"### Pair {pname}", "", "| method | " + " | ".join(MODELS) + " |", "|---|" + "---|" * len(MODELS)]
        for m in DID_METHODS:
            row = []
            for mk in MODELS:
                if (easy, mk) not in stats or (hard, mk) not in stats:
                    row.append("n/a")
                    continue
                e, h = stats[(easy, mk)], stats[(hard, mk)]
                dd = did_draws({k: v["draws"] for k, v in h.items()}, {k: v["draws"] for k, v in e.items()}, m)
                pt = point_did({k: v["auroc"] for k, v in h.items()}, {k: v["auroc"] for k, v in e.items()}, m)
                did[(pname, mk, m)] = (pt, dd)
                row.append(fmt_ci(pt, dd))
            out.append(f"| {SHORT[m]} | " + " | ".join(row) + " |")
        out += ["", "Components, AUROC_M - AUROC_TL (easy -> hard):", ""]
        for mk in MODELS:
            if (easy, mk) not in stats or (hard, mk) not in stats:
                continue
            e, h = stats[(easy, mk)], stats[(hard, mk)]
            parts = []
            for m in DID_METHODS:
                f = lambda st: None if st[m]["auroc"] is None or st["token_logprobs"]["auroc"] is None else st[m]["auroc"] - st["token_logprobs"]["auroc"]  # noqa: E731
                a, b_ = f(e), f(h)
                parts.append(f"{SHORT[m]} {fmt(a) if a is None else f'{a:+.3f}'} -> {fmt(b_) if b_ is None else f'{b_:+.3f}'}")
            out.append(f"- {mk}: " + "; ".join(parts))
        out.append("")
    # ------------------------------------------------------------------ grid
    out += ["## 4. Summary grid: DiD for ADV and XJ", "",
            "| model | " + " | ".join(f"{p} ADV | {p} XJ" for p in PAIRS) + " |", "|---|" + "---|---|" * len(PAIRS)]
    for mk in MODELS:
        row = []
        for p in PAIRS:
            for m in ("adversarial", "llm_judge_x"):
                row.append(fmt_ci(*did[(p, mk, m)]) if (p, mk, m) in did else "n/a")
        out.append(f"| {mk} | " + " | ".join(row) + " |")
    out.append("")
    # ------------------------------------------------------------------ interaction
    out += ["### Hardness x capability contrast", "",
            "DiD(Qwen235) minus DiD(Llama8) and minus DiD(Qwen30) (model draws are paired on items within each "
            "dataset). Positive = the hardness effect for M is larger on the more capable model.", "",
            "| pair | method | 235B - 8B [CI] | 235B - 30B [CI] |", "|---|---|---|---|"]
    for p in PAIRS:
        for m in ("adversarial", "llm_judge_x", "llm_judge", "p_true_bc", "single_call"):
            cells = []
            for other in ("Llama8", "Qwen30"):
                a, o = did.get((p, "Qwen235", m)), did.get((p, other, m))
                if a is None or o is None or a[0] is None or o[0] is None:
                    cells.append("n/a")
                else:
                    cells.append(fmt_ci(a[0] - o[0], a[1] - o[1]))
            out.append(f"| {p} | {SHORT[m]} | {cells[0]} | {cells[1]} |")
    out.append("")
    # ------------------------------------------------------------------ XJ along both axes
    out += ["### XJ minus TL AUROC on every dataset (task-hardness axis within a model; capability axis within a dataset)", "",
            "| dataset | " + " | ".join(MODELS) + " |", "|---|" + "---|" * len(MODELS)]
    for ds in DATASETS:
        row = []
        for mk in MODELS:
            if (ds, mk) not in stats:
                row.append("n/a")
                continue
            s = stats[(ds, mk)]
            d = s["llm_judge_x"]["draws"] - s["token_logprobs"]["draws"]
            pt = None if s["llm_judge_x"]["auroc"] is None or s["token_logprobs"]["auroc"] is None else s["llm_judge_x"]["auroc"] - s["token_logprobs"]["auroc"]
            row.append(fmt_ci(pt, d))
        out.append(f"| {ds} | " + " | ".join(row) + " |")
    out.append("")
    # ------------------------------------------------------------------ data quality
    out += ["## 5. Completeness and parse failures (n of the run; parse failures / missing confidences per method)", ""]
    for ds in DATASETS:
        for mk in MODELS:
            if (ds, mk) not in stats:
                out.append(f"- {ds}/{mk}: MISSING")
                continue
            s = stats[(ds, mk)]
            iss = {SHORT[m]: (v["parse_fail"], v["missing"]) for m, v in s.items() if v["parse_fail"] or v["missing"]}
            inc = [SHORT[m] for m, v in s.items() if not v["complete"]]
            out.append(f"- {ds}/{mk}: n={sorted({v['n'] for v in s.values()})}, incomplete={inc or 'none'}, "
                       f"(parse_fail, missing) {iss or 'none'}")
    out.append("")
    out += READING
    path = ROOT / "reports" / "matched_pairs.md"
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
