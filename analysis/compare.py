"""Cross-run tables and plots, built only from results/runs.csv and
results/predictions.parquet (no API calls).

    python -m analysis.compare

Writes (human-facing outputs, in paper/)
- reports/comparison.md / .csv   one row per run (everything)
- reports/matrix1.md             Matrix 1: rows = task (x model), cols = method,
                               cell = AUROC / ECE / cov@95 / cov@90 / acc / calls
                               per item; plus a raw-vs-calibrated table
- reports/matrix2.md / .csv      Matrix 2: classifier by number of classes k,
                               mean [min-max] over random label subsets
- reports/matrix3.md / .csv      Matrix 3: easy vs hard label subsets at the same k
- reports/figures/m1_risk_coverage__<task>__<model>.png   methods overlaid
- reports/figures/m2_by_k.png    AUROC, ECE, cov@90, accuracy, granularity,
                               invalid-label rate vs k
- reports/figures/m3_easy_hard.png
- reports/uncertainty.md / .csv  paired cluster-bootstrap CIs (AUROC, ECE, cov@95/90),
                               error counts, ties with the row's best, P(best),
                               DeLong best vs runner-up (Holm), RewardBench order
                               effect and chat-hard, Matrix 3 easy-vs-hard CIs
                               (analysis/uncertainty.py); AUROC CIs + tie markers
                               also go into matrix1.md, the easy-vs-hard CIs into matrix3.md
- reports/figures/m1_auroc_ci.png  forest plot of AUROC CIs per Matrix 1 row
- spend summary (paid APIs) at the end of comparison.md

Run selection: Matrix 1 uses full-label-set runs with the largest n <= 200
(n is shown if it is not 200). Matrix 2 uses, per (task variant, method,
model), the run with the most scored items among n_requested in [50, 100];
partial runs are marked with *.
"""

from __future__ import annotations

import csv
from functools import lru_cache

import numpy as np
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from analysis.aggregate import aggregate_by_k, drop_superseded, fmt_summary, pick_runs  # noqa: E402
from analysis.confusability import confusability  # noqa: E402
from analysis.label_sets import load_label_sets, mean_pair_confusion  # noqa: E402
from analysis import uncertainty as U  # noqa: E402
from harness import metrics as M  # noqa: E402
from harness import pricing, store  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
PAPER_DIR = ROOT / "reports"
FIG_DIR = PAPER_DIR / "figures"

METHOD_ORDER = ["verbalized_numeric", "verbalized_categorical", "self_consistency", "p_true", "token_logprobs",
                "llm_judge", "adversarial", "p_true_bc", "verbalized_bc"]
# fixed categorical slots (color follows the method, never its rank)
METHOD_COLOR = {"verbalized_numeric": "#2a78d6", "verbalized_categorical": "#eb6834",
                "self_consistency": "#1baf7a", "p_true": "#eda100", "token_logprobs": "#e87ba4",
                "llm_judge": "#8a5cd1", "adversarial": "#2bb3c0",
                # Bouchard & Chauhan reflexive scorers (methods/reflexive_bc.py)
                "p_true_bc": "#b8860b", "verbalized_bc": "#1f4e9c"}
# methods whose answer call is re-used from verbalized_numeric (not in their own usd)
REUSES_VN = {"p_true", "llm_judge", "adversarial", "p_true_bc", "verbalized_bc"}
MODEL_STYLE = [("-", "o"), ("--", "s"), (":", "^")]
INK, INK_2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

COLUMNS = [
    "agent_type", "task", "variant", "k", "subset_id", "method", "model", "prompt_version", "unit", "n", "n_items",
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
        # structured tasks: metrics are per unit (field / call); n_items = items, item_level = all-units-correct
        "unit": m.get("unit") or "item", "n_items": m.get("n_items") or m["n"], "item_level": m.get("item_level"),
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

AGENT_ORDER = ["classifier", "extraction", "tool_use", "code", "llm_judge"]
# how correctness and the confidence unit are defined, per task (Matrix 1 row notes)
ROW_NOTES = {
    "banking77": "unit = message; correct = predicted intent label == gold label (77 labels).",
    "clinc150": "unit = query; correct = predicted intent label == gold label (150 in-scope labels).",
    "rewardbench": "unit = pair; correct = the agent judge picks the human-preferred response (A/B). "
                   "`rewardbench` = seeded A/B order, `rewardbench-flip` = the same 200 pairs with A and B swapped.",
    "sroie": "unit = **field** (company, date, address, total; 4 per receipt, 800 units at n=200 receipts); correct = "
             "exact match after light normalization (case, whitespace, edge punctuation; total compared at 2 dp). "
             "All methods give one confidence per field from one reply per receipt (p_true / llm_judge rate all four "
             "fields in one call, adversarial critiques and re-rates all four in its two calls). The per-receipt "
             "'all 4 fields correct' rate (confidence = product of field confidences) is in the per-item table.",
    "bfcl": "unit = **function call** (BFCL v3 simple / multiple / parallel, 67/67/66 items); correct = minimal BFCL "
            "AST match (function name, required/allowed params, types, accepted values; parallel calls matched "
            "order-free). Each predicted call is a unit; if the agent made fewer calls than needed, each call short is "
            "an extra wrong unit with no confidence. Per-item = BFCL's own rule (right number of calls, all matched).",
    "bfcl_mt": "unit = **trajectory** (BFCL v4 multi_turn_base, 200 multi-turn tasks; the tool-use row); correct = "
               "BFCL's multi_turn_checker (per user turn: non-empty, environment state equal to the ground truth's, "
               "ground-truth execution results present). The agent runs in BFCL's prompting mode, its calls executed "
               "by the task's safe executor. Every method rates the same greedy rollout except self_consistency (5 "
               "sampled rollouts clustered by per-turn environment state). verbalized_* = a follow-up question in the "
               "agent's own conversation after the rollout; token_logprobs = geometric-mean token probability of the "
               "agent's call messages (methods/trajectory.py).",
    "humanevalplus": "unit = **problem** (163 of 164 HumanEval+ problems; HumanEval/32's test is broken and excluded); "
                     "correct = the full EvalPlus test (base + plus inputs) passes in the sandbox. token_logprobs = "
                     "geometric-mean token probability of the code (a weak proxy); self_consistency = share of 5 "
                     "samples in the largest cluster of identical outputs on the test inputs (functional, not text); "
                     "adversarial = the critic names a failing input instead of 'a different answer'.",
}


def _agent_sort(a: str) -> int:
    return AGENT_ORDER.index(a) if a in AGENT_ORDER else len(AGENT_ORDER)


def matrix1(rows: list[dict]) -> str:
    full = drop_superseded([r for r in rows if not r["label_subsampled"] and r["n_requested"] >= 100])
    sel = pick_runs(full, n_cap=200)
    if not sel:
        return "# Matrix 1\n\nNo runs yet.\n"
    methods = sorted({r["method"] for r in sel}, key=_method_sort)
    agent = {r["variant"]: r["agent_type"] or "" for r in sel}
    # rows = task variant (e.g. rewardbench-flip is its own row) x model
    tm = sorted({(r["variant"], r["model"]) for r in sel}, key=lambda x: (_agent_sort(agent[x[0]]), x))
    by = {(r["variant"], r["model"], r["method"]): r for r in sel}
    hdr = "| agent type | task (k) | unit | model | " + " | ".join(methods) + " |"
    lines = [hdr, "|---|---|---|---|" + "---|" * len(methods)]
    cost = ["| task | model | " + " | ".join(methods) + " |", "|---|---|" + "---|" * len(methods)]
    unc = m1_uncertainty(sel)
    for task, model in tm:
        ur = unc.get((task, model))
        k = next(r["k"] for r in sel if r["variant"] == task and r["model"] == model)
        vn = by.get((task, model, "verbalized_numeric"))
        vn_item = vn["usd"] / vn["n_items"] if vn and vn["usd"] is not None and vn["n_items"] else None
        cc = []
        for meth in methods:
            r = by.get((task, model, meth))
            if r is None or r["usd"] is None or not r["n_items"]:
                cc.append("—")
                continue
            per = r["usd"] / r["n_items"]  # per item (receipt / problem / request), not per unit
            if meth in REUSES_VN and vn_item is not None:
                per += vn_item * (r["avg_calls_total"] - r["avg_calls"])  # re-used answer call(s)
            cc.append("free tier" if per == 0 else f"${per * 1000:.3f}")
        cost.append(f"| {task} | {model} | " + " | ".join(cc) + " |")
        cells, unit = [], "item"
        for meth in methods:
            r = by.get((task, model, meth))
            if r is None:
                cells.append("—")
                continue
            unit = r["unit"]
            nn = f"n={r['n_items']}" + ("" if r["unit"] == "item" else f", {r['n']} {r['unit']}s")
            note = ("" if r["n_items"] == 200 and r["unit"] == "item" else f" ({nn})") + ("" if r["complete"] else "*")
            uc = (ur or {}).get("cells", {}).get(meth)
            au = (f"{fmt(r['auroc'])} [{uc['auroc']['lo']:.2f}, {uc['auroc']['hi']:.2f}]{tie_mark(ur, meth)}"
                  if uc and uc["auroc"]["lo"] is not None and r["auroc"] is not None else fmt(r["auroc"]))
            cells.append(f"{au} / {fmt(r['ece'])} / {pct(r['cov_at_p95'])} / {pct(r['cov_at_p90'])} / "
                         f"{pct(r['accuracy'])} / {r['avg_calls_total']:g}{note}")
        label = f"{task} ({k})" if k else task
        lines.append(f"| {agent[task]} | {label} | {unit} | {model} | " + " | ".join(cells) + " |")
    notes = [f"- **{t}**: {ROW_NOTES[t]}" for t in ROW_NOTES if any(r["task"] == t for r in sel)]
    cal = ["| task | model | method | ECE raw | ECE Platt | ECE isotonic | Brier raw | Brier Platt | "
           "cov@95 raw / Platt | cov@90 raw / Platt / iso | mean conf | distinct values |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(sel, key=lambda r: (r["variant"], r["model"], _method_sort(r["method"]))):
        cal.append(f"| {r['variant']} | {r['model']} | {r['method']} | {fmt(r['ece'])} | {fmt(r['ece_platt'])} | "
                   f"{fmt(r['ece_isotonic'])} | {fmt(r['brier'])} | {fmt(r['brier_platt'])} | "
                   f"{pct(r['cov_at_p95'])} / {pct(r['cov_at_p95_platt'])} | "
                   f"{pct(r['cov_at_p90'])} / {pct(r['cov_at_p90_platt'])} / {pct(r['cov_at_p90_isotonic'])} | "
                   f"{pct(r['mean_confidence'])} | {r['n_distinct']} |")
    for task, model in tm:
        plot_m1_overlay([r for r in sel if r["variant"] == task and r["model"] == model], task, model)
    return ("# Matrix 1: confidence method × agent type\n\nGenerated by `python -m analysis.compare`. "
            "Cell = **AUROC / ECE / coverage@95% precision / coverage@90% precision / accuracy / calls per item** "
            "(calls include the answer call re-used from verbalized_numeric for p_true, llm_judge and "
            "adversarial, so their accuracy equals verbalized_numeric's). Metrics are over the row's **unit** "
            "(the thing one confidence is about; see the row notes); calls are per item. "
            "Full label set, n = 200 items unless noted; * = partial run.\n\n"
            f"AUROC is shown with its 95% paired cluster-bootstrap CI ({U.B_DEFAULT:,} resamples; clusters = receipt "
            "for SROIE, request for BFCL, item elsewhere). **★** = best AUROC in the row; **≈** = tied with best "
            "(the CI of best − method includes 0); no mark = reliably worse than best. CIs for ECE / coverage, "
            "error counts, P(best) and DeLong tests: `uncertainty.md`.\n\n" + "\n".join(lines)
            + "\n\n### Row notes: correctness and confidence units\n\n" + "\n".join(notes)
            + "\n\n## Cost per item (USD per 1,000 items, list prices in harness/pricing.py)\n\n"
            "Per item = per message / pair / receipt / request / problem (not per unit). Includes the re-used "
            "verbalized_numeric answer call for p_true / llm_judge / adversarial.\n\n"
            + "\n".join(cost) + "\n" + item_level_table(sel) + by_unit_group(sel) + position_bias(sel)
            + "\n## Raw vs post-hoc calibrated (2-fold cross-fit Platt / isotonic, no extra calls)\n\n"
            + "\n".join(cal) + "\n" + by_item_group(sel)
            + "\nRisk–coverage overlays: `figures/m1_risk_coverage__<task>__<model>.png`.\n")


def item_level_table(sel: list[dict]) -> str:
    """Per-item metrics of unit-scored rows: correct = every unit correct,
    confidence = product of the unit confidences."""
    rs = sorted([r for r in sel if r["item_level"]], key=lambda r: (r["variant"], r["model"], _method_sort(r["method"])))
    if not rs:
        return ""
    lines = ["| task | model | method | items | all units correct | AUROC | ECE | cov@95 | cov@90 | mean conf | "
             "items with a confidence |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rs:
        il = r["item_level"]
        lines.append(f"| {r['variant']} | {r['model']} | {r['method']} | {r['n_items']} | {pct(il['accuracy'])} | "
                     f"{fmt(il['auroc'])} | {fmt(il['ece'])} | "
                     f"{pct(_cov(il['coverage_at_precision'], 0.95).get('coverage'))} | "
                     f"{pct(_cov(il['coverage_at_precision'], 0.90).get('coverage'))} | {pct(il['mean_confidence'])} | "
                     f"{il.get('n_with_confidence')} |")
    return ("\n## Per item for unit-scored rows (extraction: all 4 fields right; tool use: BFCL item correct)\n\n"
            "Confidence of an item = product of its unit confidences (None if any is missing).\n\n"
            + "\n".join(lines) + "\n")


def by_unit_group(sel: list[dict]) -> str:
    """Per-unit metrics split by unit group (SROIE: field; BFCL: category),
    recomputed from the stored records via the task's own grader."""
    from tasks import get_task
    preds = _predictions()
    out = []
    for r in sorted([r for r in sel if r["unit"] != "item"],
                    key=lambda r: (r["variant"], r["model"], _method_sort(r["method"]))):
        task = get_task(r["task"])
        groups: dict[str, list[dict]] = {}
        for rec in preds.get(r["run_id"]) or []:
            for u in task.units(rec):
                groups.setdefault(u["group"], []).append(u)
        for g, us in groups.items():
            out.append((r, g, M.compute_all(us)))
    if not out:
        return ""
    lines = ["| task | model | method | group | units | accuracy | AUROC | ECE | cov@95 | cov@90 | mean conf |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r, g, m in out:
        lines.append(f"| {r['variant']} | {r['model']} | {r['method']} | {g} | {m['n']} | {pct(m['accuracy'])} | "
                     f"{fmt(m['auroc'])} | {fmt(m['ece'])} | "
                     f"{pct(_cov(m['coverage_at_precision'], 0.95).get('coverage'))} | "
                     f"{pct(_cov(m['coverage_at_precision'], 0.90).get('coverage'))} | {pct(m['mean_confidence'])} |")
    return ("\n## Per unit, by field (SROIE) / category (BFCL)\n\n" + "\n".join(lines) + "\n")


def position_bias(sel: list[dict]) -> str:
    """RewardBench seeded vs flipped A/B order on the same pairs: accuracy by
    chosen position, pick-A rate, order consistency, and metrics pooled over
    both orders (2n records, chosen = A in exactly half)."""
    preds = _predictions()
    by = {(r["variant"], r["model"], r["method"]): r for r in sel}
    pairs = sorted({(r["model"], r["method"]) for r in sel if r["variant"] == "rewardbench-flip"
                    and ("rewardbench", r["model"], r["method"]) in by}, key=lambda x: (x[0], _method_sort(x[1])))
    if not pairs:
        return ""
    lines = ["| model | method | acc seeded / flipped / pooled | acc when chosen = A / B (pooled) | picks A (pooled) | "
             "same verdict both orders | AUROC seeded / flipped / pooled | ECE pooled | cov@90 pooled | "
             "mean conf pooled |", "|---|---|---|---|---|---|---|---|---|---|"]
    rank = {}
    for model, meth in pairs:
        a, b = by[("rewardbench", model, meth)], by[("rewardbench-flip", model, meth)]
        ra, rb = preds.get(a["run_id"]) or [], preds.get(b["run_id"]) or []
        pooled = ra + rb
        m = M.compute_all(pooled)
        pos = lambda p: [x for x in pooled if ((x.get("extra") or {}).get("item") or {}).get("chosen_position") == p]  # noqa: E731
        accp = {p: (sum(bool(x["correct"]) for x in pos(p)) / len(pos(p))) if pos(p) else None for p in "AB"}
        pick_a = sum(x.get("answer") == "A" for x in pooled) / len(pooled) if pooled else None
        fb = {x["item_id"]: x for x in rb}
        both = [(x, fb[x["item_id"]]) for x in ra if x["item_id"] in fb]
        flipv = {"A": "B", "B": "A"}
        consistent = (sum(x["answer"] is not None and flipv.get(x["answer"]) == y["answer"] for x, y in both)
                      / len(both)) if both else None
        rank[meth] = (a["auroc"], b["auroc"], m["auroc"])
        lines.append(f"| {model} | {meth} | {pct(a['accuracy'])} / {pct(b['accuracy'])} / {pct(m['accuracy'])} | "
                     f"{pct(accp['A'])} / {pct(accp['B'])} | {pct(pick_a)} | {pct(consistent)} | "
                     f"{fmt(a['auroc'])} / {fmt(b['auroc'])} / {fmt(m['auroc'])} | {fmt(m['ece'])} | "
                     f"{pct(_cov(m['coverage_at_precision'], 0.90).get('coverage'))} | {pct(m['mean_confidence'])} |")
    order = lambda i: " > ".join(f"{k} ({v[i]:.3f})" for k, v in sorted(rank.items(), key=lambda kv: -(kv[1][i] or 0)))  # noqa: E731
    return ("\n## RewardBench position bias: every pair in both orders\n\n"
            "Seeded = the original per-item A/B order (chosen = A in 87/200); flipped = the same 200 pairs with A and "
            "B swapped; pooled = both (400 judgments, chosen = A in exactly 200). *Same verdict* = the agent picks the "
            "same underlying response in both orders.\n\n" + "\n".join(lines)
            + "\n\nAUROC ranking — seeded: " + order(0) + "\n\nflipped: " + order(1) + "\n\npooled: " + order(2) + "\n")


def by_item_group(sel: list[dict], field: str = "section") -> str:
    """Per-group metrics for runs whose records carry extra["item"][field]
    (RewardBench sections). Metrics are recomputed on each group's records."""
    preds = _predictions()
    out = []
    for r in sorted(sel, key=lambda r: (r["variant"], r["model"], _method_sort(r["method"]))):
        recs = preds.get(r["run_id"]) or []
        groups: dict[str, list[dict]] = {}
        for rec in recs:
            g = ((rec.get("extra") or {}).get("item") or {}).get(field)
            if g is not None:
                groups.setdefault(g, []).append(rec)
        for g, rs in groups.items():
            m = M.compute_all(rs)
            out.append((r, g, m))
    if not out:
        return ""
    lines = ["| task | model | method | " + field + " | n | accuracy | AUROC | ECE | cov@95 | cov@90 | mean conf |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r, g, m in out:
        lines.append(f"| {r['variant']} | {r['model']} | {r['method']} | {g} | {m['n']} | {pct(m['accuracy'])} | "
                     f"{fmt(m['auroc'])} | {fmt(m['ece'])} | "
                     f"{pct(_cov(m['coverage_at_precision'], 0.95).get('coverage'))} | "
                     f"{pct(_cov(m['coverage_at_precision'], 0.90).get('coverage'))} | {pct(m['mean_confidence'])} |")
    return f"\n## By {field} (recomputed per group; small n per group, read AUROC/ECE with care)\n\n" \
        + "\n".join(lines) + "\n"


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
    fig.savefig(FIG_DIR / f"m1_risk_coverage__{task}__{model.replace('/', '-')}.png")  # '/' in e.g. deepinfra/...
    plt.close(fig)


# --------------------------------------------------------------------------- Matrix 1 uncertainty

POOLED_RB = "rewardbench (both orders)"


def _units(r: dict, recs: list[dict]) -> tuple[list, list, list]:
    """(cluster, confidence, correct) per scoring unit of a run: structured
    tasks -> task.units() clustered by item (receipt / request); else one unit
    per item. Pooled RewardBench records share a pair's item_id, so the pair
    is the cluster."""
    from tasks import get_task
    if r["unit"] != "item":
        task = get_task(r["task"])
        us = [u for rec in recs for u in task.units(rec)]
    else:
        us = recs
    return [u["item_id"] for u in us], [u["confidence"] for u in us], [bool(u["correct"]) for u in us]


def m1_rows(sel: list[dict]) -> list[tuple[str, str, dict[str, tuple]]]:
    """Matrix 1 rows as (row label, model, {method: units}), plus RewardBench
    pooled over both A/B orders (clustered by pair)."""
    preds = _predictions()
    agent = {r["variant"]: r["agent_type"] or "" for r in sel}
    out = []
    for task, model in sorted({(r["variant"], r["model"]) for r in sel}, key=lambda x: (_agent_sort(agent[x[0]]), x)):
        rs = sorted([r for r in sel if r["variant"] == task and r["model"] == model], key=lambda r: _method_sort(r["method"]))
        out.append((task, model, {r["method"]: _units(r, preds.get(r["run_id"]) or []) for r in rs}))
    by = {(r["variant"], r["model"], r["method"]): r for r in sel}
    for model in sorted({r["model"] for r in sel if r["variant"] == "rewardbench-flip"}):
        meths = {}
        for meth in sorted({r["method"] for r in sel if r["model"] == model}, key=_method_sort):
            a, b = by.get(("rewardbench", model, meth)), by.get(("rewardbench-flip", model, meth))
            if a and b:
                meths[meth] = _units(a, (preds.get(a["run_id"]) or []) + (preds.get(b["run_id"]) or []))
        if meths:
            out.append((POOLED_RB, model, meths))
    return out


_UNC_CACHE: dict = {}


def m1_uncertainty(sel: list[dict], b: int = U.B_DEFAULT, seed: int = U.SEED) -> dict:
    """{(row, model): bootstrap_row result}, with Holm-adjusted DeLong p-values
    across rows (family = every row with >= 2 scored methods)."""
    key = (tuple(sorted(r["run_id"] for r in sel)), b, seed)
    if key in _UNC_CACHE:
        return _UNC_CACHE[key]
    res = {}
    for i, (task, model, meths) in enumerate(m1_rows(sel)):
        res[(task, model)] = U.bootstrap_row(meths, b, seed + i)
        res[(task, model)]["methods"] = meths
    tested = [k for k, v in res.items() if v["delong"]]
    for k, p in zip(tested, U.holm([res[k]["delong"]["p"] for k in tested])):
        res[k]["delong"]["p_holm"] = p
    _UNC_CACHE[key] = res
    return res


def ci_fmt(c: dict, pct_: bool = False) -> str:
    """'0.77 [0.70, 0.83]' (or '55% [41%, 66%]')."""
    if c is None or c.get("point") is None:
        return "n/a"
    f = (lambda x: f"{100 * x:.0f}%") if pct_ else (lambda x: f"{x:.3f}")
    g = (lambda x: f"{100 * x:.0f}%") if pct_ else (lambda x: f"{x:.2f}")
    if c.get("lo") is None:
        return f(c["point"])
    return f"{f(c['point'])} [{g(c['lo'])}, {g(c['hi'])}]"


def tie_mark(res: dict, meth: str) -> str:
    """'★' = best AUROC in the row, '≈' = difference CI to best includes 0."""
    if res is None or res["best"] is None:
        return ""
    if meth == res["best"]:
        return "★"
    d = res["diffs"].get(meth)
    return "≈" if d and d["tied"] else ""


def _signed(c: dict) -> str:
    if c is None or c.get("point") is None:
        return "n/a"
    return f"{c['point']:+.3f} [{c['lo']:+.2f}, {c['hi']:+.2f}]" if c.get("lo") is not None else f"{c['point']:+.3f}"


def uncertainty_md(sel: list[dict], b: int = U.B_DEFAULT, seed: int = U.SEED) -> tuple[str, list[dict]]:
    """reports/uncertainty.md + flat rows for uncertainty.csv."""
    res = m1_uncertainty(sel, b, seed)
    preds = _predictions()
    flat: list[dict] = []
    out = ["# Uncertainty: bootstrap CIs, ties and DeLong tests\n",
           f"Generated by `python -m analysis.compare` from `results/predictions.parquet` (no API calls). "
           f"**Paired cluster bootstrap**, {b:,} resamples, seed {seed} (+ row index). Clusters = the independent "
           "units: SROIE receipt (4 fields), BFCL request (its calls), RewardBench pooled over both orders = pair "
           "(2 judgments); elsewhere the item. Within a row every method uses the same resampled clusters, so "
           "the difference CIs are paired. CIs are 95% percentile intervals. *errors* = wrong units that have a "
           "confidence (what AUROC rests on; BFCL missed calls have no confidence and only enter coverage). "
           "**best − method** is the AUROC difference to the row's best method (point estimate); a method is "
           "**tied with best** (≈) when that CI includes 0. When a method covers fewer items than the best "
           "(HumanEval+ self-consistency, n = 109) the difference is computed on the items both have. "
           "P(best) = share of resamples in which the method has the highest AUROC.\n"]
    out.append("\n## Matrix 1: per cell and per row\n")
    for (task, model), r in res.items():
        cells = r["cells"]
        errs = {m: c["n_errors"] for m, c in cells.items()}
        out.append(f"\n### {task} / {model}\n")
        out.append(f"{r['n_clusters']} clusters. Best by AUROC: **{r['best'] or 'n/a'}**. "
                   f"Errors per method: {min(errs.values())}–{max(errs.values())}.\n")
        out.append("| method | units | errors | AUROC [95% CI] | CI width | ECE | cov@95 | cov@90 | best − method (AUROC) | "
                   "verdict | P(best) |")
        out.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for m, c in cells.items():
            a = c["auroc"]
            width = None if a["lo"] is None else a["hi"] - a["lo"]
            d = r["diffs"].get(m)
            verdict = ("**best**" if m == r["best"] else "tied with best" if d and d["tied"] else
                       "worse than best" if d else "n/a (AUROC undefined)")
            extra = f" (on {d['n_common_clusters']} common)" if d and d["on_common_subset"] else ""
            out.append(f"| {m} | {c['n_units']} | {c['n_errors']} | {ci_fmt(a)} | {fmt(width)} | {ci_fmt(c['ece'])} | "
                       f"{ci_fmt(c['cov95'], True)} | {ci_fmt(c['cov90'], True)} | "
                       f"{'—' if m == r['best'] else _signed(d) + extra} | {verdict} | {pct(r['p_best'].get(m))} |")
            for k in U.METRICS:
                flat.append({"section": "matrix1", "row": task, "model": model, "method": m, "metric": k,
                             "point": c[k]["point"], "lo": c[k]["lo"], "hi": c[k]["hi"],
                             "undefined_draws": c[k]["undefined_draws"], "n_units": c["n_units"],
                             "n_clusters": c["n_clusters"], "n_errors": c["n_errors"], "is_best": m == r["best"],
                             "tied_with_best": bool(d and d["tied"]), "p_best": r["p_best"].get(m)})
            if d:
                flat.append({"section": "matrix1_diff", "row": task, "model": model, "method": m,
                             "metric": f"auroc_best_minus_method (best={r['best']})", "point": d["point"],
                             "lo": d["lo"], "hi": d["hi"], "undefined_draws": d["undefined_draws"],
                             "n_clusters": d["n_common_clusters"], "tied_with_best": d["tied"]})
    # DeLong
    out.append("\n## DeLong test: best vs runner-up per row (Holm-adjusted across rows)\n")
    out.append("Classic paired DeLong (fast midrank version) where both methods score the same units with the same "
               "correctness; otherwise (different answers, so different correct/wrong labels; BFCL's per-method calls; "
               "clustered units) the clustered generalization: the same placement values as per-unit influence terms, "
               "summed per cluster. Two-sided p from the normal approximation; Holm over the rows below.\n")
    out.append("| row | model | best | runner-up | AUROC best / runner-up | diff | SE | z | p | p (Holm) | test |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for (task, model), r in res.items():
        dl = r["delong"]
        if not dl:
            continue
        out.append(f"| {task} | {model} | {dl['a']} | {dl['b']} | {dl['auc_a']:.3f} / {dl['auc_b']:.3f} | "
                   f"{dl['diff']:+.3f} | {dl['se']:.3f} | {dl['z']:.2f} | {dl['p']:.3f} | {dl['p_holm']:.3f} | "
                   f"{dl['test']} |")
        flat.append({"section": "delong", "row": task, "model": model, "method": f"{dl['a']} vs {dl['b']}",
                     "metric": "auroc_diff", "point": dl["diff"], "se": dl["se"], "z": dl["z"], "p": dl["p"],
                     "p_holm": dl["p_holm"], "test": dl["test"]})
    # position bias
    by = {(r["variant"], r["model"], r["method"]): r for r in sel}
    pairs = sorted({(r["model"], r["method"]) for r in sel if r["variant"] == "rewardbench-flip"
                    and ("rewardbench", r["model"], r["method"]) in by}, key=lambda x: (x[0], _method_sort(x[1])))
    if pairs:
        out.append("\n## RewardBench: does the A/B order change AUROC? (flipped − seeded, paired over the same pairs)\n")
        out.append("| model | method | AUROC seeded | AUROC flipped | flipped − seeded [95% CI] |")
        out.append("|---|---|---|---|---|")
        for i, (model, meth) in enumerate(pairs):
            sa, fa = by[("rewardbench", model, meth)], by[("rewardbench-flip", model, meth)]
            e = U.order_effect(_units(sa, preds.get(sa["run_id"]) or []), _units(fa, preds.get(fa["run_id"]) or []),
                               b, seed + 100 + i)
            out.append(f"| {model} | {meth} | {fmt(e['seeded'])} | {fmt(e['flipped'])} | {_signed(e)} |")
            flat.append({"section": "order_effect", "row": "rewardbench", "model": model, "method": meth,
                         "metric": "auroc_flipped_minus_seeded", "point": e["point"], "lo": e["lo"], "hi": e["hi"]})
        # chat-hard
        out.append("\n## RewardBench chat-hard section: AUROC per method\n")
        out.append("Seeded order (50 pairs) and both orders pooled (100 judgments, clustered by pair). "
                   "'Below 0.5' = more confident on wrong verdicts than right ones.\n")
        out.append("| model | method | seeded: errors / AUROC [95% CI] | pooled: errors / AUROC [95% CI] |")
        out.append("|---|---|---|---|")
        for i, (model, meth) in enumerate(pairs):
            sa, fa = by[("rewardbench", model, meth)], by[("rewardbench-flip", model, meth)]
            hard = lambda run: [x for x in preds.get(run["run_id"]) or []  # noqa: E731
                                if ((x.get("extra") or {}).get("item") or {}).get("section") == "chat-hard"]
            cells = []
            for recs in (hard(sa), hard(sa) + hard(fa)):
                cl, cf, yy = _units(sa, recs)
                bt = U.bootstrap_row({meth: (cl, cf, yy)}, b, seed + 200 + i)["cells"][meth]
                cells.append(f"{bt['n_errors']} / {ci_fmt(bt['auroc'])}")
                flat.append({"section": "chat_hard", "row": "seeded" if len(recs) == len(hard(sa)) else "pooled",
                             "model": model, "method": meth, "metric": "auroc", "point": bt["auroc"]["point"],
                             "lo": bt["auroc"]["lo"], "hi": bt["auroc"]["hi"], "n_errors": bt["n_errors"]})
            out.append(f"| {model} | {meth} | {cells[0]} | {cells[1]} |")
    out.append("\nForest plot: `figures/m1_auroc_ci.png`. Matrix 3 easy-vs-hard intervals: see `matrix3.md` "
               "and the section below.\n")
    plot_m1_ci(res)
    return "\n".join(out), flat


def plot_m1_ci(res: dict) -> None:
    """Forest plot: one panel per Matrix 1 row, AUROC point + 95% CI per method;
    best = filled diamond, tied with best = filled circle, worse = hollow circle."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    rows = [(k, v) for k, v in res.items() if v["best"]]
    ncol = 2
    nrow = (len(rows) + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(12, 2.35 * nrow), dpi=150, squeeze=False)
    for ax, ((task, model), r) in zip(axes.flat, rows):
        _style(ax)
        ms = [m for m in r["cells"] if r["cells"][m]["auroc"]["point"] is not None]
        for i, m in enumerate(ms):
            a, color = r["cells"][m]["auroc"], METHOD_COLOR.get(m, INK_2)
            y = len(ms) - 1 - i
            if a["lo"] is not None:
                ax.plot([a["lo"], a["hi"]], [y, y], color=color, lw=2, solid_capstyle="round")
            best, tied = m == r["best"], bool(r["diffs"].get(m, {}).get("tied"))
            ax.plot(a["point"], y, marker="D" if best else "o", ms=8 if best else 7, color=color,
                    mfc=color if (best or tied) else "white", mec=color, mew=1.5, ls="none")
            ax.text(1.005, y, f"{a['point']:.2f}  err={r['cells'][m]['n_errors']}"
                    + ("  best" if best else "  tied" if tied else ""), transform=ax.get_yaxis_transform(),
                    fontsize=7, color=INK_2, va="center")
        ax.axvline(0.5, color=INK_2, ls=":", lw=1)
        ax.set_yticks(range(len(ms)))
        ax.set_yticklabels(list(reversed(ms)), fontsize=7, color=INK)
        ax.set_xlim(0.2, 1.0)
        ax.set_title(f"{task} / {model}", fontsize=9, color=INK, loc="left")
    for ax in list(axes.flat)[len(rows):]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("AUROC (95% paired-bootstrap CI; dotted = chance)", fontsize=8, color=INK)
    fig.suptitle("Matrix 1: AUROC with 95% CIs per row (◆ best, ● tied with best: difference CI includes 0, "
                 "○ worse than best)", fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0, 0.93, 0.97))
    fig.savefig(FIG_DIR / "m1_auroc_ci.png")
    plt.close(fig)


# --------------------------------------------------------------------------- Matrix 2

M2_METRICS =["accuracy", "mean_confidence", "auroc", "ece", "cov_at_p95", "cov_at_p90",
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


M3_U_METRICS = (("ece", "ECE", False), ("cov90", "cov@90", True), ("accuracy", "accuracy", True),
                ("auroc", "AUROC", False))


def m3_uncertainty(rows: list[dict], b: int = U.B_DEFAULT, seed: int = U.SEED) -> tuple[str, list[dict]]:
    """Bootstrap CIs of hard - easy (same k, metrics pooled over the 3 subsets of
    each arm) and of the random-subset k effect k -> 77, plus their difference
    (is the confusability effect as large as the k effect?). Arms are different
    items, so they are resampled independently. Main CI: items resampled within
    each subset; second CI: whole subsets resampled (only 3 per arm, so coarse)."""
    eh = pick_runs([r for r in rows if r["selection"] in ("easy", "hard") and 50 <= r["n_requested"] <= 100],
                   n_cap=100)
    if not eh:
        return "", []
    pairs = {(r["method"], r["model"]) for r in eh}
    sel = eh + [r for r in matrix2_runs(rows) if (r["method"], r["model"]) in pairs and r["task"] == "banking77"]
    preds = _predictions()
    arms: dict[tuple, dict] = {}
    for r in sel:
        arms.setdefault((r["method"], r["model"], r["k"], r["selection"]), {})[r["subset_id"] or 0] = \
            preds.get(r["run_id"]) or []
    out = ["\n## Matrix 3: is the easy→hard effect real? (bootstrap)\n",
           f"Banking77, metrics pooled over the 3 subsets of each arm, {b:,} resamples. Easy and hard are different "
           "items, so each arm is resampled on its own. **CI (items)**: items resampled within each subset (main). "
           "**CI (subsets)**: the 3 subsets of each arm resampled whole; with only 3 clusters per arm this is "
           "coarse and is shown as a robustness check. *k effect* = random subsets at k vs full Banking77 "
           "(k = 77, one run of 100 items). *hard−easy − k effect*: CI including 0 = the confusability effect "
           "at fixed k is statistically indistinguishable from the 10/20 → 77 effect. Both k: the average of the "
           "k = 10 and k = 20 effects.\n",
           "| method | metric | k | easy | hard | hard − easy [CI items] | [CI subsets] | k effect k→77 [CI] | "
           "(hard − easy) − (k effect) [CI] |", "|---|---|---|---|---|---|---|---|---|"]
    flat = []
    for mi, (method, model) in enumerate(sorted(pairs, key=lambda x: (_method_sort(x[0]), x[1]))):
        full = arms.get((method, model, 77, "random"))
        dr = {}
        for k in M3_KS:
            for j, s in enumerate(("easy", "hard", "random")):
                a = arms.get((method, model, k, s))
                if a:
                    sd = seed + 1000 * mi + 10 * k + j
                    dr[(k, s, "items")] = U.arm_draws(a, b, sd, cluster_by_subset=False)
                    dr[(k, s, "subsets")] = U.arm_draws(a, b, sd, cluster_by_subset=True)
        f77 = U.arm_draws(full, b, seed + 1000 * mi + 999, cluster_by_subset=False) if full else None
        for key, label, is_pct in M3_U_METRICS:
            def sg(c, is_pct=is_pct):
                if c is None or c["point"] is None:
                    return "n/a"
                f = (lambda x: f"{100 * x:+.0f}") if is_pct else (lambda x: f"{x:+.3f}")
                unit = " pp" if is_pct else ""
                if c["lo"] is None:
                    return f(c["point"]) + unit
                return (f"{f(c['point'])}{unit} [{f(c['lo'])}, {f(c['hi'])}]"
                        + ("" if c["excludes_0"] else " (incl. 0)"))

            for k in M3_KS + ("both",):
                ks = M3_KS if k == "both" else (k,)
                if not all((kk, s, "items") in dr for kk in ks for s in ("easy", "hard")):
                    continue
                avg = lambda s, how, ks=ks: {  # noqa: E731
                    "point": {key: (None if any(dr[(kk, s, how)]["point"][key] is None for kk in ks) else
                                    float(np.mean([dr[(kk, s, how)]["point"][key] for kk in ks])))},
                    key: np.mean([dr[(kk, s, how)][key] for kk in ks], 0)}
                e_i = U.diff_summary(avg("easy", "items"), avg("hard", "items"), key)
                e_s = U.diff_summary(avg("easy", "subsets"), avg("hard", "subsets"), key)
                kd = dd = None
                if f77 and all((kk, "random", "items") in dr for kk in ks):
                    rnd = avg("random", "items")
                    kd = U.diff_summary(rnd, f77, key)
                    # (hard - easy) - (full77 - random_k): build the combined draws directly
                    he = avg("hard", "items")[key] - avg("easy", "items")[key]
                    kk_ = f77[key] - rnd[key]
                    lo, hi, und = U.ci(he - kk_)
                    pt = None if e_i["point"] is None or kd["point"] is None else e_i["point"] - kd["point"]
                    dd = {"point": pt, "lo": lo, "hi": hi, "excludes_0": lo is not None and not (lo <= 0 <= hi)}
                easy_pt = avg("easy", "items")["point"][key]
                hard_pt = avg("hard", "items")["point"][key]
                fv = (lambda v: pct(v)) if is_pct else fmt
                out.append(f"| {method} | {label} | {k} | {fv(easy_pt)} | {fv(hard_pt)} | {sg(e_i)} | "
                           f"{sg(e_s)} | {sg(kd)} | {sg(dd)} |")
                flat.append({"section": "matrix3", "row": f"k={k}", "model": model, "method": method, "metric": key,
                             "easy": easy_pt, "hard": hard_pt, "point": e_i["point"], "lo": e_i["lo"], "hi": e_i["hi"],
                             "lo_subsets": e_s["lo"], "hi_subsets": e_s["hi"],
                             "k_effect": kd["point"] if kd else None, "k_effect_lo": kd["lo"] if kd else None,
                             "k_effect_hi": kd["hi"] if kd else None,
                             "diff_vs_k_effect": dd["point"] if dd else None,
                             "diff_vs_k_effect_lo": dd["lo"] if dd else None,
                             "diff_vs_k_effect_hi": dd["hi"] if dd else None})
    return "\n".join(out) + "\n", flat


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
    m3u, m3u_flat = m3_uncertainty(rows)
    (PAPER_DIR / "matrix3.md").write_text(m3 + m3u, encoding="utf-8")
    if m3_flat:
        with (PAPER_DIR / "matrix3.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(m3_flat[0]))
            w.writeheader()
            w.writerows(m3_flat)
    full = drop_superseded([r for r in rows if not r["label_subsampled"] and r["n_requested"] >= 100])
    unc, unc_flat = uncertainty_md(pick_runs(full, n_cap=200))
    (PAPER_DIR / "uncertainty.md").write_text(unc + m3u, encoding="utf-8")
    unc_flat += m3u_flat
    fields = list(dict.fromkeys(k for d in unc_flat for k in d))
    with (PAPER_DIR / "uncertainty.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(unc_flat)
    print(m1)
    print(m2)
    print(m3)
    print(spend_md())
    print(f"Wrote comparison.md/.csv, matrix1.md, matrix2.md/.csv, matrix3.md/.csv, uncertainty.md/.csv and figures/ in {PAPER_DIR} ({len(rows)} runs)")


if __name__ == "__main__":
    main()
