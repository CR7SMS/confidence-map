"""Binary-classification report (sst2, boolq) for Qwen3-235B -> reports/binary_qwen235.md.

Reuses analysis.uncertainty.bootstrap_row (paired cluster bootstrap, 2000 draws,
AUROC / ECE / cov@95 / cov@90 with 95% CIs and best-minus-method AUROC gaps) and
harness.metrics (risk-coverage curve, distinct values). AURC is computed here
(not in the repo): sort by confidence descending, risk = 1 - cumulative accuracy,
averaged over every coverage level 1/n..n/n (ties broken by a stable sort, i.e.
item order); items with no confidence rank last. Run: python -m analysis.binary_qwen235
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.uncertainty import bootstrap_row
from harness.metrics import risk_coverage_curve  # noqa: F401  (documented dependency of cov@p)

ROOT = Path(__file__).resolve().parent.parent
MODEL = "deepinfra/Qwen/Qwen3-235B-A22B-Instruct-2507"
MODEL_SLUG = MODEL.replace("/", "-")
TASKS = ["sst2", "boolq", "anli", "winogrande"]
METHODS = ["token_logprobs", "single_call", "verbalized_numeric", "verbalized_categorical", "p_true_bc",
           "verbalized_bc", "llm_judge", "llm_judge_x", "self_consistency", "adversarial"]


def aurc(conf, correct) -> float:
    c = np.array([-1.0 if v is None or np.isnan(v) else v for v in conf], dtype=float)
    y = np.asarray(correct, dtype=float)
    order = np.argsort(-c, kind="stable")
    risk = 1 - np.cumsum(y[order]) / np.arange(1, y.size + 1)
    return float(risk.mean())


aurc_itemorder = aurc  # explicit name for the original (tie-order dependent) version


def aurc_step(conf, correct) -> float:
    """Stepwise AURC: items sharing a confidence value form one group, and every item in the group gets the
    cumulative risk measured after the WHOLE group is accepted (no dependence on item order within ties).
    Groups go highest confidence first; items with missing confidence form the last group."""
    c = np.array([-np.inf if v is None or np.isnan(v) else v for v in conf], dtype=float)
    y = np.asarray(correct, dtype=float)
    n = y.size
    order = np.argsort(-c, kind="stable")
    cs, ys = c[order], y[order]
    cum_ok = np.cumsum(ys)
    ends = np.r_[np.flatnonzero(cs[1:] != cs[:-1]), n - 1]
    starts = np.r_[0, ends[:-1] + 1]
    total = 0.0
    for s, e in zip(starts, ends):
        total += (e - s + 1) * (1 - cum_ok[e] / (e + 1))
    return float(total / n)


def tie_diag(conf, correct) -> dict:
    """Share of correct / wrong answers at the method's max score; share of (correct, wrong) pairs with equal score."""
    c = np.array([np.nan if v is None else v for v in conf], dtype=float)
    y = np.asarray(correct, dtype=bool)
    ok = ~np.isnan(c)
    c, y = c[ok], y[ok]
    mx = c.max()
    pc, pw = c[y], c[~y]
    pairs = pc.size * pw.size
    tied = sum(int((pw == v).sum()) * int(n) for v, n in zip(*np.unique(pc, return_counts=True))) if pairs else 0
    return {"max": float(mx), "correct_at_max": float((pc == mx).mean()) if pc.size else None,
            "wrong_at_max": float((pw == mx).mean()) if pw.size else None,
            "tied_pairs": tied / pairs if pairs else None}


def fmt(x, nd=3):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def main():
    pred = pd.read_parquet(ROOT / "results" / "predictions.parquet")
    runs = pd.read_csv(ROOT / "results" / "runs.csv")
    out = ["# Binary classification, Qwen3-235B (sst2, boolq, anli, winogrande)", "",
           f"Model `{MODEL}`, n=1000 per task (seed 0 sample of the pooled split), temperature 0. "
           "AUROC / ECE / coverage use the paired cluster bootstrap in `analysis/uncertainty.py` (2000 draws, 95% "
           "percentile CIs, every method resampled with the same items). Gap = best AUROC minus the method's "
           "AUROC (paired); a CI containing 0 means tied with the best. AURC = area under the risk-coverage "
           "curve (lower is better; computed in `analysis/binary_qwen235.py`). cov@95 / cov@90 = largest share "
           "of all items that can be auto-approved at precision >= 95% / 90%. Distinct = number of distinct "
           "confidence values. $/1k = actual paid cost of the run (all calls, incl. judge model) per 1,000 items. "
           "Note: each method makes its own answer call for token_logprobs / single_call / self_consistency "
           "so accuracy can differ slightly between methods; llm_judge, llm_judge_x, adversarial, p_true_bc "
           "and verbalized_bc score the verbalized_numeric answers.", ""]
    summary = {}
    sanity = ["## Label sanity: wrong verbalized_numeric answer with confidence >= 95", ""]
    for task in TASKS:
        data, meta = {}, {}
        for m in METHODS:
            rid = f"{task}__{m}__{MODEL_SLUG}"
            r = runs[(runs.task == task) & (runs.method == m) & (runs.model == MODEL) & (runs.n == 1000)
                     & (runs.seed == 0)]
            if r.empty:
                continue
            row = r.iloc[-1]
            d = pred[pred.run_id == row.run_id].drop_duplicates("item_id", keep="last").sort_values("item_id")
            if d.empty:
                continue
            conf = [None if pd.isna(v) else float(v) for v in d.confidence]
            data[m] = (d.item_id.tolist(), conf, [bool(v) for v in d.correct])
            meta[m] = {"usd": row.usd, "n": len(d), "distinct": len({c for c in conf if c is not None}),
                       "parse_fail": int((~d.parse_ok.astype(bool)).sum()), "missing": sum(c is None for c in conf),
                       "invalid": int(row.n_invalid_answer) if not pd.isna(row.n_invalid_answer) else 0,
                       "complete": bool(row.complete)}
        if len(data) < len(METHODS):
            print(f"skipping {task}: only {len(data)}/{len(METHODS)} methods have n=1000 runs")
            continue
        res = bootstrap_row(data)
        best = res["best"]
        out += [f"## {task}", ""]
        if "verbalized_numeric" in data:
            y = data["verbalized_numeric"][2]
            out.append(f"Accuracy (verbalized_numeric answers): {np.mean(y):.3f}, errors: {len(y) - sum(y)} of {len(y)}.")
        accs = {m: np.mean(v[2]) for m, v in data.items()}
        out += [f"Accuracy range across methods' own answers: {min(accs.values()):.3f} to {max(accs.values()):.3f}.", "",
                "| method | n | errors | AUROC [95% CI] | gap to best [95% CI] | AURC | cov@95 | cov@90 | ECE | distinct | $/1k |",
                "|---|---|---|---|---|---|---|---|---|---|---|"]
        ranked = sorted(data, key=lambda m: -(res["cells"][m]["auroc"]["point"] or -1))
        for m in ranked:
            c = res["cells"][m]
            au = c["auroc"]
            gap = "best" if m == best else ("n/a (constant confidence)" if m not in res["diffs"] else
                                            (lambda g: f"{g['point']:+.3f} [{fmt(g['lo'])}, {fmt(g['hi'])}]"
                                             f"{' (tied)' if g['tied'] else ''}")(res["diffs"][m]))
            usd1k = meta[m]["usd"] / meta[m]["n"] * 1000 if meta[m]["usd"] == meta[m]["usd"] else None
            out.append(f"| {m} | {meta[m]['n']} | {c['n_errors_total']} | {fmt(au['point'])} "
                       f"[{fmt(au['lo'])}, {fmt(au['hi'])}] | {gap} | {fmt(aurc(data[m][1], data[m][2]), 4)} | "
                       f"{fmt(c['cov95']['point'])} [{fmt(c['cov95']['lo'])}, {fmt(c['cov95']['hi'])}] | "
                       f"{fmt(c['cov90']['point'])} | {fmt(c['ece']['point'])} | {meta[m]['distinct']} | "
                       f"{fmt(usd1k, 4)} |")
        undef = [m for m in ranked if m != best and m not in res["diffs"]]
        tied = [m for m in ranked if m == best or (m in res["diffs"] and res["diffs"][m]["tied"])]
        worse = [m for m in ranked if m != best and m in res["diffs"] and not res["diffs"][m]["tied"]]
        out += ["", f"**Ranking by AUROC:** {' > '.join(m for m in ranked if m not in undef)}", "",
                f"**Tied with best ({best}):** {', '.join(m for m in tied if m != best) or 'none'}", "",
                f"**Significantly worse than best:** {', '.join(worse) or 'none'}", ""]
        if undef:
            out += [f"**AUROC undefined (constant confidence):** {', '.join(undef)}", ""]
        issues = {m: {k: v for k, v in meta[m].items() if k in ("parse_fail", "missing", "invalid") and v}
                  for m in ranked}
        issues = {m: v for m, v in issues.items() if v}
        incomplete = [m for m in ranked if not meta[m]["complete"]]
        out += [f"Parse failures / missing confidences / invalid answers: {json.dumps(issues) if issues else 'none'}."]
        if incomplete:
            out.append(f"Incomplete runs: {incomplete}")
        out.append("")
        out += ["Score-tie diagnostics (max score, share of correct / wrong answers at the max score, share of "
                "correct-vs-wrong pairs with identical score):", "",
                "| method | max score | correct at max | wrong at max | tied pairs | distinct |", "|---|---|---|---|---|---|"]
        for m in ranked:
            g = tie_diag(data[m][1], data[m][2])
            out.append(f"| {m} | {g['max']:.2f} | {fmt(g['correct_at_max'])} | {fmt(g['wrong_at_max'])} | "
                       f"{fmt(g['tied_pairs'])} | {meta[m]['distinct']} |")
        if "llm_judge_x" in data:
            cx = np.array([np.nan if v is None else v for v in data["llm_judge_x"][1]])
            yx = np.asarray(data["llm_judge_x"][2], dtype=bool)
            low = cx < 0.5
            out += ["", f"llm_judge_x: {int(low.sum())} items scored below 50, of which {int((low & ~yx).sum())} are "
                        f"real errors (of {int((~yx).sum())} errors in total)."]
        out.append("")
        vn = data.get("verbalized_numeric")
        summary[task] = {"auroc": {m: res["cells"][m]["auroc"]["point"] for m in data}, "tied": tied, "worse": worse,
                         "best": best, "undef": undef, "vn_errors": (len(vn[2]) - sum(vn[2])) if vn else None}
        # label sanity
        sanity += [f"### {task}", ""]
        rid = runs[(runs.task == task) & (runs.method == "verbalized_numeric") & (runs.model == MODEL)
                   & (runs.n == 1000) & (runs.seed == 0)].run_id.iloc[-1]
        d = pred[pred.run_id == rid].drop_duplicates("item_id", keep="last")
        bad = d[(~d.correct.astype(bool)) & (d.confidence >= 0.95)].sort_values("confidence", ascending=False)
        sanity.append(f"{len(bad)} wrong answers with confidence >= 95 (showing up to 15).")
        sanity.append("")
        for r in bad.head(15).itertuples():
            txt = str(r.input).replace("\n", " ")
            txt = txt if len(txt) <= 600 else txt[:600] + " ..."
            sanity.append(f"- item {r.item_id} (conf {r.confidence * 100:.0f}) gold=**{r.gold}**, "
                          f"answer=**{r.answer}**: {txt}")
        sanity.append("")
    if summary:
        ts = list(summary)
        out += ["## Summary across tasks", "", "AUROC per method (best per task in bold).", "",
                "| method | " + " | ".join(ts) + " |", "|---|" + "---|" * len(ts)]
        for m in METHODS:
            cells = []
            for t in ts:
                v = summary[t]["auroc"].get(m)
                cells.append("n/a" if v is None else (f"**{v:.3f}**" if m == summary[t]["best"] else f"{v:.3f}"))
            out.append(f"| {m} | " + " | ".join(cells) + " |")
        out.append("| errors (verbalized_numeric answers) | " + " | ".join(str(summary[t]["vn_errors"]) for t in ts) + " |")
        out += ["", "Tied with best / significantly worse (paired bootstrap, 95%):", ""]
        for t in ts:
            s = summary[t]
            out.append(f"- {t} (best {s['best']}): tied = {', '.join(m for m in s['tied'] if m != s['best']) or 'none'}; "
                       f"worse = {', '.join(s['worse']) or 'none'}"
                       + (f"; AUROC undefined = {', '.join(s['undef'])}" if s["undef"] else ""))
        out.append("")
    out += sanity
    path = ROOT / "reports" / "binary_qwen235.md"
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
