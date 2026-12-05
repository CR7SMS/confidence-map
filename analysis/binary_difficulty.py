"""Difficulty vs task kind on the four binary tasks -> reports/binary_difficulty.md.

Three models (Qwen3-235B, Qwen3-30B-A3B, Llama-3.1-8B-Turbo) x four tasks (sst2, boolq, anli, winogrande),
n=1000, seed 0, the same 10 methods. Reuses analysis.uncertainty (paired cluster bootstrap, 2000 draws).

(a) AUROC per method for each of the 12 (model, task) cells, bootstrap CIs, ties with the best.
(b) gap = max(adversarial, llm_judge, llm_judge_x) - token_logprobs, and adversarial - token_logprobs, versus
    the cell's error rate (verbalized_numeric answers, the ones the judges score); Spearman rho with a
    permutation p-value (no scipy in the venv).
(c) item-difficulty split of the Qwen3-235B runs: easy = both weaker models' token_logprobs answers correct.
Run: python -m analysis.binary_difficulty
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from analysis.binary_qwen235 import aurc_itemorder, aurc_step
from analysis.uncertainty import B_DEFAULT, SEED, bootstrap_row, ci, cluster_draws, point_metrics, unit_weights, weighted_metrics

ROOT = Path(__file__).resolve().parent.parent
MODELS = {
    "Qwen235": "deepinfra/Qwen/Qwen3-235B-A22B-Instruct-2507",
    "Qwen30": "deepinfra/Qwen/Qwen3-30B-A3B",
    "Llama8": "deepinfra/meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
}
TASKS = ["sst2", "boolq", "anli", "winogrande"]
METHODS = ["token_logprobs", "single_call", "verbalized_numeric", "verbalized_categorical", "p_true_bc",
           "verbalized_bc", "llm_judge", "llm_judge_x", "self_consistency", "adversarial"]
SHORT = {"token_logprobs": "TL", "single_call": "S1", "verbalized_numeric": "VN", "verbalized_categorical": "VC",
         "p_true_bc": "PT-BC", "verbalized_bc": "VBC", "llm_judge": "SJ", "llm_judge_x": "XJ",
         "self_consistency": "SC", "adversarial": "ADV"}
STRATUM_METHODS = ["token_logprobs", "single_call", "verbalized_numeric", "p_true_bc", "adversarial", "llm_judge",
                   "llm_judge_x"]
JUDGES = ["adversarial", "llm_judge", "llm_judge_x"]
MIN_ERRORS = 15


def fmt(x, nd=3):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def load(pred, runs, model, task, methods=METHODS):
    """method -> (item_ids, conf, correct, parse_ok) for the n=1000 seed-0 run; plus meta."""
    data, meta = {}, {}
    for m in methods:
        r = runs[(runs.task == task) & (runs.method == m) & (runs.model == model) & (runs.n == 1000)
                 & (runs.seed == 0)]
        if r.empty:
            continue
        row = r.iloc[-1]
        d = pred[pred.run_id == row.run_id].drop_duplicates("item_id", keep="last").sort_values("item_id")
        if d.empty:
            continue
        conf = [None if pd.isna(v) else float(v) for v in d.confidence]
        data[m] = (d.item_id.tolist(), conf, [bool(v) for v in d.correct], [bool(v) for v in d.parse_ok])
        meta[m] = {"usd": float(row.usd), "parse_fail": int((~d.parse_ok.astype(bool)).sum()),
                   "missing": sum(c is None for c in conf), "invalid": int(row.n_invalid_answer)
                   if not pd.isna(row.n_invalid_answer) else 0, "complete": bool(row.complete), "n": len(d)}
    return data, meta


def triple(v):
    return v[0], v[1], v[2]


def paired_diff(data, a, b, b_draws=B_DEFAULT, seed=SEED):
    """AUROC(a) - AUROC(b), paired bootstrap over the items both methods have."""
    common = sorted(set(data[a][0]) & set(data[b][0]))
    counts = cluster_draws(len(common), b_draws, seed)
    out = []
    for m in (a, b):
        idx = {i: k for k, i in enumerate(data[m][0])}
        sel = [idx[i] for i in common]
        conf = [data[m][1][k] for k in sel]
        y = [data[m][2][k] for k in sel]
        out.append((weighted_metrics(conf, y, counts)["auroc"], weighted_metrics(conf, y, np.ones((1, len(y))))["auroc"][0]))
    d = out[0][0] - out[1][0]
    lo, hi, _ = ci(d)
    pt = out[0][1] - out[1][1]
    return {"point": None if np.isnan(pt) else float(pt), "lo": lo, "hi": hi,
            "sig": lo is not None and (lo > 0 or hi < 0)}


def spearman(x, y, n_perm=20000, seed=0):
    x, y = np.asarray(x, float), np.asarray(y, float)
    rho = pd.Series(x).rank().corr(pd.Series(y).rank())
    rng = np.random.default_rng(seed)
    rx = pd.Series(x).rank().to_numpy()
    ry = pd.Series(y).rank().to_numpy()
    perm = [np.corrcoef(rx, rng.permutation(ry))[0, 1] for _ in range(n_perm)]
    p = float((np.abs(perm) >= abs(rho) - 1e-12).mean())
    return float(rho), p


def best_marks(res):
    best = res["best"]
    tied = {m for m, d in res["diffs"].items() if d["tied"]}
    return best, tied


def main():
    pred = pd.read_parquet(ROOT / "results" / "predictions.parquet")
    runs = pd.read_csv(ROOT / "results" / "runs.csv")
    out = ["# Binary tasks: difficulty or task kind? (3 models x 4 tasks)", "",
           "Models: Qwen3-235B-A22B-Instruct-2507, Qwen3-30B-A3B, Meta-Llama-3.1-8B-Instruct-Turbo (all DeepInfra, "
           "temperature 0). Tasks: sst2, boolq, anli, winogrande, n=1000 each, seed 0 (same items for every model). "
           "Same 10 methods as `reports/binary_qwen235.md`; judge-style methods (SJ = llm_judge with the run's own "
           "model as judge, XJ = llm_judge_x with DeepSeek-V3.2, ADV = adversarial, PT-BC, VBC) score that model's "
           "verbalized_numeric answers. Bootstrap = paired, 2000 draws, 95% percentile CIs "
           "(`analysis/uncertainty.py`). Items with no confidence are excluded from AUROC. "
           "Abbreviations: TL token_logprobs, S1 single_call, VN verbalized_numeric, VC verbalized_categorical, "
           "SC self_consistency.", ""]
    cells = {}   # (model, task) -> dict
    for mk, model in MODELS.items():
        for task in TASKS:
            data, meta = load(pred, runs, model, task)
            if len(data) < len(METHODS):
                print(f"skip {mk}/{task}: {len(data)}/{len(METHODS)} methods")
                continue
            res = bootstrap_row({m: triple(v) for m, v in data.items()})
            vn = data["verbalized_numeric"][2]
            cells[(mk, task)] = {"data": data, "meta": meta, "res": res, "vn_err": len(vn) - sum(vn),
                                 "vn_acc": float(np.mean(vn))}
    keys = list(cells)
    # ---------------------------------------------------------------- (a)
    out += ["## (a) AUROC per method, 12 cells", "",
            "Bold = best method in the cell; `*` = tied with the best (paired-bootstrap CI of best minus method "
            "contains 0). n/a = AUROC undefined (constant confidence or no errors). Last rows: accuracy and error "
            "count of the verbalized_numeric answers (what the judges score), and the token_logprobs answers.", ""]
    hdr = [f"{mk}/{t}" for mk, t in keys]
    out += ["| method | " + " | ".join(hdr) + " |", "|---|" + "---|" * len(keys)]
    for m in METHODS:
        row = []
        for k in keys:
            c = cells[k]["res"]["cells"][m]["auroc"]
            best, tied = best_marks(cells[k]["res"])
            s = fmt(c["point"])
            s = f"**{s}**" if m == best else (s + "*" if m in tied else s)
            row.append(s)
        out.append(f"| {SHORT[m]} | " + " | ".join(row) + " |")
    out.append("| accuracy (VN) | " + " | ".join(fmt(cells[k]["vn_acc"]) for k in keys) + " |")
    out.append("| errors (VN) | " + " | ".join(str(cells[k]["vn_err"]) for k in keys) + " |")
    out.append("| accuracy (TL) | " + " | ".join(fmt(cells[k]["res"]["cells"]["token_logprobs"]["accuracy"]) for k in keys) + " |")
    out.append("| errors (TL) | " + " | ".join(str(cells[k]["res"]["cells"]["token_logprobs"]["n_errors_total"]) for k in keys) + " |")
    out += ["", "### Per-cell detail (AUROC [95% CI], gap to best, errors per method's own answers)", ""]
    for k in keys:
        res = cells[k]["res"]
        best, tied = best_marks(res)
        ranked = sorted(METHODS, key=lambda m: -(res["cells"][m]["auroc"]["point"] or -1))
        out += [f"**{k[0]} / {k[1]}** (best {SHORT[best]}; tied with best: "
                f"{', '.join(SHORT[m] for m in ranked if m in tied) or 'none'})", "",
                "| method | errors | AUROC [95% CI] | gap to best [CI] | AURC_step |", "|---|---|---|---|---|"]
        for m in ranked:
            c = res["cells"][m]
            au = c["auroc"]
            g = res["diffs"].get(m)
            gs = "best" if m == best else ("n/a" if g is None else
                                           f"{g['point']:+.3f} [{fmt(g['lo'])}, {fmt(g['hi'])}]{' (tied)' if g['tied'] else ''}")
            out.append(f"| {SHORT[m]} | {c['n_errors_total']} | {fmt(au['point'])} [{fmt(au['lo'])}, {fmt(au['hi'])}] | {gs} | {fmt(aurc_step(cells[k]['data'][m][1], cells[k]['data'][m][2]), 4)} |")
        out.append("")
    # parse failures
    out += ["### Parse failures / missing confidences / invalid answers (count per method; only nonzero shown)", ""]
    for k in keys:
        iss = {SHORT[m]: {a: b for a, b in v.items() if a in ("parse_fail", "missing", "invalid") and b}
               for m, v in cells[k]["meta"].items()}
        iss = {m: v for m, v in iss.items() if v}
        out.append(f"- {k[0]}/{k[1]}: " + (str(iss) if iss else "none"))
    inc = [(k, m) for k in keys for m, v in cells[k]["meta"].items() if not v["complete"]]
    out += ["", f"Incomplete runs: {inc or 'none'}", ""]
    # ---------------------------------------------------------------- AURC old vs stepwise
    out += ["### AURC: item-order ties (old) vs stepwise ties (`aurc_step`), Qwen3-235B", "",
            "AURC_step gives every item in a tie group the risk measured after the whole group is accepted; the old "
            "version breaks ties by item order (an interpolation that flatters coarse scores). Lower is better. "
            "All AURC columns elsewhere in this report are AURC_step.", ""]
    for task in TASKS:
        k = ("Qwen235", task)
        if k not in cells:
            continue
        d = cells[k]["data"]
        old = {m: aurc_itemorder(d[m][1], d[m][2]) for m in METHODS}
        new = {m: aurc_step(d[m][1], d[m][2]) for m in METHODS}
        ro = sorted(METHODS, key=lambda m: old[m])
        rn = sorted(METHODS, key=lambda m: new[m])
        out += [f"**{task}**", "", "| method | AURC old | rank | AURC step | rank |", "|---|---|---|---|---|"]
        for m in rn:
            out.append(f"| {SHORT[m]} | {old[m]:.4f} | {ro.index(m) + 1} | {new[m]:.4f} | {rn.index(m) + 1} |")
        ch = [f"{SHORT[m]} {ro.index(m) + 1}->{rn.index(m) + 1}" for m in METHODS if ro.index(m) != rn.index(m)]
        out += ["", "Rank changes: " + (", ".join(ch) if ch else "none"), ""]
    # ---------------------------------------------------------------- (b)
    out += ["## (b) Gap vs error rate", "",
            "Error rate = 1 - accuracy of the verbalized_numeric answers. Gap = AUROC(method) - AUROC(token_logprobs), "
            "positive = adversarial/judge side ahead. 'Best judge' = highest point-estimate AUROC among ADV, SJ, XJ "
            "(selected on the same data, so its CI is optimistic). CIs are paired bootstrap over items.", "",
            "| cell | error rate | TL AUROC | best judge (name) | best-judge minus TL [CI] | ADV minus TL [CI] |",
            "|---|---|---|---|---|---|"]
    rows = []
    for k in keys:
        d = cells[k]["data"]
        au = {m: cells[k]["res"]["cells"][m]["auroc"]["point"] for m in METHODS}
        err = 1 - cells[k]["vn_acc"]
        if au["token_logprobs"] is None or any(au[m] is None for m in JUDGES):
            out.append(f"| {k[0]}/{k[1]} | {err:.3f} | n/a | | | |")
            continue
        bj = max(JUDGES, key=lambda m: au[m])
        g1 = paired_diff(d, bj, "token_logprobs")
        g2 = paired_diff(d, "adversarial", "token_logprobs")
        rows.append((k, err, g1["point"], g2["point"]))
        cells[k]["gap"] = (g1, g2, bj)
        f = lambda g: f"{g['point']:+.3f} [{g['lo']:+.3f}, {g['hi']:+.3f}]{' *' if g['sig'] else ''}"  # noqa: E731
        out.append(f"| {k[0]}/{k[1]} | {err:.3f} | {au['token_logprobs']:.3f} | {SHORT[bj]} ({au[bj]:.3f}) | "
                   f"{f(g1)} | {f(g2)} |")
    out += ["", "`*` = the CI excludes 0.", ""]
    if len(rows) >= 4:
        e = [r[1] for r in rows]
        r1, p1 = spearman(e, [r[2] for r in rows])
        r2, p2 = spearman(e, [r[3] for r in rows])
        out += [f"Spearman rho (error rate vs best-judge minus TL), {len(rows)} cells: {r1:+.2f} (permutation p = {p1:.3f}).",
                f"Spearman rho (error rate vs ADV minus TL), {len(rows)} cells: {r2:+.2f} (permutation p = {p2:.3f}).", "",
                "Caveat: the 12 cells are not independent (3 models share each task, and the Qwen models share a "
                "family), so the p-values are optimistic.", ""]
        # within-task: does gap increase with error rate across models?
        out += ["Within each task (3 models, ordered by error rate): best-judge minus TL / ADV minus TL.", ""]
        for t in TASKS:
            rr = sorted([r for r in rows if r[0][1] == t], key=lambda r: r[1])
            out.append(f"- {t}: " + "; ".join(f"{r[0][0]} (err {r[1]:.3f}) {r[2]:+.3f} / {r[3]:+.3f}" for r in rr))
        out += ["", "Within each model (4 tasks, ordered by error rate):", ""]
        for mk in MODELS:
            rr = sorted([r for r in rows if r[0][0] == mk], key=lambda r: r[1])
            out.append(f"- {mk}: " + "; ".join(f"{r[0][1]} (err {r[1]:.3f}) {r[2]:+.3f} / {r[3]:+.3f}" for r in rr))
        out.append("")
    # ---------------------------------------------------------------- matched error rate
    out += ["### (b2) Error-rate-matched control (20% errors)", "",
            "For each cell and each method (own answers), keep all errors and randomly drop correct items until the "
            "error rate is 20% (cells above 20% errors: keep all correct items and drop errors). 200 repeats; each "
            "repeat uses one random priority per item shared by all methods, so methods drop the same items where "
            "their correctness agrees. Median over repeats. AUROC is base-rate invariant in expectation, so the AUROC "
            "columns are only a sanity check; AURC_step depends on the base rate, so the matched AURC_step is the "
            "real control. dAURC = ADV - TL (negative = ADV better).", "",
            "| cell | TL AUROC | ADV AUROC | ADV-TL AUROC | TL AURC | ADV AURC | ADV-TL AURC (matched) | ADV-TL AURC (unmatched) |",
            "|---|---|---|---|---|---|---|---|"]
    mm_rows = []
    for k in keys:
        d = cells[k]["data"]
        ids = sorted(set(d["token_logprobs"][0]) | set(d["adversarial"][0]))
        rng = np.random.default_rng(0)
        res_ = {m: {"au": [], "ar": []} for m in ("token_logprobs", "adversarial", "llm_judge", "llm_judge_x")}
        for _ in range(200):
            pri = dict(zip(ids, rng.random(len(ids))))
            for m in res_:
                it, cf, yy = d[m][0], d[m][1], np.asarray(d[m][2], bool)
                pr = np.array([pri[i] for i in it])
                wi, ci_ = np.flatnonzero(~yy), np.flatnonzero(yy)
                if len(wi) / len(yy) <= 0.2:
                    keep_c = int(round(len(wi) * 4))
                    keep = np.r_[wi, ci_[np.argsort(pr[ci_])[:keep_c]]]
                else:
                    keep_w = int(round(len(ci_) / 4))
                    keep = np.r_[ci_, wi[np.argsort(pr[wi])[:keep_w]]]
                cf2 = [cf[j] for j in keep]
                y2 = [bool(yy[j]) for j in keep]
                au = point_metrics(cf2, y2)["auroc"]
                res_[m]["au"].append(np.nan if au is None else au)
                res_[m]["ar"].append(aurc_step(cf2, y2))
        med = lambda a: float(np.nanmedian(a))  # noqa: E731
        dau = med(np.array(res_["adversarial"]["au"]) - np.array(res_["token_logprobs"]["au"]))
        dar = med(np.array(res_["adversarial"]["ar"]) - np.array(res_["token_logprobs"]["ar"]))
        un = aurc_step(d["adversarial"][1], d["adversarial"][2]) - aurc_step(d["token_logprobs"][1], d["token_logprobs"][2])
        cells[k]["matched"] = {m: (med(v["au"]), med(v["ar"])) for m, v in res_.items()}
        cells[k]["matched_d"] = (dau, dar, un)
        mt = cells[k]["matched"]
        out.append(f"| {k[0]}/{k[1]} | {mt['token_logprobs'][0]:.3f} | {mt['adversarial'][0]:.3f} | {dau:+.3f} | "
                   f"{mt['token_logprobs'][1]:.4f} | {mt['adversarial'][1]:.4f} | {dar:+.4f} | {un:+.4f} |")
    out += ["", "Matched AURC_step for the judges (median): " + "; ".join(
        f"{k[0]}/{k[1]} SJ {cells[k]['matched']['llm_judge'][1]:.4f}, XJ {cells[k]['matched']['llm_judge_x'][1]:.4f}"
        for k in keys), ""]
    # ---------------------------------------------------------------- (c)
    out += ["## (c) Within-task item-difficulty split (Qwen3-235B runs)", ""]
    easy_def = ("Easy = the item's token_logprobs answer is correct for BOTH weaker models (Qwen3-30B and Llama-3.1-8B); "
                "hard = at least one of them is wrong. Token_logprobs answers are used because they are the "
                "cleanest (a single forced-format call, fewest parse failures). Items where either weaker model's "
                "token_logprobs run has a parse failure are excluded from the split (counts below). Qwen3-235B's "
                "own methods are evaluated on each stratum with each method's own answers.")
    out += [easy_def, "", "A stratum with fewer than %d errors (for the method's own answers) is flagged UNRELIABLE." % MIN_ERRORS, ""]
    strat_rows = []
    for task in TASKS:
        if ("Qwen235", task) not in cells:
            continue
        d235 = cells[("Qwen235", task)]["data"]
        w = {}
        for mk in ("Qwen30", "Llama8"):
            dw, _ = load(pred, runs, MODELS[mk], task, ["token_logprobs"])
            if "token_logprobs" not in dw:
                w = None
                break
            ids, _, corr, ok = dw["token_logprobs"]
            w[mk] = {i: (c, o) for i, c, o in zip(ids, corr, ok)}
        if w is None:
            out += [f"### {task}: weaker-model token_logprobs runs missing", ""]
            continue
        ids = d235["token_logprobs"][0]
        easy, hard, excl = set(), set(), 0
        for i in ids:
            a, b = w["Qwen30"].get(i), w["Llama8"].get(i)
            if a is None or b is None or not a[1] or not b[1]:
                excl += 1
                continue
            (easy if a[0] and b[0] else hard).add(i)
        out += [f"### {task}", "", f"Items: {len(easy)} easy, {len(hard)} hard, {excl} excluded (parse failure/missing in a weaker run).", ""]
        for name, S in (("easy", easy), ("hard", hard)):
            sub = {}
            for m in STRATUM_METHODS:
                idx = [k for k, i in enumerate(d235[m][0]) if i in S]
                sub[m] = ([d235[m][0][k] for k in idx], [d235[m][1][k] for k in idx], [d235[m][2][k] for k in idx])
            res = bootstrap_row(sub)
            best, tied = best_marks(res)
            vn_err = sum(1 for v in sub["verbalized_numeric"][2] if not v)
            out += [f"**{name}** (n={len(S)}, VN errors {vn_err}"
                    f"{' - UNRELIABLE, <%d errors' % MIN_ERRORS if vn_err < MIN_ERRORS else ''}), best {SHORT[best]}", "",
                    "| method | errors | AUROC [95% CI] | minus TL [CI] | AURC_step |", "|---|---|---|---|---|"]
            gaps = {}
            for m in STRATUM_METHODS:
                c = res["cells"][m]
                au = c["auroc"]
                if m != "token_logprobs" and m in ("adversarial", "llm_judge", "llm_judge_x", "single_call",
                                                   "verbalized_numeric", "p_true_bc"):
                    g = paired_diff(sub, m, "token_logprobs")
                    gaps[m] = g
                    gs = f"{g['point']:+.3f} [{fmt(g['lo'])}, {fmt(g['hi'])}]{' *' if g['sig'] else ''}" if g["point"] is not None else "n/a"
                else:
                    gs = ""
                mark = "**" if m == best else ""
                warn = " (UNRELIABLE)" if c["n_errors_total"] < MIN_ERRORS else ""
                out.append(f"| {SHORT[m]} | {c['n_errors_total']}{warn} | {mark}{fmt(au['point'])}{mark}{'*' if m in tied else ''} "
                           f"[{fmt(au['lo'])}, {fmt(au['hi'])}] | {gs} | {fmt(aurc_step(sub[m][1], sub[m][2]), 4)} |")
                strat_rows.append((task, name, m, au["point"], c["n_errors_total"], gaps.get(m)))
            out.append("")
        out.append("")
    out += ["`*` after an AUROC = tied with the best method in that stratum; `*` after a gap = CI excludes 0.", ""]
    out += ["## Reading (written after the run; numbers refer to the tables above)", "",
            "- Weaker models do NOT move the adversarial method toward winning. ADV minus TL is uncorrelated with error rate "
            "(rho -0.09) and gets worse on the weak models (Llama-8B: -0.04 to -0.25). What grows with error rate is the "
            "external judge: XJ (DeepSeek-V3.2 scoring the weak model's answer) is best or tied-best in all 8 weak-model "
            "cells and beats TL by +0.07 to +0.29 in 7 of them (Qwen30/sst2: tie), so the best-judge gap has rho +0.90. XJ is a stronger independent "
            "model, while ADV and SJ are self-judged by the weak model; the weak-model result is therefore a "
            "judge-strength effect, not evidence that difficulty helps adversarial.",
            "- Same task, weaker model: BoolQ on Llama-8B (18% errors) looks like ANLI on Qwen-235B only in the XJ-over-TL "
            "direction (+0.10); ADV is -0.20 there and self-judged SJ is 0.60, so it is not the same pattern.",
            "- Within Qwen-235B, only ANLI shows the 'judges win on hard items, not on easy items' pattern (hard: ADV +0.09 and "
            "XJ +0.10 over TL, CIs exclude 0; easy: ADV -0.11, CI includes 0). Winogrande is in the same direction but "
            "inside the noise (hard ADV +0.04, easy +0.01). SST-2 and BoolQ hard items do not favour ADV/judges "
            "(SST-2 hard: ADV -0.19; BoolQ hard: every method ~0.5-0.56, nothing works). SST-2 and BoolQ easy strata have "
            "fewer than 15 errors for most methods and are unreliable.",
            "- Base rate does not explain AUROC: AUROC is base-rate invariant in expectation, and the matched-20%-error "
            "AUROCs equal the unmatched ones within about 0.01. AURC_step does depend on base rate; matched ADV-TL "
            "AURC keeps the AUROC story only on Qwen235/anli, Qwen30/boolq and Qwen30/anli (ADV better).",
            "- Caveats: 12 non-independent cells; the easy/hard split uses other models' errors (a proxy for item "
            "difficulty, and it conditions on the strongest model's failure modes being correlated with theirs); "
            "TL accuracy differs from VN accuracy for Llama-8B (sst2 0.867 vs 0.940), so TL is scored on its own answers.", ""]
    path = ROOT / "reports" / "binary_difficulty.md"
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()


