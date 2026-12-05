"""DeepSeek-V3.2 checks -> reports/deepseek_checks.md.

(a) DeepSeek as the ANSWERER on SST-2 / DynaSent R2 / MNLI / ANLI: accuracy, per-method AUROC with bootstrap CIs, and a
    system-level comparison (stepwise AURC, coverage at 90% / 95% precision, $ per 1k items) of
      (i)   a weak answerer + the DeepSeek cross-judge (XJ),
      (ii)  DeepSeek answering with its own confidence,
      (iii) the weak answerer with its own token logprobs (TL).
(b) "Is XJ just DeepSeek re-answering?": agree = (DeepSeek's VN answer == the weak answerer's VN answer).
(c) Cross-adversarial (adversarial_x / adversarial_xc) vs adversarial (self) vs XJ, with paired bootstrap differences.

Bootstrap: 2000 item draws per dataset, shared by every method / model in that dataset (items are the same across models).
Run: python -m analysis.deepseek_checks
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from analysis.binary_qwen235 import aurc_step
from analysis.uncertainty import B_DEFAULT, SEED, ci, cluster_draws, point_metrics, unit_weights, weighted_metrics

ROOT = Path(__file__).resolve().parent.parent
DS_MODEL = "deepinfra/deepseek-ai/DeepSeek-V3.2"
WEAK = {
    "Qwen235": "deepinfra/Qwen/Qwen3-235B-A22B-Instruct-2507",
    "Qwen30": "deepinfra/Qwen/Qwen3-30B-A3B",
    "Llama8": "deepinfra/meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
}
DATASETS = {"sst2": 1000, "dynasent_r2": 480, "mnli": 1000, "anli": 1000}
SHORT = {"token_logprobs": "TL", "single_call": "S1", "p_true_bc": "PT-BC", "verbalized_numeric": "VN",
         "llm_judge": "SJ", "adversarial": "ADV", "llm_judge_x": "XJ", "adversarial_x": "ADV-x",
         "adversarial_xc": "ADV-xc"}
DS_METHODS = ["token_logprobs", "single_call", "p_true_bc", "verbalized_numeric", "llm_judge", "adversarial"]
B_AURC = 1000
READING: list[str] = [   # written after the run; numbers refer to the tables above
    "## Reading", "",
    "- (a) DeepSeek-V3.2 answers at 0.963 / 0.938 / 0.905 / 0.809 (SST-2 / DynaSent R2 / MNLI / ANLI), i.e. on par with Qwen3-235B "
    "and above Qwen3-30B and Llama-8B. Its own confidences are weak where self-evaluation has to find real errors: VN AUROC "
    "0.84 / 0.73 / 0.59 / 0.56, SJ 0.86 / 0.80 / 0.73 / 0.74, ADV 0.88 / 0.81 / 0.81 / 0.76 (ADV is best or tied on every "
    "dataset, as for the Qwens). So self-evaluation does NOT collapse for a strong answerer, it just starts low for VN. "
    "No logprobs from DeepInfra, so no TL / S1 / PT-BC for DeepSeek.",
    "- (a) system level. A strong answerer with a good confidence beats a weak answerer with XJ because accuracy differs: on "
    "ANLI DeepSeek+ADV (AURC 0.094, cov@90 0.62) beats Qwen235+XJ (0.118, 0.00), Qwen30+XJ (0.129) and Llama8+XJ (0.193, 0.00); "
    "on MNLI it beats Qwen235+XJ (0.031 vs 0.068) but not the cheap Qwen30/235+TL (0.0245 / 0.0226). On SST-2 and DynaSent R2 "
    "Qwen235+TL is as good or better (0.0034 / 0.0204 vs 0.0081 / 0.0233). Llama8+XJ has a high AUROC (0.85-0.90) but a "
    "poor AURC / coverage because its accuracy is 0.64-0.94. DeepSeek pipelines cost $0.21-0.33 per 1k items (ADV) vs $0.07-0.15 "
    "for weak+XJ and $0.002-0.03 for weak+TL.",
    "- (b) Re-answering. Whether DeepSeek's own answer agrees with the answerer's is a strong signal: for Llama8 the binary "
    "agree signal reaches AUROC 0.79 / 0.84 / 0.86 / 0.78 against XJ 0.90 / 0.89 / 0.90 / 0.85, i.e. 80-90% of XJ's above-chance "
    "AUROC (MNLI 0.856 vs 0.896; XJ - agree is +0.04 to +0.10 and the CI excludes 0 in all 4 cells, DynaSent only just). For the Qwens the gap is "
    "larger on SST-2/DynaSent/ANLI (e.g. Qwen235 sst2 0.70 vs 0.85, Qwen30 anli 0.71 vs 0.83) and agree beats XJ on Qwen235 "
    "MNLI (0.75 vs 0.64). XJ is therefore mostly a re-answering signal for the weak answerer, but it is not only that: "
    "inside the agree and the disagree subsets XJ still ranks (agree 0.74-0.84, disagree 0.59-0.68 for Llama8), so it "
    "carries graded information beyond the binary match. XJ < 50 coincides with disagreement only partly (P(disagree | XJ<50) "
    "0.74-0.79 on Llama8, 0.36-0.79 on the others), while 0.69-0.95 of Llama8's disagreements get XJ < 50. Caveat: "
    "DeepSeek is itself imperfect (0.81 on ANLI), so disagreement is not identical to answerer error, and agree=True "
    "subsets contain correlated errors.",
    "- (c) Cross-adversarial. Against self-adversarial the gain is large only where the answerer is weak (Llama8: ADV "
    "0.63 / 0.63 / 0.51 / 0.40 -> ADV-x 0.91 / 0.90 / 0.82 / 0.83, all CIs exclude 0), and also Qwen30 on DynaSent R2 (+0.07) and "
    "ANLI (+0.12). Against the plain strong judge (ADV-x - XJ) there is no consistent gain: of 12 cells 3 are significantly "
    "positive (Qwen30 sst2 +0.04, Qwen30 dynasent +0.05, Qwen235 mnli +0.08), 2 significantly negative (Llama8 mnli -0.08, "
    "Qwen30 anli -0.06), 7 not distinguishable from 0, at roughly 2.5x XJ's cost ($0.20-0.26 vs $0.07-0.15 per 1k, "
    "excluding the answer call). ADV-xc (DeepSeek critic, Llama re-rates) is 0.58 / 0.64 / 0.53 / 0.52, equal to or "
    "barely above self-ADV (only ANLI +0.12) and 0.25-0.33 below ADV-x: the strong EVALUATOR, not the strong critic, "
    "carries the result.",
    "- Verdict. XJ mostly measures 'does a strong model reach the same answer' plus a smaller graded plausibility "
    "signal, which is why it is excellent on weak answerers (whose errors a strong model can often see) and loses "
    "its edge on strong answerers (Qwen235: XJ <= TL and often <= binary agreement). The adversarial attack-then-rerate structure "
    "adds nothing reliable over a plain strong judge; ADV's advantage over SJ/VN on weak answerers is mostly the "
    "evaluator's strength. Caveats: one strong model (DeepSeek-V3.2), temperature 0, one seed and 480-1000 items per "
    "cell, 12 unadjusted comparisons, system-level numbers pick DeepSeek's best method on the same items.",
]


def fmt(x, nd=3):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def fmt_ci(point, draws, nd=3, signed=False):
    lo, hi, _ = ci(draws)
    if point is None or lo is None:
        return "n/a"
    s = "+" if signed else ""
    star = " *" if signed and (lo > 0 or hi < 0) else ""
    return f"{point:{s}.{nd}f} [{lo:{s}.{nd}f}, {hi:{s}.{nd}f}]{star}"


def load(pred, runs, model, task, n, method):
    r = runs[(runs.task == task) & (runs.method == method) & (runs.model == model) & (runs.n == n) & (runs.seed == 0)]
    if method == "llm_judge":
        r = r[~r.run_id.str.contains("_judge-")]
    if r.empty:
        return None
    row = r.iloc[-1]
    d = pred[pred.run_id == row.run_id].drop_duplicates("item_id", keep="last").sort_values("item_id")
    return {"ids": d.item_id.astype(str).tolist(),
            "conf": [None if pd.isna(v) else float(v) for v in d.confidence],
            "y": [bool(v) for v in d.correct], "ok": [bool(v) for v in d.parse_ok],
            "ans": dict(zip(d.item_id.astype(str), d.answer)),
            "complete": bool(row.complete), "usd": float(row.usd), "n_run": int(row.n)}


class Cell:
    """All runs of one dataset with shared bootstrap draws."""

    def __init__(self, ds, di):
        self.ds, self.n = ds, DATASETS[ds]
        self.universe = None
        self.counts = None
        self.di = di

    def set_universe(self, ids_lists):
        self.universe = sorted(set().union(*[set(i) for i in ids_lists]), key=str)
        self.counts = cluster_draws(len(self.universe), B_DEFAULT, SEED + 101 * (self.di + 1))

    def stats(self, v):
        w = unit_weights(v["ids"], self.universe, self.counts)
        m = weighted_metrics(v["conf"], v["y"], w)
        p = point_metrics(v["conf"], v["y"])
        return {"auroc": p["auroc"], "auroc_d": m["auroc"], "cov90": p["cov90"], "cov90_d": m["cov90"],
                "cov95": p["cov95"], "cov95_d": m["cov95"], "acc": float(np.mean(v["y"])),
                "aurc": aurc_step(v["conf"], v["y"])}

    def aurc_ci(self, v):
        pos = {c: i for i, c in enumerate(self.universe)}
        col = np.array([pos[c] for c in v["ids"]])
        conf = np.array([np.nan if c is None else c for c in v["conf"]], dtype=float)
        y = np.array(v["y"], dtype=float)
        out = []
        for b in range(min(B_AURC, self.counts.shape[0])):
            idx = np.repeat(np.arange(len(col)), self.counts[b, col].astype(int))
            out.append(aurc_step(conf[idx], y[idx]))
        return np.array(out)


def auroc_binary(score, y):
    m = point_metrics([float(s) for s in score], list(y))
    return m["auroc"]


def main():
    pred = pd.read_parquet(ROOT / "results" / "predictions.parquet")
    runs = pd.read_csv(ROOT / "results" / "runs.csv")
    out = ["# DeepSeek-V3.2 checks: DeepSeek as answerer, XJ vs re-answering, cross-adversarial", "",
           "Seed 0, same item pools as `reports/matched_pairs.md`: SST-2 1000, DynaSent R2 480, MNLI 1000, ANLI 1000. "
           "Bootstrap = 2000 item draws, 95% percentile CIs, shared across methods and models within a dataset (paired); "
           "`*` = CI of a difference excludes 0. SJ = self-judge (llm_judge with the run's own model), XJ = DeepSeek-V3.2 "
           "judge (llm_judge_x), ADV = adversarial (self), ADV-x = adversarial with DeepSeek as critic AND re-rater, "
           "ADV-xc = DeepSeek critic, answerer re-rates. Judges / ADV variants / PT-BC score the answerer's "
           "verbalized_numeric (VN) answers. DeepInfra returns NO logprobs for DeepSeek-V3.2 (`logprobs=True` returns "
           "none), so DeepSeek has no TL and no S1.", ""]
    cells, data = {}, {}
    for di, ds in enumerate(DATASETS):
        c = Cell(ds, di)
        d = {}
        for mk, model in {**{"DS": DS_MODEL}, **WEAK}.items():
            meths = DS_METHODS if mk == "DS" else ["token_logprobs", "verbalized_numeric", "llm_judge", "llm_judge_x",
                                                   "adversarial", "adversarial_x", "adversarial_xc"]
            for m in meths:
                v = load(pred, runs, model, ds, DATASETS[ds], m)
                if v is not None:
                    d[(mk, m)] = v
        c.set_universe([v["ids"] for v in d.values()])
        cells[ds], data[ds] = c, d
    st = {ds: {k: cells[ds].stats(v) for k, v in data[ds].items()} for ds in DATASETS}

    # ------------------------------------------------------------ (a) DeepSeek as answerer
    out += ["## (a) DeepSeek-V3.2 as the answerer", "", "### Accuracy and AUROC [95% CI] per method", "",
            "| dataset | method | n | acc | errors | AUROC [CI] | parse fail / missing conf | complete |",
            "|---|---|---|---|---|---|---|---|"]
    for ds in DATASETS:
        for m in DS_METHODS:
            v = data[ds].get(("DS", m))
            if v is None:
                out.append(f"| {ds} | {SHORT[m]} | n/a (needs logprobs; DeepInfra returns none) | | | | | |" if m in ("token_logprobs", "single_call", "p_true_bc")
                           else f"| {ds} | {SHORT[m]} | MISSING | | | | | |")
                continue
            s = st[ds][("DS", m)]
            out.append(f"| {ds} | {SHORT[m]} | {len(v['y'])} | {fmt(s['acc'])} | {sum(1 for y in v['y'] if not y)} | "
                       f"{fmt_ci(s['auroc'], s['auroc_d'])} | {sum(1 for o in v['ok'] if not o)} / "
                       f"{sum(1 for c in v['conf'] if c is None)} | {v['complete']} |")
    out.append("")

    out += ["### System-level comparison (pipelines with different accuracy)", "",
            "AURC_step = stepwise area under the risk-coverage curve (lower is better; bootstrap CI over 1000 draws). cov@90 / "
            "cov@95 = largest share of ALL items auto-accepted at >= 90% / 95% precision (higher is better). DeepSeek has no TL, S1 or PT-BC (all need logprobs), so (ii) uses its best remaining method. Since accuracy "
            "differs between systems, AUROC alone is not comparable. $ per 1k items = all API spend of the pipeline "
            "(answer call + confidence calls, each at its own model's price, from runs.csv). 'DS best' = the DeepSeek method "
            "with the lowest AURC among its methods (chosen on the same items, so slightly optimistic).", ""]
    sys_rows = {}
    for ds in DATASETS:
        out += [f"**{ds}**", "", "| system | acc | AURC [CI] | cov@90 [CI] | cov@95 [CI] | $/1k items |", "|---|---|---|---|---|---|"]
        c = cells[ds]
        systems = []
        for mk in WEAK:
            systems.append((f"(i) {mk} + XJ", data[ds].get((mk, "llm_judge_x")), (mk, "llm_judge_x"), [(mk, "verbalized_numeric")]))
        ds_avail = [(m, st[ds][("DS", m)]["aurc"]) for m in DS_METHODS if ("DS", m) in st[ds] and m not in ("p_true_bc",)]
        best = min(ds_avail, key=lambda t: t[1])[0] if ds_avail else None
        for lab, m in ((f"own best = {SHORT.get(best, '?')}", best),):
            if m and ("DS", m) in data[ds]:
                extra = [("DS", "verbalized_numeric")] if m in ("p_true_bc", "llm_judge", "adversarial") else []
                systems.append((f"(ii) DeepSeek + {lab}", data[ds][("DS", m)], ("DS", m), extra))
        for mk in WEAK:
            systems.append((f"(iii) {mk} + TL", data[ds].get((mk, "token_logprobs")), (mk, "token_logprobs"), []))
        seen_ds = set()
        for lab, v, key, extra in systems:
            if v is None:
                out.append(f"| {lab} | MISSING | | | | |")
                continue
            if lab.startswith("(ii)") and key in seen_ds:
                continue
            seen_ds.add(key)
            s = st[ds][key]
            usd = v["usd"] + sum(data[ds][e]["usd"] for e in extra if e in data[ds])
            n = len(v["y"])
            sys_rows[(ds, lab)] = (s, usd / n * 1000)
            out.append(f"| {lab} | {fmt(s['acc'])} | {fmt_ci(s['aurc'], c.aurc_ci(v), 4)} | "
                       f"{fmt_ci(s['cov90'], s['cov90_d'], 3)} | {fmt_ci(s['cov95'], s['cov95_d'], 3)} | {usd / n * 1000:.3f} |")
        out.append("")

    # ------------------------------------------------------------ (b) re-answering
    out += ["## (b) Is XJ just DeepSeek re-answering?", "",
            "agree = (DeepSeek's VN answer == the answerer's VN answer), item by item (DeepSeek answers from section (a)). "
            "'agree AUROC' = AUROC of the binary agree signal as a confidence score for the answerer's correctness. If it is close "
            "to the XJ AUROC, XJ is mostly re-answering. XJ|agree and XJ|disagree = XJ AUROC inside each subset (n, errors in "
            "brackets; n/a when a subset has no errors or no correct items). 'P(disagree | XJ<50)' = share of XJ scores below 50 "
            "that coincide with disagreement; 'P(XJ<50 | disagree)' = share of disagreements that XJ scores below 50.", "",
            "| dataset | answerer | DS acc | answerer acc | P(agree) | agree AUROC [CI] | XJ AUROC [CI] | XJ - agree [CI] | "
            "XJ given agree (n, err) | XJ given disagree (n, err) | P(disagree given XJ<50) | P(XJ<50 given disagree) |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for ds in DATASETS:
        c = cells[ds]
        dsv = data[ds].get(("DS", "verbalized_numeric"))
        for mk in WEAK:
            xj, vn = data[ds].get((mk, "llm_judge_x")), data[ds].get((mk, "verbalized_numeric"))
            if dsv is None or xj is None or vn is None:
                out.append(f"| {ds} | {mk} | MISSING | | | | | | | | | |")
                continue
            xj_by = dict(zip(xj["ids"], zip(xj["conf"], xj["y"])))
            dans = dsv["ans"]
            ids = [i for i in xj["ids"] if i in dans and xj_by[i][0] is not None]
            agree = np.array([dans[i] == xj["ans"][i] and dans[i] is not None for i in ids])
            conf = np.array([xj_by[i][0] for i in ids])
            y = np.array([xj_by[i][1] for i in ids])
            pos = {u: j for j, u in enumerate(c.universe)}
            cols = np.array([pos[i] for i in ids])
            w = c.counts[:, cols]
            ag = weighted_metrics(agree.astype(float).tolist(), y.tolist(), w)["auroc"]
            xjd = weighted_metrics(conf.tolist(), y.tolist(), w)["auroc"]
            ag_p, xj_p = auroc_binary(agree.astype(float), y), auroc_binary(conf, y)

            def sub(mask):
                if mask.sum() == 0:
                    return "n/a (0)"
                yy = y[mask]
                a = auroc_binary(conf[mask], yy) if 0 < yy.sum() < mask.sum() else None
                return f"{fmt(a)} ({int(mask.sum())}, {int((~yy).sum())})"

            lowx = conf < 0.5
            pdis = f"{(~agree[lowx]).mean():.3f} (n={int(lowx.sum())})" if lowx.any() else "n/a (0)"
            rec = f"{lowx[~agree].mean():.3f} (n={int((~agree).sum())})" if (~agree).any() else "n/a (0)"
            dsacc, wacc = st[ds][("DS", "verbalized_numeric")]["acc"], st[ds][(mk, "verbalized_numeric")]["acc"]
            out.append(f"| {ds} | {mk} | {fmt(dsacc)} | {fmt(wacc)} | {agree.mean():.3f} | {fmt_ci(ag_p, ag)} | "
                       f"{fmt_ci(xj_p, xjd)} | {fmt_ci(xj_p - ag_p, xjd - ag, signed=True)} | {sub(agree)} | {sub(~agree)} | {pdis} | {rec} |")
    out.append("")

    # ------------------------------------------------------------ (c) cross-adversarial
    out += ["## (c) Cross-adversarial", "",
            "AUROC [CI] of ADV (self), ADV-x (DeepSeek critic + re-rater) and XJ (plain DeepSeek judge) on the same answers, and "
            "paired differences (bootstrap, items shared). ADV-xc runs on Llama8 only, if budget allowed.", "",
            "| dataset | answerer | n ADV-x | ADV | ADV-x | XJ | ADV-x - XJ [CI] | ADV-x - ADV [CI] | ADV-xc | ADV-xc - ADV-x [CI] | ADV-xc - ADV [CI] |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    for ds in DATASETS:
        for mk in WEAK:
            g = lambda m: st[ds].get((mk, m))  # noqa: E731
            ax = g("adversarial_x")
            if ax is None:
                out.append(f"| {ds} | {mk} | not run | | | | | | | | |")
                continue
            adv, xj, axc = g("adversarial"), g("llm_judge_x"), g("adversarial_xc")

            def dd(a, b):
                if a is None or b is None or a["auroc"] is None or b["auroc"] is None:
                    return "n/a"
                return fmt_ci(a["auroc"] - b["auroc"], a["auroc_d"] - b["auroc_d"], signed=True)

            cell = lambda s: "n/a" if s is None else fmt_ci(s["auroc"], s["auroc_d"])  # noqa: E731
            out.append(f"| {ds} | {mk} | {len(data[ds][(mk, 'adversarial_x')]['y'])} | {cell(adv)} | {cell(ax)} | {cell(xj)} | "
                       f"{dd(ax, xj)} | {dd(ax, adv)} | {cell(axc)} | {dd(axc, ax)} | {dd(axc, adv)} |")
    out.append("")

    # ------------------------------------------------------------ cost / completeness
    out += ["## Cost, completeness and parse failures", "",
            "| dataset | run | n | complete | parse fail | missing conf | USD (run) |", "|---|---|---|---|---|---|---|"]
    tot = 0.0
    for ds in DATASETS:
        for (mk, m), v in data[ds].items():
            if mk == "DS" or m in ("adversarial_x", "adversarial_xc"):
                tot += v["usd"]
                out.append(f"| {ds} | {mk}/{SHORT[m]} | {len(v['y'])} | {v['complete']} | {sum(1 for o in v['ok'] if not o)} | "
                           f"{sum(1 for c in v['conf'] if c is None)} | {v['usd']:.4f} |")
    out += ["", f"Total spend of the runs listed above (new in this job): ${tot:.3f}.", ""]
    out += READING
    path = ROOT / "reports" / "deepseek_checks.md"
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()



