"""Free method fixes from the fidelity audit: do they change a method's standing? (no API calls)

    python -m analysis.free_fixes

Compares each analysis-level variant of analysis/variants.py with the method's current version on the map's cells
(46 model x task cells, same items for every method): pooled AUROC and coverage@95%-precision, paired two-stage
cluster bootstrap exactly as analysis/map_pool (cells, then items; B = 4000). Then checks whether the best variant of
each family changes the family's standing in the map (reference of the row, non-inferior set, "Use").

Also: SC for code with the missing behaviour signatures filled (analysis/code_signatures.py), the VC cross-fitted
level map (ECE/Brier only), and the variant definitions.

Writes reports/free_fixes.md and reports/free_fixes.csv (new files; the map files are untouched).
"""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from analysis import map as M
from analysis import map_pool as PL
from analysis import stacking as ST
from analysis import uncertainty as U
from analysis import variants as V
from analysis._lock import results_lock

PAPER_DIR = M.PAPER_DIR
ROW_NAMES = M.ROW_NAMES
SEED_OFFSET = 700
HEADLINE = "cov95"
MIN_GAIN = 0.01        # adoption rule: pooled coverage@95 gain needed for a variant to replace the current version


# =========================================================================== pooling helpers

def row_cells(cells: Sequence[dict], row: str, size: str = "all") -> list[dict]:
    return [c for c in cells if (row == M.POOLED or c["row"] == row) and (size == "all" or c["size"] == size)]


def pool_row(cells: Sequence[dict], row: str, k: str, ms: Sequence[str], ref: str | None = None, allowed: Sequence[bool] | None = None,
             seed: int = 0, run_min: float = 0.0) -> dict | None:
    cs = row_cells(cells, row)
    if not cs:
        return None
    P, D, Cst = PL.cell_arrays(cs, k, ms)
    return PL.pooled_vs_reference(P, D, Cst, list(ms), allowed, seed=seed, run_min=run_min, tl=None, ref=ref)


def fam_members(cells: Sequence[dict], fam: str) -> list[str]:
    return [fam] + [v.key for v in V.VARIANTS if v.base == fam]


def family_tables(cells: Sequence[dict]) -> dict[str, dict]:
    """family -> {(row, metric): pooled result with the base method as reference}."""
    out: dict[str, dict] = {}
    for fi, fam in enumerate(V.FAMILIES):
        ms = fam_members(cells, fam)
        d = {}
        for ri, row in enumerate(ROW_NAMES):
            for k in M.METRICS:
                res = pool_row(cells, row, k, ms, ref=fam, seed=PL.POOL_SEED + SEED_OFFSET + 31 * fi + ri)
                if res:
                    d[(row, k)] = res
        out[fam] = d
    return out


def best_variant(tab: Mapping, fam: str, metric: str = HEADLINE) -> str:
    """Variant (or the base) with the highest pooled-mean difference vs the base in the 'Any task' row, headline
    metric first, AUROC as tie-break. Decided by the pooled point estimates, not by significance."""
    res_h, res_a = tab[(M.POOLED, metric)], tab[(M.POOLED, "auroc" if metric == "cov95" else "cov95")]

    def score(m):
        return (res_h["stats"][m].get("d", 0.0) if m != fam else 0.0, res_a["stats"].get(m, {}).get("d", 0.0) if m != fam else 0.0)
    return max(res_h["stats"], key=lambda m: (score(m), m == fam, m))


def adopt(tab: Mapping, m: str) -> bool:
    """Adoption rule: pooled (Any task) coverage@95 gain >= MIN_GAIN and AUROC not significantly worse."""
    sc, sa = tab[(M.POOLED, "cov95")]["stats"][m], tab[(M.POOLED, "auroc")]["stats"][m]
    return bool(sc.get("d", 0.0) >= MIN_GAIN and significant(sa) >= 0)


def adopted_variants(cells: Sequence[dict]) -> dict[str, str]:
    """family -> the adopted method key (the variant if it passes the adoption rule, else the current version)."""
    tabs = family_tables(cells)
    out = {}
    for fam in V.FAMILIES:
        b = best_variant(tabs[fam], fam)
        out[fam] = b if b != fam and adopt(tabs[fam], b) else fam
    return out


def significant(s: Mapping) -> int:
    """+1 / -1 if the 95% CI of the difference to the base excludes 0, else 0."""
    if "lo" not in s or any(math.isnan(s[x]) for x in ("lo", "hi")):
        return 0
    return 1 if s["lo"] > 0 else (-1 if s["hi"] < 0 else 0)


# =========================================================================== standing

def method_sets(cells: Sequence[dict], best: Mapping[str, str]) -> tuple[list[str], list[str]]:
    base = list(M.METHODS)
    imp = [best.get(m, m) for m in base]
    return base, imp


def standing(cells: Sequence[dict], lp: Mapping[str, bool], best: Mapping[str, str]) -> list[dict]:
    """Per (row, metric, branch): reference and 'Use' with the current method set vs the set in which every family is
    replaced by its best variant (same number of candidates)."""
    base, imp = method_sets(cells, best)
    out = []
    for ri, row in enumerate(ROW_NAMES):
        for k in M.METRICS:
            cs = row_cells(cells, row)
            if not cs:
                continue
            for br in M.BRANCHES:
                recs = {}
                for tag, ms in (("current", base), ("improved", imp)):
                    allowed = [br == "all" or not lp[m.split("@")[0]] for m in ms]
                    P, D, Cst = PL.cell_arrays(cs, k, ms)
                    res = PL.pooled_vs_reference(P, D, Cst, ms, allowed, seed=PL.POOL_SEED + ri, tl=None)
                    recs[tag] = (res, PL.recommend_pooled(res, M.MARGINS[k][M.DEFAULT_LEVEL]))
                out.append({"row": row, "metric": k, "branch": br, "recs": recs, "base_set": base, "imp_set": imp})
    return out


def label(m: str) -> str:
    if "@" in m:
        return V.VKEY[m].label
    return M.FULL[m]


# =========================================================================== SC for code with filled signatures

def code_sc_cells(cells: Sequence[dict], b: int = M.B) -> list[dict]:
    """For the 8 code cells: SC as 'share of the 5 samples that behave like the VN program' (the stacking definition),
    with the VN program's signature missing (before) and filled (after). Label = VN's correctness."""
    from analysis import explore as E
    code_tasks = ("humanevalplus", "mbppplus")
    sel = [r for r in M.select_runs(E.load_run_rows()) if r["variant"] in code_tasks and r["method"] in ("verbalized_numeric", "self_consistency")]
    recs = V.load_records(sel)
    by = defaultdict(dict)
    for r in sel:
        by[(r["variant"], r["model"])][r["method"]] = r
    sigs = {t: ST.exec_signatures(ST.read_jsonl_tolerant(p)) for t, p in ST.EXEC_CACHES.items()}
    out = []
    for c in cells:
        if c["task"] not in code_tasks:
            continue
        key = next(k for k in by if k[0] == c["task"] and M.DIAG_MODELS[k[1]] == c["model"])
        vn_run, sc_run = by[key]["verbalized_numeric"], by[key]["self_consistency"]
        vn = {r["item_id"]: r for r in recs[vn_run["run_id"]]}
        u_before, u_after, n_fb_before, n_fb_after = [], [], 0, 0
        for sc in recs[sc_run["run_id"]]:
            v = vn.get(sc["item_id"])
            if v is None:
                continue
            code, ex = v["answer"], sc["extra"]
            n, samples = int(ex.get("n_samples") or 5), ex.get("samples") or []
            sig_after = ST.code_sig(sigs[c["task"]], sc["item_id"], code)
            res = []
            for sig_vn, tag in ((None if c["model"] == "Qwen3-30B" else sig_after, "before"), (sig_after, "after")):
                if code is None:
                    val, fb = 0.0, False
                else:
                    agree = [ST.agree_code(code, sig_vn, s, ST.code_sig(sigs[c["task"]], sc["item_id"], s)) for s in samples]
                    if sig_vn is None and not any(agree):
                        cf = sc["confidence"]
                        val, fb = (math.nan if cf is None else float(cf)), True
                    else:
                        val, fb = sum(bool(a) for a in agree) / n, False
                res.append((val, fb))
            (vb, fb_b), (va, fb_a) = res
            u_before.append((sc["item_id"], "", vb, bool(v["correct"])))
            u_after.append((sc["item_id"], "", va, bool(v["correct"])))
            n_fb_before += fb_b
            n_fb_after += fb_a
        units = {"vn": c["units"]["verbalized_numeric"], "sc_own": c["units"]["self_consistency"], "sc_vn_before": u_before,
                 "sc_vn_after": u_after}
        res = V.analyse_lite(units, M.SEED + 900 + len(out), b)
        out.append({"task": c["task"], "row": c["row"], "model": c["model"], "size": c["size"], "cost": {}, "n_fb_before": n_fb_before,
                    "n_fb_after": n_fb_after, "n": len(u_after), **res})
    return out


# =========================================================================== VC (ECE / Brier only)

def vc_rows() -> list[dict]:
    p = PAPER_DIR / "calibration.csv"
    if not p.exists():
        return []
    with p.open(newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["level"] in ("row", "pooled") and r["signal"] in ("verbalized_categorical", "vc_remap")]
    return rows


# =========================================================================== report

def f3(x, nd=3, sign=False) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def dci(s: Mapping, nd: int = 3) -> str:
    if "d" not in s or math.isnan(s["d"]):
        return "n/a"
    star = "*" if significant(s) else ""
    return f"{s['d']:+.{nd}f} [{s['lo']:+.{nd}f}, {s['hi']:+.{nd}f}]{star}"


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def verify_against_map(cells: Sequence[dict], lp: Mapping[str, bool]) -> tuple[float, int]:
    """Max abs difference between this build's base-method pooled means and reports/map.csv (cov95 and auroc, all-methods)."""
    p = PAPER_DIR / "map.csv"
    if not p.exists():
        return math.nan, 0
    ref = {}
    with p.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["size"] == "all" and r["min_cell_errors"] == "0" and r["branch"] == "all" and r["pooled_mean_metric"]:
                ref[(r["row"], r["metric"], r["method"])] = float(r["pooled_mean_metric"])
    worst, n = 0.0, 0
    for row in ROW_NAMES:
        for k in M.METRICS:
            res = pool_row(cells, row, k, list(M.METHODS), allowed=None, seed=PL.POOL_SEED, run_min=0.5)
            if not res:
                continue
            for m, s in res["stats"].items():
                key = (row, k, m)
                if key in ref:
                    worst = max(worst, abs(ref[key] - s["mean"]))
                    n += 1
    return worst, n


def build_report(cells, lp, code_cells) -> tuple[str, list[dict], dict[str, str]]:
    fam_tabs = family_tables(cells)
    best = {fam: best_variant(fam_tabs[fam], fam) for fam in V.FAMILIES}
    csv_rows: list[dict] = []
    for fam, tab in fam_tabs.items():
        for (row, k), res in tab.items():
            for m, s in res["stats"].items():
                csv_rows.append({"family": fam, "method": m, "label": label(m), "row": row, "metric": k, "n_cells_method": s["n_run"],
                                 "n_cells_with_base": s.get("n_both"), "pooled_mean": round(s["mean"], 5), "diff_vs_current": round(s.get("d", 0.0), 5),
                                 "ci_lo": round(s.get("lo", 0.0), 5), "ci_hi": round(s.get("hi", 0.0), 5),
                                 "ci_excludes_0": int(significant(s) != 0), "is_best_variant": int(m == best[fam])})
    maxdiff, nchk = verify_against_map(cells, lp)
    L: list[str] = []
    L.append("# Free method fixes from the fidelity audit: do they change a method's standing?\n")
    L.append("Generated by `python -m analysis.free_fixes` from cached data only (no API calls). Variants are ANALYSIS-LEVEL: "
             "`analysis/variants.py` re-reads the stored per-token probabilities, vote counts, adversarial fields and top-2 "
             "probabilities and re-scores the SAME answers on the SAME items, so correctness, items, cost and clusters are those "
             "of the base run. The map files (`map.*`) are untouched; the base-method numbers here reproduce `map.csv` "
             f"(max abs difference of the pooled means over {nchk} method x row x metric entries: {maxdiff:.1e}).\n")
    L.append("## Method\n")
    L.append("- 46 model x task cells of the map (4 models; up to 200 items per cell; the same items for every method). Per cell the item "
             f"bootstrap (B = {M.B}) is shared by the base method and its variants. Rows = the map's task types; 'Any task' pools all cells.")
    L.append(f"- Pooled difference (variant - current) = mean over the row's cells with a two-stage cluster bootstrap (cells, then items; "
             f"B = {PL.POOL_B}) as in `analysis/map_pool.py`; `*` = the 95% CI excludes 0. CIs are per comparison, NOT corrected for the "
             f"{len(V.VARIANTS)} variants tried.")
    L.append("- Where a variant cannot be computed for a run (the needed field was not stored) the run keeps the current score, so the "
             "difference is exactly 0 there; coverage below. A run uses a variant only if it is computable for >= 90% of its rows.")
    L.append("- **Choosing the best variant (decided by the point estimate of the pooled coverage@95 difference in the 'Any task' row, AUROC as tie-break; "
             "the current version competes).** This is a forking-paths risk: the best of k variants is optimistic. The CIs of the "
             "chosen variant therefore overstate the evidence; the full tables are given so the choice can be audited.\n")
    L.append("## Variants\n")
    L.append("| Family | Key | What it is | Cells where computed (of cells with the base method) |\n|---|---|---|---|")
    for v in V.VARIANTS:
        have = [c for c in cells if v.key in c["coverage"]]
        used = [c for c in have if c["coverage"][v.key]["used"]]
        tasks = sorted({c["task"] for c in used})
        L.append(f"| {V.FAMILY_SHORT[v.base]} | `{v.key}` | {v.label}: {v.what} | {len(used)} of {len(have)} ({', '.join(tasks) if len(tasks) < 9 else 'most tasks'}) |")
    L.append("\nNot computable: TL per-token variants for code (only the length-normalised confidence and the product were stored; no per-token list), SROIE "
             "and BC5CDR (field-level spans), bfcl_mt (only the mean and the weakest message are stored); SC entropy/margin for BC5CDR "
             "(per-concept votes) and the ADV delta/min for BC5CDR. A verbalized_top2 run exists only for classification, judging and When2Call.\n")
    L.append("**A data quirk found on the way.** The stored token-probability confidence of the older Llama records INCLUDES the end-of-turn token "
             "(`<|eot_id|>`; Qwen's `<|im_end|>` is about 1.0 and harmless). In Llama-8B RewardBench that is 124 of 200 rows with a different score "
             "(for Llama-3.3-70B 1 to 5 rows per cell). `token_logprobs@prod` removes it; it is the clean version of the map's score and the comparison "
             "'current vs @prod' measures whether the end-of-turn probability helped or hurt.\n")

    # ---- summary
    L.append("## Summary: the best variant of each family against the current version (pooled over all 46 cells)\n")
    L.append("| Family | Current | Best variant (by coverage@95) | Δ coverage@95 [95% CI] | Δ AUROC [95% CI] | Current handicapped? |")
    L.append("|---|---|---|---|---|---|")
    verdicts = {}
    for fam in V.FAMILIES:
        tab = fam_tabs[fam]
        b = best[fam]
        sc, sa = tab[(M.POOLED, "cov95")]["stats"][b], tab[(M.POOLED, "auroc")]["stats"][b]
        if b == fam:
            verdict = "No: the current version is the best of the set"
        elif significant(sc) > 0 or significant(sa) > 0:
            verdict = "Yes, modestly (CI excludes 0 on " + " and ".join(n for n, s in (("coverage@95", sc), ("AUROC", sa)) if significant(s) > 0) + "; best-of-k, not corrected)"
        else:
            verdict = "No clear evidence (CI includes 0)"
        verdicts[fam] = verdict
        L.append(f"| {V.FAMILY_SHORT[fam]} | {M.FULL[fam]} | {label(b)} | {dci(sc) if b != fam else '0'} | {dci(sa) if b != fam else '0'} | {verdict} |")
    L.append("")

    # ---- per family
    for fam in V.FAMILIES:
        tab = fam_tabs[fam]
        ms = fam_members(cells, fam)
        L.append(f"## {V.FAMILY_SHORT[fam]}: {M.FULL[fam]}\n")
        for k in M.METRICS:
            L.append(f"**{M.METRIC_NAME[k]}**: first line = the current version's pooled mean (cells with the method); other lines = pooled difference to it [95% CI], `*` = CI excludes 0.\n")
            rows_here = [r for r in ROW_NAMES if (r, k) in tab]
            L.append("| Version | " + " | ".join(f"{r} (n={tab[(r, k)]['stats'][fam]['n_run']})" for r in rows_here) + " |")
            L.append("|---|" + "---|" * len(rows_here))
            L.append(f"| **{M.FULL[fam]} (current)** | " + " | ".join(f"{tab[(r, k)]['stats'][fam]['mean']:.3f}" for r in rows_here) + " |")
            for m in ms[1:]:
                tag = " **(best)**" if m == best[fam] else ""
                L.append(f"| {label(m)}{tag} | " + " | ".join(dci(tab[(r, k)]["stats"][m]) if m in tab[(r, k)]["stats"] else "-" for r in rows_here) + " |")
            L.append("")
        # per-variant mean cost note
    L.append("All variants cost exactly what the base method costs (no new calls).\n")

    # ---- standing
    L.append("## Does the best variant change a method's standing in the map?\n")
    L.append("Same pooled non-inferiority machinery as `map.md` (reference = the row's best method by pooled mean, fixed from the point estimates; "
             f"non-inferior (NI) if the lower CI end of (method - reference) > -margin; margins {M.MARGINS['cov95'][1]} coverage@95, "
             f"{M.MARGINS['auroc'][1]} AUROC; 'Use' = cheapest NI method). 'Improved set' = the map's 12 methods with each family replaced by its "
             f"best variant by point estimate ({', '.join(f'{V.FAMILY_SHORT[f]}: {label(best[f])}' for f in V.FAMILIES if best[f] != f) or 'none changed'}) "
             "-- the most generous test of whether any fix matters. A swap of the reference WITHIN a family (e.g. ADV -> ADV min) is not a change of standing.\n")
    st = standing(cells, lp, best)
    fam_of = lambda m: m.split("@")[0]   # noqa: E731
    changed, ni_flips, n_entries = [], [], 0
    for s in st:
        res_c, rec_c = s["recs"]["current"]
        res_i, rec_i = s["recs"]["improved"]
        if res_c is None or res_i is None:
            continue
        n_entries += 1
        tag = f"{s['row']} / {M.METRIC_NAME[s['metric']]} / {'all' if s['branch'] == 'all' else 'no-logprobs'}"
        if fam_of(res_c["ref"]) != fam_of(res_i["ref"]) or fam_of(rec_c["recommended"]) != fam_of(rec_i["recommended"]):
            changed.append(f"{tag}: ref {label(res_c['ref'])} -> {label(res_i['ref'])}, Use {label(rec_c['recommended'])} -> {label(rec_i['recommended'])}")
        marg = M.MARGINS[s["metric"]][M.DEFAULT_LEVEL]
        for fam in V.FAMILIES:
            if best[fam] == fam or fam not in res_c["stats"] or best[fam] not in res_i["stats"]:
                continue
            a, b2 = res_c["stats"][fam], res_i["stats"][best[fam]]
            ok_c, ok_i = PL.is_ni(a, res_c["ref"], fam, marg), PL.is_ni(b2, res_i["ref"], best[fam], marg)
            ni_flips.append((tag, fam, a["mean"], b2["mean"], a["d"], b2["d"], ok_c, ok_i))
    L.append(f"- Entries tested: {n_entries} (task-type row x metric x branch).")
    L.append(f"- **Entries where the reference or 'Use' moves to a different METHOD FAMILY: {len(changed)}**" + (":" if changed else "."))
    for x in changed:
        L.append(f"  - {x}")
    flips = [x for x in ni_flips if x[6] != x[7]]
    L.append(f"- Entries where a replaced family's non-inferiority flips: {len(flips)} of {len(ni_flips)}" + (":" if flips else "."))
    for tag, fam, m0, m1, d0, d1, o0, o1 in flips:
        L.append(f"  - {tag}: {V.FAMILY_SHORT[fam]} {m0:.3f} ({d0:+.3f}, {'NI' if o0 else 'not NI'}) -> {m1:.3f} ({d1:+.3f}, {'NI' if o1 else 'not NI'})")
    big = sorted(ni_flips, key=lambda x: -abs(x[3] - x[2]))[:3]
    L.append("- Largest movement of a replaced family's pooled mean: " + "; ".join(f"{tag}: {V.FAMILY_SHORT[fam]} {m0:.3f} -> {m1:.3f}" for tag, fam, m0, m1, *_ in big) + ".")
    adopted = {fam: (best[fam] if best[fam] != fam and adopt(fam_tabs[fam], best[fam]) else fam) for fam in V.FAMILIES}
    L.append("")
    L.append(f"**Adoption rule (a judgement, set after seeing the first pass of the pooled differences, so not pre-registered):** a variant replaces the current version only if its pooled coverage@95 gain in the 'Any task' row is "
             f"at least {MIN_GAIN:g} and its pooled AUROC difference is not significantly negative. Adopted: "
             + (", ".join(f"{V.FAMILY_SHORT[f]} -> {label(a)}" for f, a in adopted.items() if a != f) or "none -- every family keeps its current version")
             + ". `map_v4` uses the adopted set.\n")

    # ---- code SC
    L.append("## SC for code with the missing behaviour signatures filled\n")
    L.append("Stacking-style SC for code = share of the 5 samples that behave like the VN program (same behaviour signature on the problem's test "
             "inputs); label = VN's correctness. Until now the VN program of Qwen3-30B had no cached signature for 68/163 HumanEval+ and 98/199 MBPP+ "
             "items (only programs that were also an SC sample had been signature-run), and `analysis/stacking.sc_share` fell back to SC's own "
             "confidence for them. `python -m analysis.code_signatures` ran those 166 programs (plus 4 SC samples) through the repo's sandbox "
             "(`tasks/sandbox.py` via the task's `behaviour`, static screen first; 0 programs refused; 9 'run_failed' signatures, which form one cluster as in "
             "`vote_answers`). 'Before' is emulated by dropping the Qwen3-30B VN signatures (an identical program text still agrees); the 4 "
             "previously missing SC-sample signatures are not emulated, and the emulation gives slightly more fallback rows than the 68 / 98 programs that really lacked a signature because it drops every Qwen3-30B VN signature. Per cell, with item-bootstrap 95% CIs:\n")
    L.append("| Cell | Items | VN AUROC | SC (own majority; the map's) AUROC | SC-vs-VN, before AUROC | SC-vs-VN, after AUROC | fallback rows before -> after | SC-vs-VN cov@95 before -> after | VN cov@95 |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for c in code_cells:
        P = c["points"]
        L.append(f"| {c['task']} / {c['model']} | {c['n']} | {f3(P['auroc']['vn'])} | {f3(P['auroc']['sc_own'])} | {f3(P['auroc']['sc_vn_before'])} | "
                 f"{f3(P['auroc']['sc_vn_after'])} | {c['n_fb_before']} -> {c['n_fb_after']} | {f3(P['cov95']['sc_vn_before'], 2)} -> {f3(P['cov95']['sc_vn_after'], 2)} | {f3(P['cov95']['vn'], 2)} |")
    q = [c for c in code_cells if c["model"] == "Qwen3-30B"]
    if q:
        L.append("")
        for k in M.METRICS:
            res = pool_row(q, M.POOLED, k, ["sc_vn_before", "sc_vn_after", "vn", "sc_own"], ref="sc_vn_before", seed=PL.POOL_SEED + 911)
            if res:
                s = res["stats"]
                L.append(f"- Qwen3-30B, both code benchmarks pooled, {M.METRIC_NAME[k]}: SC-vs-VN before {s['sc_vn_before']['mean']:.3f}, after {s['sc_vn_after']['mean']:.3f} "
                         f"(Δ {dci(s['sc_vn_after'])}); VN {s['vn']['mean']:.3f}; SC own-majority {s['sc_own']['mean']:.3f}.")
    allc = [c for c in code_cells]
    for k in M.METRICS:
        res = pool_row(allc, M.POOLED, k, ["sc_vn_before", "sc_vn_after", "vn", "sc_own"], ref="sc_vn_before", seed=PL.POOL_SEED + 912)
        if res:
            s = res["stats"]
            L.append(f"- All 8 code cells, {M.METRIC_NAME[k]}: before {s['sc_vn_before']['mean']:.3f} -> after {s['sc_vn_after']['mean']:.3f} (Δ {dci(s['sc_vn_after'])}); VN {s['vn']['mean']:.3f}; SC own-majority (the map's SC) {s['sc_own']['mean']:.3f}.")
    L.append("\nThe map's SC for code (`sc_own`) was never affected by the missing signatures (it clusters the 5 samples, all of which had signatures); "
             "only the stacking features and any 'SC agrees with VN' score were. The stacking tables in `reports/stacking.md` were not rebuilt.\n")

    # ---- VC
    L.append("## VC: cross-fitted per-level accuracy map (ECE and Brier only)\n")
    L.append("Already implemented in `analysis/calibration.py` (`vc_remap`: 2-fold cross-fitting by item, 10 random splits, shrunk and made monotone) and reported in "
             "`reports/calibration.csv`; nothing is re-fitted here. **This changes ECE and Brier only: the order of the three levels is kept, so AUROC and coverage@95 can "
             "only move through ties** (the cross-fitted AUROC is slightly lower because the two folds use different maps). Mean over the row's cells:\n")
    vr = vc_rows()
    if vr:
        L.append("| Task type | VC fixed 0.9/0.6/0.3: ECE / Brier / AUROC | VC cross-fitted: ECE / Brier / AUROC |\n|---|---|---|")
        byrow = defaultdict(dict)
        for r in vr:
            byrow[r["row"]][r["signal"]] = r
        for row in ROW_NAMES:
            d = byrow.get(row)
            if d and "verbalized_categorical" in d and "vc_remap" in d:
                a, b2 = d["verbalized_categorical"], d["vc_remap"]
                L.append(f"| {row} | {a['ece']} / {a['brier']} / {a['auroc']} | {b2['ece']} / {b2['brier']} / {b2['auroc']} |")
    L.append("\nCaveat from the same file: VC says 'High' for about 90% of units, so the re-mapped ECE is low because the map moves almost every unit to the "
             "cell's base accuracy, not because the signal discriminates.\n")

    L.append("## Names\n")
    L.append("`p_true` is now displayed as **Self-probing (verbalized)** in `analysis/map.py` (`FULL`) and the HTML note (`analysis/map_html.py`). The internal key `p_true` "
             "and every cache are unchanged. Regenerating `map.md` / `map.html` (not done here, to leave the existing outputs untouched) will pick the name up; "
             "`map_v4.*` uses it.\n")
    L.append("## Caveats\n")
    L.append("- Best-of-k selection (13 variants) is optimistic; treat 'handicapped' verdicts as exploratory unless the effect is large and the CI far from 0.")
    L.append("- ADV is an exploratory protocol; its variants are labelled exploratory too. 1 - would_switch is binary (two levels), so its AUROC is capped by ties.")
    L.append("- Token probabilities are stored rounded to 6 decimals; probabilities above 0.9999995 appear as 1.0, so min/geo-mean/last-token have more ties than the underlying values.")
    L.append("- The top-2 variants exist only for classification, judging and When2Call (27 cells).")
    return "\n".join(L) + "\n", csv_rows, adopted


def main() -> None:
    with results_lock():
        data = V.cached_build()
        cells, lp = data["cells"], data["lp"]
        code_cells = code_sc_cells(cells)
        text, rows, best = build_report(cells, lp, code_cells)
        (PAPER_DIR / "free_fixes.md").write_text(text, encoding="utf-8")
        write_csv(PAPER_DIR / "free_fixes.csv", rows)
    print("best variants:", best)


if __name__ == "__main__":
    main()
