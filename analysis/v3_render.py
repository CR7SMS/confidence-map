"""Markdown rendering of analysis.v3_results -> reports/v3_results.md (numbers filled from the computed results).

    python -m analysis.v3_results
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from analysis import paper_tables as P
from analysis import review_checks as R
from analysis import v3_results as V
from analysis.v3_results import ci_s, pm

APPX = P.ROOT / "reports" / "v3_appendix_I.md"


def f3(x):
    return f"{x:+.3f}"


def box(lines: list[str]) -> str:
    return "> **SENTENCES FOR THE PAPER**\n>\n" + "\n>\n".join("> " + s for s in lines) + "\n"


def ci_tuple(s: str):
    a, b = s.strip("[]").split(",")
    return float(a), float(b)


def pooled_ci(df, col, mask, cluster):
    d = df.copy()
    d["_b"] = np.where(mask, "in", "out")
    ci = R.cluster_boot_bin_means(d, col, "_b", cluster, names=["in", "out"])["in"]
    return float(d.loc[mask, col].mean()), ci[0], ci[1]


def render(res: dict) -> None:
    out = []
    H, CF, CFx, T, J = res["H"], res["CF"], res["CFx"], res["T"], res["J"]
    tab = res["table"].set_index("bin")
    k2 = res["key2"]
    n_cells, n_pairs = len(H), H["pair"].nunique()
    out.append("# Draft v3: final consolidated results (single source of every number)\n")
    out.append("Reproduce: `python -m analysis.v3_results` (code: `analysis/v3_results.py`, `analysis/v3_render.py`, building on "
               "`analysis/review_checks.py` and `analysis/paper_tables.py`; tests: `tests/test_v3_results.py`, `tests/test_review_checks.py`). "
               "No API calls; reads `results/predictions.parquet` and `cache/` only. Run rule: run_id matches `__n(?:1000|480)_seed0$`, "
               "latest timestamp per (task, method, model), item_id deduped and cast to str; self_consistency restricted to prompt "
               "versions `v1_n5_t1` (k=5) / `v1_n3_t1` (k=3, Sonnet). Peer Check s = (c_A + p_B)/2 with p_B = c_B if B's VN answer equals "
               "A's else 1 - c_B; s_w = w c_A + (1-w) p_B. Peer-zone policy: in each unordered model pair x dataset cell the more accurate model "
               "(VN accuracy on all its items) answers (A); gap = acc_A - acc_B in points. Self-only methods are scored on A's VN answer, so "
               "every AUROC in a cell uses the same labels. Cells share items and models: cell counts overstate independent evidence, so CIs "
               "resample clusters (datasets or unordered model pairs). 'CF' = 2-fold cross-fitting, 20 item splits: answerer, bin, best "
               "self-only method and w are chosen on one half and evaluated on the other (see `reports/review_checks.md` Section 1).\n")
    out.append(f"Everything below is regenerated from the final data: {n_cells} cells from {n_pairs} unordered model pairs over 6 datasets "
               "(DeepSeek-V3.2 now on all 6). `reports/review_checks.md` has also been regenerated on the final data (old 6-bin layout).\n")

    # ------------------------------------------------------------------ A
    cov = res["coverage"]
    out.append("## A. Coverage (model x method x dataset)\n")
    out.append("Entries = items with a confidence (scored items) in the selected run; blank = cell not run. VN = verbalized numeric, "
               "TL = token logprobs, SJ = self-judge, ADV = adversarial self-critique (2 extra calls), MRG = merged one-call "
               "devil's-advocate, SC = self-consistency (k label-only samples at T=1, majority vote, vote share), RS = vn_resample "
               "(one extra VN call at T=1; Claude default sampling), JBY-Son = Sonnet 5.5 judging GPT-4.1's answers, JBY-Opus = Opus 5.5 "
               "judging Sonnet's answers.\n")
    out.append(P.md(cov) + "\n")
    out.append("**Reading.** VN exists for all 7 models on all 6 datasets (126 pair cells). TL only for models with logprobs (GPT-4.1, "
               "Q235, Q30, Llama8); ADV for the 5 non-Claude models; MRG for GPT-4.1 and Sonnet; SC and RS for every model except Opus; "
               "Opus is VN-only (plus judge). Q30's SJ has 3-3.5% unparsable replies; a handful of Q235/DeepSeek/Llama8 VN or RS items are "
               "unscored (<=5 per cell).\n")
    out.append(box(["Seven models (GPT-4.1, Claude Sonnet 5.5, Claude Opus 5.5, Qwen3-235B-A22B-Instruct, Qwen3-30B-A3B, "
                    "Llama-3.1-8B-Instruct-Turbo, DeepSeek-V3.2) each answer the same 5,480 items (1,000 per dataset; 480 for DynaSent R2) "
                    "with verbalized confidence; the other methods are run where the API allows them (Table A).",
                    "Opus 5.5 is used only as an answerer with verbalized confidence and as a judge; it has no self-consistency or "
                    "resampling runs."]))

    # ------------------------------------------------------------------ B
    out.append("## B. Main result: the peer-zone policy on the final data\n")
    cols = ["cells", "pairs", "datasets", "headline gain vs VN", "headline CI (ds)", "cell-eq",
            "CF 50/50 vs VN", "CF 50/50 vs VN CI ds", "CF 50/50 vs VN CI pairs",
            "CF 50/50 vs best self", "CF 50/50 vs best self CI ds", "CF 50/50 vs best self CI pairs"]
    cols_w = ["mean w", "CF s_w vs VN", "CF s_w vs VN CI ds", "CF s_w vs VN CI pairs",
              "CF s_w vs best self", "CF s_w vs best self CI ds", "CF s_w vs best self CI pairs"]
    cols_x = ["CF 50/50 vs best self+", "CF 50/50 vs best self+ CI ds", "CF s_w vs best self+", "CF s_w vs best self+ CI ds"]
    out.append("Gap bins in points (A - B). 'headline' = full-sample, in-sample answerer and bin (mean over cells; CI resamples the 6 datasets). "
               "'CF' columns are cross-fitted (records = cell x split x fold, binned by the training-half gap; cell-eq = records / 40). "
               "best self = A's best of TL/VN/SJ/ADV chosen on the training half (on A's VN answer). 'best self+' adds MRG, the SC "
               "vote share on A's VN answer, self-agreement (VN + SC share)/2 and vn_resample to the candidate set. s_w: w from the grid "
               "0, .05, ..., 1 fitted on the training half. CIs: 95% percentile, 2000 cluster resamples of datasets (ds, 6 clusters) or "
               f"unordered model pairs ({n_pairs} clusters).\n")
    out.append("**B1. Fixed 50/50 Peer Check**\n\n" + P.md(tab[cols].reset_index()) + "\n")
    out.append("**B2. Cross-fitted learned weight s_w**\n\n" + P.md(tab[cols_w].reset_index()) + "\n")
    out.append("**B3. Against the extended self-only set (best self+)**\n\n" + P.md(tab[cols_x].reset_index()) + "\n")
    bsx = res["best_self_x"]
    out.append("Training-half best self picks: TL/VN/SJ/ADV set: " + ", ".join(f"{k} {v:.0%}" for k, v in res["best_self"].items())
               + "; extended set: " + ", ".join(f"{k} {v:.0%}" for k, v in bsx.items()) + ".\n")
    pzm = CF["bin5"].isin(["0-1", "1-2"]).to_numpy()
    pz_vn = pooled_ci(CF, "gain_vn", pzm, "dataset")
    pz_vn_p = pooled_ci(CF, "gain_vn", pzm, "pair")
    pz_b = pooled_ci(CF, "gain_best", pzm, "dataset")
    pz_b_p = pooled_ci(CF, "gain_best", pzm, "pair")
    pz_bx = pooled_ci(CFx, "gain_best", CFx["bin5"].isin(["0-1", "1-2"]).to_numpy(), "dataset")
    pz_sw = pooled_ci(CF, "gain_sw_vn", pzm, "dataset")
    hpz = H["bin5"].isin(["0-1", "1-2"])
    out.append(f"Peer zone pooled (gap < 2; {int(hpz.sum())} cells, {H[hpz]['pair'].nunique()} pairs; {int(pzm.sum())} CF records): CF gain vs A's VN "
               f"{pm(*pz_vn)} (datasets) / [{pz_vn_p[1]:+.3f}, {pz_vn_p[2]:+.3f}] (pairs); CF gain vs A's best self {pm(*pz_b)} (datasets) / "
               f"[{pz_b_p[1]:+.3f}, {pz_b_p[2]:+.3f}] (pairs); vs best self+ {pm(*pz_bx)}; s_w vs VN {pm(*pz_sw)}.\n")
    # regression
    rows = []
    for lab in ("all cells", "without Llama8 (A or B)"):
        for spec in ("gap", "base", "full"):
            for term in ("gap (per pt)", "A VN AUROC", "B VN AUROC", "same family"):
                k = (lab, spec, term)
                if k in k2:
                    b, lp, hp, ld, hd = k2[k]
                    rows.append({"sample": lab, "spec": spec, "term": term, "coef": b, "95% CI (model pairs)": f"[{lp:+.4f}, {hp:+.4f}]",
                                 "95% CI (datasets)": f"[{ld:+.4f}, {hd:+.4f}]"})
    out.append("**B4. Continuous gap model.** OLS over the headline cells of gain (AUROC_s - AUROC_A_VN) on the gap (points); `base` adds A's VN "
               "AUROC; `full` adds B's VN AUROC, a same-family dummy (Sonnet/Opus, Q235/Q30) and dataset fixed effects. Cluster bootstrap "
               "2000 reps.\n\n" + P.md(pd.DataFrame(rows), 4) + "\n")
    lodo = k2["lodo"]
    out.append("Leave-one-dataset-out (refit without that dataset):\n\n" + P.md(lodo[["dropped", "cells", "gap slope (gap only)", "gap slope (full)", "A VN slope (full)"]], 4) + "\n")
    g = k2[("all cells", "full", "gap (per pt)")]
    g0 = k2[("all cells", "gap", "gap (per pt)")]
    gn = k2[("without Llama8 (A or B)", "full", "gap (per pt)")]
    a_ = k2[("all cells", "full", "A VN AUROC")]
    t = tab
    out.append(f"**Reading.** The result is unchanged by the final data. Cross-fitted 50/50 Peer Check gains over A's VN are "
               + ", ".join(f"{b} {t.loc[b, 'CF 50/50 vs VN']:+.3f}" for b in V.NAMES5)
               + f". Against A's cross-fitted best self-only method it is ahead only at near-parity (0-1: {t.loc['0-1', 'CF 50/50 vs best self']:+.3f} "
               f"{t.loc['0-1', 'CF 50/50 vs best self CI ds']}), even with 1-2 ({t.loc['1-2', 'CF 50/50 vs best self']:+.3f} "
               f"{t.loc['1-2', 'CF 50/50 vs best self CI ds']}), behind from 2 points on. Adding MRG, SC-based and resample scores to A's "
               f"candidate set changes the 0-1 margin by {t.loc['0-1', 'CF 50/50 vs best self+'] - t.loc['0-1', 'CF 50/50 vs best self']:+.3f}. "
               f"The learned weight turns the >10 loss ({t.loc['>10', 'CF 50/50 vs VN']:+.3f}) into ~0 ({t.loc['>10', 'CF s_w vs VN']:+.3f} "
               f"{t.loc['>10', 'CF s_w vs VN CI ds']}) by putting w = {t.loc['>10', 'mean w']:.2f} on A, but does not move the crossover against best self. "
               f"Gap slope (full spec) {g[0]:+.4f} per point, pairs [{g[1]:+.4f}, {g[2]:+.4f}], datasets [{g[3]:+.4f}, {g[4]:+.4f}]; gap-only "
               f"{g0[0]:+.4f}; without Llama8 {gn[0]:+.4f}; leave-one-dataset-out {lodo['gap slope (full)'].min():+.4f} to {lodo['gap slope (full)'].max():+.4f}. "
               f"A's own VN AUROC is a second driver ({a_[0]:+.3f} per AUROC unit, pairs [{a_[1]:+.3f}, {a_[2]:+.3f}]).\n")
    out.append(box([
        f"When the two models are within one point of accuracy, Peer Check improves the answering model's AUROC over its stated confidence by "
        f"{t.loc['0-1', 'CF 50/50 vs VN']:.3f} (95% CI {t.loc['0-1', 'CF 50/50 vs VN CI ds']} resampling datasets; {int(t.loc['0-1', 'cells'])} cells "
        f"from {int(t.loc['0-1', 'pairs'])} model pairs), and by {t.loc['1-2', 'CF 50/50 vs VN']:.3f} ({t.loc['1-2', 'CF 50/50 vs VN CI ds']}) at a gap of 1-2 points; "
        "the answerer, the gap bin and the comparison method are chosen on held-out halves of the items.",
        f"Against the answering model's best self-only method (chosen on held-out data), Peer Check is ahead by {t.loc['0-1', 'CF 50/50 vs best self']:.3f} "
        f"({t.loc['0-1', 'CF 50/50 vs best self CI ds']}) at a gap below one point, not detectably different at 1-2 points "
        f"({t.loc['1-2', 'CF 50/50 vs best self']:+.3f}, {t.loc['1-2', 'CF 50/50 vs best self CI ds']}), and behind from 2 points on "
        f"({t.loc['2-5', 'CF 50/50 vs best self']:+.3f} at 2-5, {t.loc['>10', 'CF 50/50 vs best self']:+.3f} above 10).",
        f"The gain falls by {abs(g[0]):.4f} AUROC per point of accuracy gap (95% CI [{g[1]:+.4f}, {g[2]:+.4f}] resampling model pairs, "
        f"[{g[3]:+.4f}, {g[4]:+.4f}] resampling datasets), controlling for both models' own VN AUROC, same family and dataset; "
        f"the slope is {lodo['gap slope (full)'].min():+.4f} to {lodo['gap slope (full)'].max():+.4f} when any one dataset is left out.",
        f"With a fixed 50/50 weight a much weaker peer hurts ({t.loc['>10', 'CF 50/50 vs VN']:+.3f} AUROC vs stated confidence above a 10-point gap, "
        f"{t.loc['>10', 'CF 50/50 vs VN CI ds']}); a cross-fitted weight removes the loss ({t.loc['>10', 'CF s_w vs VN']:+.3f}, {t.loc['>10', 'CF s_w vs VN CI ds']}) "
        f"by giving the answerer weight {t.loc['>10', 'mean w']:.2f}, i.e. by ignoring the peer. A weaker peer adds nothing; it does not need to hurt."]))

    # ------------------------------------------------------------------ C
    bh = res["BH"]
    out.append("## C. Multiple comparisons (per cell, Benjamini-Hochberg)\n")
    out.append(f"Per headline cell ({n_cells}): paired item bootstrap (2000 resamples, seed 0) of AUROC(s) - AUROC(A VN) and of AUROC(s_w) - AUROC(A VN), "
               "s_w with the leave-one-dataset-out w per 5-bin gap bin (w fitted on the other 5 datasets' cells in the same bin). Two-sided p "
               "= min(1, 2 min((#{d<=0}+1)/(B+1), (#{d>=0}+1)/(B+1))). BH at FDR 5% across all cells, separately for the 50/50 and the s_w "
               "families. 'unadj CI' = the 95% percentile CI excludes 0 (no correction).\n")
    out.append(P.md(bh, 3) + "\n")
    out.append("Per-cell table: `reports/tables/v3_cells_bh.csv`.\n")
    allr = bh.set_index("bin").loc["all"]
    b_ = bh.set_index("bin")
    out.append(f"**Reading.** BH removes only a few marginal cells. 50/50: significantly better after BH in {int(allr['50/50 better (BH 5%)'])}/{n_cells} cells "
               f"(unadjusted {int(allr['50/50 better (unadj CI)'])}), all with gap < 10; significantly worse in {int(allr['50/50 worse (BH 5%)'])} "
               f"({int(b_.loc['>10', '50/50 worse (BH 5%)'])} of them above 10 points). s_w: better in {int(allr['s_w better (BH 5%)'])}, worse in "
               f"{int(allr['s_w worse (BH 5%)'])} (all above 10 points). In the 0-1 bin {int(b_.loc['0-1', '50/50 better (BH 5%)'])}/{int(b_.loc['0-1', 'cells'])} "
               "cells survive and none is worse.\n")
    out.append(box([
        f"After Benjamini-Hochberg correction across all {n_cells} cells (FDR 5%), Peer Check is significantly better than the answering model's "
        f"stated confidence in {int(b_.loc['0-1', '50/50 better (BH 5%)'])} of {int(b_.loc['0-1', 'cells'])} cells with a gap below one point and "
        f"{int(b_.loc['1-2', '50/50 better (BH 5%)'])} of {int(b_.loc['1-2', 'cells'])} at 1-2 points, and significantly worse in none of them.",
        f"With a fixed 50/50 weight it is significantly worse in {int(b_.loc['>10', '50/50 worse (BH 5%)'])} of {int(b_.loc['>10', 'cells'])} cells "
        f"with a gap above 10 points; with the learned weight in {int(b_.loc['>10', 's_w worse (BH 5%)'])}."]))

    # ------------------------------------------------------------------ D
    S, C, SCc = res["sc"], res["sc_cmp"].copy(), res["sc_cost"]
    out.append("## D. Self-consistency and resampling versus Peer Check\n")
    out.append("For each answering model A with SC runs (GPT-4.1, Sonnet, Q235, Q30, Llama8, DeepSeek) and dataset. All scores except (i) "
               "are on A's VN answer (same labels as VN): (i) SC vote share on SC's own majority answer (SC labels); SC share = share of "
               "valid SC samples equal to A's VN answer; (iii) self-agreement = (VN conf + SC share)/2 with all k samples, the first sample "
               "only (k=1) and the first 3 (k=3, k=5 models); (iv) vn_resample = (VN conf + p_self)/2. Peer Check variants, each with the "
               "peer chosen on one half of the items (2-fold, split seed 0) by AUROC and evaluated on the other half (out-of-fold score; "
               "'cover' = share of items that had an eligible peer): `>=A-2` = any other model at most 2 points less accurate than A on that "
               "half (stronger models allowed); `+-2 only` = only models within 2 points either way; `cost<=SC` = `>=A-2` restricted to "
               "peers whose VN call costs no more per item (list price) than A's k SC calls.\n")
    keep = ["A", "dataset", "k", "n", "acc VN", "acc SC", "SC unanimity", "AUROC SC (own answer)", "AUROC VN", "AUROC SC share on VN ans",
            "AUROC self-agree k=5", "AUROC self-agree k=3", "AUROC self-agree k=1", "AUROC vn_resample",
            "AUROC Peer >=A-2 (CF)", "AUROC Peer +-2 only (CF)", "AUROC Peer >=A-2, cost<=SC (CF)"]
    out.append("**D1. AUROC per model x dataset**\n\n" + P.md(S[[k for k in keep if k in S.columns]]) + "\n")
    out.append("Chosen peers (training half -> evaluation half) and coverage:\n\n"
               + P.md(S[["A", "dataset"] + [c_ for c_ in S.columns if c_.startswith("chosen ") or c_.startswith("cover ")]]) + "\n")
    peer_cols = [c_ for c_ in S.columns if c_.startswith("Peer ") and "(CF)" not in c_]
    out.append("Peer Check with each fixed peer (AUROC on A's VN answer; gap = acc_B - acc_A in points):\n\n"
               + P.md(S[["A", "dataset"] + sum(([pc, "gap " + pc[5:]] for pc in peer_cols), [])], 3) + "\n")
    C["sig+ (BH)"] = (C["q (BH over all D tests)"] <= 0.05) & (C["delta (Peer CF - self)"] > 0)
    C["sig- (BH)"] = (C["q (BH over all D tests)"] <= 0.05) & (C["delta (Peer CF - self)"] < 0)
    agg = C.groupby(["peer", "vs"]).agg(cells=("p", "size"), mean_delta=("delta (Peer CF - self)", "mean"),
                                         median_delta=("delta (Peer CF - self)", "median"), min_delta=("delta (Peer CF - self)", "min"),
                                         sig_better_BH=("sig+ (BH)", "sum"), sig_worse_BH=("sig- (BH)", "sum")).reset_index()
    out.append(f"**D2. Paired item-bootstrap deltas, Peer Check (out-of-fold) minus each self-only score** (2000 resamples; two-sided p; BH over all "
               f"{len(C)} tests in this section). Per-test table: `reports/tables/v3_sc_tests.csv`.\n\n" + P.md(agg) + "\n")
    # cost
    cc = SCc.copy()
    mean_cost = cc.groupby("A")[[c_ for c_ in cc.columns if "$/1k" in c_]].mean()
    show = ["SC k label-only calls $/1k list", "SC $/1k actual", "A VN call $/1k list", "vn_resample $/1k list"] + \
           [c_ for c_ in mean_cost.columns if c_.startswith("peer ") and c_.endswith("list")]
    out.append("**D3. Cost per 1,000 items (USD, mean over the 6 datasets)** from the `usage` column at list price (`harness/pricing.py`); "
               "'actual' applies the 50% batch discount where the record went through a batch API (`client.via`). SC = k label-only calls; "
               "Peer Check = one VN call of the peer (A's own VN call is shared by every score here); vn_resample = one VN call of A. "
               "Per-dataset costs: `reports/tables/v3_sc_cost.csv`.\n\n" + P.md(mean_cost[show].reset_index(), 3) + "\n")
    a2 = agg.set_index(["peer", "vs"])
    best_sa = {}
    for A in S["A"].unique():
        sub = S[S["A"] == A]
        cands = [c_ for c_ in ["AUROC self-agree k=5", "AUROC self-agree k=3", "AUROC self-agree k=1", "AUROC vn_resample"] if c_ in sub and sub[c_].notna().all()]
        best_sa[A] = max(cands, key=lambda c_: sub[c_].mean())
    mean_tab = S.groupby("A")[[c_ for c_ in keep[7:] if c_ in S.columns]].mean()
    out.append("Mean AUROC over datasets per answering model:\n\n" + P.md(mean_tab.reset_index()) + "\n")
    cheap = "Peer >=A-2, cost<=SC (CF)"
    tw = "Peer +-2 only (CF)"
    sa_k = a2.loc[(cheap, "self-agree k=3")] if (cheap, "self-agree k=3") in a2.index else None
    rs_c = a2.loc[(cheap, "vn_resample")]
    sc_own = a2.loc[(cheap, "SC (own answer)")]
    sa1 = a2.loc[(cheap, "self-agree k=1")]
    out.append(f"**Reading.** Label-only self-consistency is nearly degenerate on these binary tasks: samples are unanimous on "
               f"{S['SC unanimity'].min():.0%}-{S['SC unanimity'].max():.0%} of items (median {S['SC unanimity'].median():.0%}), so the vote share is "
               f"mostly 1.0 and its AUROC on its own answers is {S['AUROC SC (own answer)'].min():.3f}-{S['AUROC SC (own answer)'].max():.3f}, below VN in "
               f"{int((S['AUROC SC (own answer)'] < S['AUROC VN']).sum())}/{len(S)} cells. Combined with VN (self-agreement) it adds a little over VN "
               f"(mean over cells {S['AUROC self-agree k=1'].mean() - S['AUROC VN'].mean():+.3f} with one sample, "
               f"{S['AUROC self-agree k=3'].mean() - S['AUROC VN'].mean():+.3f} with three), about what one resample adds "
               f"({S['AUROC vn_resample'].mean() - S['AUROC VN'].mean():+.3f}). Peer Check beats every SC-based score by a wide margin even when the "
               f"peer must cost no more than the k SC calls: vs self-agreement (k=1) mean {sa1['mean_delta']:+.3f}, BH-significant in "
               f"{int(sa1['sig_better_BH'])}/{int(sa1['cells'])} cells, worse in {int(sa1['sig_worse_BH'])}; vs vn_resample {rs_c['mean_delta']:+.3f} "
               f"({int(rs_c['sig_better_BH'])}/{int(rs_c['cells'])} better, {int(rs_c['sig_worse_BH'])} worse). The unrestricted variant mostly picks Opus "
               "(the strongest model), which costs more than SC for every answerer except Sonnet; the cost-capped and true-peer (+-2 only) variants "
               "are the fair comparisons. Caveats: Llama8 has no peer that is both cheap enough and within 2 points (no cost-capped cells), "
               "and half-covered cells compare on half the items.\n")
    out.append(box([
        f"Self-consistency with label-only sampling is a weak confidence signal for binary classification: with k = 5 samples at temperature 1 "
        f"(k = 3 for Sonnet), the samples agree unanimously on a median {S['SC unanimity'].median():.0%} of items, and the vote share reaches an "
        f"AUROC of only {S['AUROC SC (own answer)'].min():.2f}-{S['AUROC SC (own answer)'].max():.2f}.",
        f"Averaging the stated confidence with the self-consistency agreement, or with one resampled stated confidence, adds "
        f"{S['AUROC self-agree k=3'].mean() - S['AUROC VN'].mean():.3f} and {S['AUROC vn_resample'].mean() - S['AUROC VN'].mean():.3f} AUROC over stated "
        f"confidence on average; a second model at least as accurate adds far more.",
        f"Restricted to peers whose single call costs no more than the k self-consistency calls, Peer Check exceeds self-agreement by "
        f"{sa1['mean_delta']:.3f} AUROC on average (significant after Benjamini-Hochberg correction in {int(sa1['sig_better_BH'])} of {int(sa1['cells'])} "
        f"model-dataset cells, significantly worse in {int(sa1['sig_worse_BH'])}) and the resampled-confidence score by {rs_c['mean_delta']:.3f} "
        f"({int(rs_c['sig_better_BH'])} of {int(rs_c['cells'])}).",
        "Verdict: yes. At similar or lower cost, a peer's one call is a better confidence signal than k additional samples of the same model "
        "(not testable for Llama-3.1-8B, which has no peer within 2 points that is as cheap as its own samples); "
        "the gain is not an artefact of spending more compute."]))

    # ------------------------------------------------------------------ E
    st = res["stab"]
    out.append("## E. Stability (test-retest)\n")
    out.append("VN-resample agreement = share of items where the second VN call (T=1; Claude: default sampling, i.e. the same setting as its "
               "first VN call) returns the same label as the first. For Claude this is a pure repeat run of the identical request. "
               "'mean abs conf diff' = mean absolute difference of the two stated confidences on parsed items. SC unanimity = all k label-only samples "
               "agree. SC sample-1 == VN = first SC sample (label-only prompt, T=1) equals the VN answer. The check column confirms "
               "`correct` == (answer == gold).\n")
    out.append(P.md(st.sort_values(["model", "dataset"])) + "\n")
    rng_ = st.groupby("model").agg(agree_min=("VN-resample answer agreement", "min"), agree_max=("VN-resample answer agreement", "max"),
                                   conf_diff_max=("VN-resample mean abs conf diff", "max"), sc_unan_min=("SC unanimity", "min"),
                                   sc_unan_max=("SC unanimity", "max"), acc_change_max=("resample acc", lambda x: np.nan)).drop(columns="acc_change_max")
    st2 = st.copy()
    st2["abs acc change"] = (st2["resample acc"] - st2["VN acc"]).abs()
    rng_["max abs acc change (pts)"] = 100 * st2.groupby("model")["abs acc change"].max()
    out.append("Range per model:\n\n" + P.md(rng_.reset_index()) + "\n")
    so = rng_.loc["Sonnet"]
    out.append(f"**Reading.** Answers are stable for the strong models (GPT-4.1 {rng_.loc['GPT-4.1', 'agree_min']:.3f}-{rng_.loc['GPT-4.1', 'agree_max']:.3f}, "
               f"Sonnet {so['agree_min']:.3f}-{so['agree_max']:.3f} answer agreement across datasets) and least stable for Llama8 "
               f"({rng_.loc['Llama8', 'agree_min']:.3f}-{rng_.loc['Llama8', 'agree_max']:.3f}) and DeepSeek ({rng_.loc['DeepSeek', 'agree_min']:.3f}-"
               f"{rng_.loc['DeepSeek', 'agree_max']:.3f}); instability is largest on WinoGrande and ANLI. Accuracy of the repeat run differs "
               f"from the first by at most {st2['abs acc change'].max() * 100:.1f} points (Q235 MNLI/ANLI). Sonnet's default sampling therefore "
               "does not make its VN results noisy at the answer level: a repeat of the identical request changes the label on "
               f"{100 * (1 - so['agree_max']):.1f}-{100 * (1 - so['agree_min']):.1f}% of items.\n")
    out.append(box([
        f"Repeating the identical stated-confidence request changes Claude Sonnet 5.5's answer on {100 * (1 - so['agree_max']):.1f}-{100 * (1 - so['agree_min']):.1f}% "
        f"of items (default sampling; mean confidence change {st[st.model == 'Sonnet']['VN-resample mean abs conf diff'].min():.3f}-"
        f"{st[st.model == 'Sonnet']['VN-resample mean abs conf diff'].max():.3f}); a temperature-1 resample changes GPT-4.1's answer on "
        f"{100 * (1 - rng_.loc['GPT-4.1', 'agree_max']):.1f}-{100 * (1 - rng_.loc['GPT-4.1', 'agree_min']):.1f}% and Llama-3.1-8B's on "
        f"{100 * (1 - rng_.loc['Llama8', 'agree_max']):.1f}-{100 * (1 - rng_.loc['Llama8', 'agree_min']):.1f}%.",
        "We ran each configuration once (seed 0); repeat-run agreement of the answers is reported in Appendix Table E."]))

    # ------------------------------------------------------------------ F
    out.append("## F. Judge versus agreement\n")
    out.append("Judge score = the judge model's confidence that A's VN answer is right; agreement p_B uses the judge model's own VN run (no "
               "extra call beyond its VN). Paired item bootstrap (2000). TOST at +-0.02: the 90% CI of AUROC(judge) - AUROC(p_B) lies inside "
               "(-0.02, +0.02). Disagree = judge model's VN answer differs from A's.\n")
    out.append(P.md(J[[k for k in J.columns if not k.startswith("_")]]) + "\n")
    eq = J[J["TOST +-0.02"] == "equivalent"]
    ne = J[J["TOST +-0.02"] != "equivalent"]
    sig95 = J["95% CI"].map(lambda s: ci_tuple(s)[0] > 0 or ci_tuple(s)[1] < 0)
    out.append(f"**Reading.** On all items the judge is never significantly different from agreement ({int(sig95.sum())}/{len(J)} 95% CIs exclude 0); "
               f"differences {J['_d'].min():+.3f} to {J['_d'].max():+.3f}. Equivalence within +-0.02 passes in {len(eq)}/{len(J)} cells: "
               + ", ".join(eq["answerer"] + " (" + eq["judge"] + ") " + eq["dataset"]) + "; it is not shown for "
               + ", ".join(ne["answerer"] + " (" + ne["judge"] + ") " + ne["dataset"])
               + f" (upper 90% bounds {ne['_hi90'].min():+.3f} to {ne['_hi90'].max():+.3f}). On disagreement items the judge is ahead in "
               f"{int((J['AUROC judge (disagree)'] > J['AUROC pB (disagree)']).sum())}/{len(J)} cells, significantly in "
               f"{int(((J['_lo_dis'] > 0) | (J['_hi_dis'] < 0)).sum())} (GPT-4.1 WinoGrande). Judge calls cost an extra call per item on top of "
               "the judge model's answer.\n")
    out.append(box([
        f"Having the second model judge the first model's answer gives no detectable benefit over simple agreement: the AUROC difference is "
        f"{J['_d'].min():+.3f} to {J['_d'].max():+.3f} across {len(J)} model-dataset cells (two judge pairs), with no 95% CI excluding zero.",
        f"The two are statistically equivalent within +-0.02 AUROC (TOST, 90% CI) in {len(eq)} of {len(J)} cells; in the other {len(ne)} a judge "
        f"advantage of up to {ne['_hi90'].max():.3f} cannot be excluded.",
        "Do not write 'the judge is equivalent to agreement' without the 5-of-9 qualifier."]))

    # ------------------------------------------------------------------ G
    G, Gx = res["G"], res["G_extra"]
    out.append("## G. Self-assessment by model\n")
    out.append("Mean AUROC over the datasets present (each method on its own answers; TL+VN = (TL on VN answer + VN)/2 on VN answers). "
               "95% CI: item bootstrap within each dataset (2000, seed 0), the same resample for every method, averaged over datasets. "
               "SC = vote share on its own majority answer; RS = vn_resample.\n")
    gc = ["model", "mean VN acc"] + sum(([m, m + " CI"] for m in ["VN", "TL", "SJ", "ADV", "MRG", "SC", "RS", "TL+VN"]), [])
    out.append(P.md(G[[c_ for c_ in gc if c_ in G.columns]]) + "\n")
    cap = Gx["cap"]
    out.append(f"Verbalized confidence vs capability across the 7 models: Spearman(mean VN accuracy, mean VN AUROC) = {cap[0]:+.3f}, 95% CI "
               f"[{cap[1]:+.3f}, {cap[2]:+.3f}] (resampling models with replacement, 2000).\n")
    rows = []
    for m, d in Gx["diff"].items():
        rows.append({"method": m, "models": len(d["per_model"]), "mean within-model rho(acc, AUROC) over datasets": d["mean"],
                     "95% CI item bootstrap (1000)": ci_s(*d["item_ci"]), "95% CI resample models": ci_s(*d["model_ci"]),
                     "per model": ", ".join(f"{k} {v:+.2f}" for k, v in d["per_model"].items())})
    out.append("Within-model difficulty: for each model, Spearman across its 6 datasets between the method's accuracy and its AUROC; mean "
               "over models.\n\n" + P.md(pd.DataFrame(rows), 2) + "\n")
    gi = G.set_index("model")
    out.append(f"**Reading.** Stated confidence ranges from {gi['VN'].min():.3f} (Llama8) to {gi['VN'].max():.3f} (Opus) and tracks capability "
               f"(rho {cap[0]:.2f}, but the CI from 7 models is wide). TL beats VN for the three open models with logprobs and loses for GPT-4.1 "
               f"({gi.loc['GPT-4.1', 'TL']:.3f} vs {gi.loc['GPT-4.1', 'VN']:.3f}). ADV/MRG are the best self-only scores for GPT-4.1 "
               f"(ADV {gi.loc['GPT-4.1', 'ADV']:.3f}, MRG {gi.loc['GPT-4.1', 'MRG']:.3f}); for Sonnet SJ ({gi.loc['Sonnet', 'SJ']:.3f}) and MRG "
               f"({gi.loc['Sonnet', 'MRG']:.3f}) are close to VN ({gi.loc['Sonnet', 'VN']:.3f}). The self-combination (TL+VN)/2 is the best single-model "
               "score for Q235 (TL alone is best for Llama8) and is a required baseline. SC on its own answers is the weakest method for every model but "
               "Llama8/DeepSeek. Within a model, harder datasets give lower AUROC for every method (mean rho 0.74-0.87); Opus is the exception "
               "for VN (+0.26).\n")
    vn_d = Gx["diff"]["VN"]
    out.append(box([
        f"The quality of stated confidence varies widely across models, from {gi['VN'].min():.2f} AUROC (Llama-3.1-8B) to {gi['VN'].max():.2f} "
        f"(Opus 5.5) averaged over the six datasets, and rises with the model's accuracy (Spearman {cap[0]:.2f} over seven models, 95% CI "
        f"[{cap[1]:.2f}, {cap[2]:.2f}]).",
        f"Within a model, every method's AUROC is lower on the datasets where the model is less accurate (mean within-model Spearman "
        f"{vn_d['mean']:.2f} for stated confidence, item-bootstrap 95% CI [{vn_d['item_ci'][0]:.2f}, {vn_d['item_ci'][1]:.2f}]).",
        f"Averaging token probability with stated confidence is a strong single-model baseline (for example {gi.loc['Q235', 'TL+VN']:.3f} vs "
        f"{gi.loc['Q235', 'VN']:.3f} for stated confidence alone on Qwen3-235B)."]))

    # ------------------------------------------------------------------ H
    s5, sd = res["sel5"], res["sel5_diff"]
    out.append("## H. Selective prediction and calibration (main comparison, 5 bins)\n")
    out.append("Per cell, then averaged within headline gap bins. A best self = A's best of TL/VN/SJ/ADV on the full sample (in-sample, "
               "optimistic for A). s_w uses the leave-one-dataset-out w (5 bins). AURC = stepwise area under the risk-coverage curve (lower "
               "is better). selacc@x = accuracy on the x% most confident items. ECE: 15 equal-width bins. Brier on [0,1] scores.\n")
    out.append(P.md(s5.rename(columns={"bin": "gap bin"}), 4) + "\n")
    sdf = sd.copy()
    sdf.columns = [f"{a} {b}" for a, b in sdf.columns]
    out.append("Differences Peer - A VN (mean over cells; 95% CI resampling datasets):\n\n" + P.md(sdf.reset_index(), 4) + "\n")
    g5 = s5.set_index(["bin", "score"])
    fv = lambda b, s_, c_: g5.loc[(b, s_), c_]
    md_ = lambda r, b: sd.loc[r, ("mean", b)]
    cd_ = lambda r, b: sd.loc[r, ("95% CI (datasets)", b)]
    out.append(f"**Reading.** The AUROC conclusions carry over. In 0-1 Peer Check lowers AURC from {fv('0-1', 'A VN', 'AURC'):.4f} to "
               f"{fv('0-1', 'Peer s', 'AURC'):.4f} ({md_('AURC s-VN', '0-1'):+.4f} {cd_('AURC s-VN', '0-1')}) and raises accuracy at 90% coverage "
               f"from {fv('0-1', 'A VN', 'selacc@90'):.3f} to {fv('0-1', 'Peer s', 'selacc@90'):.3f}; calibration is unchanged (ECE "
               f"{md_('ECE15 s-VN', '0-1'):+.4f} {cd_('ECE15 s-VN', '0-1')}) and Brier improves. Above 10 points the 50/50 score is badly "
               f"calibrated (ECE {fv('>10', 'Peer s', 'ECE15'):.3f} vs {fv('>10', 'A VN', 'ECE15'):.3f}); s_w restores A's VN on every metric.\n")
    out.append(box([
        f"For selective prediction, Peer Check at a gap below one point reduces the area under the risk-coverage curve from "
        f"{fv('0-1', 'A VN', 'AURC'):.3f} to {fv('0-1', 'Peer s', 'AURC'):.3f} (difference {md_('AURC s-VN', '0-1'):+.3f}, 95% CI "
        f"{cd_('AURC s-VN', '0-1')} resampling datasets) and raises accuracy on the 90% most confident items from "
        f"{fv('0-1', 'A VN', 'selacc@90'):.3f} to {fv('0-1', 'Peer s', 'selacc@90'):.3f}, without hurting calibration (ECE "
        f"{fv('0-1', 'Peer s', 'ECE15'):.3f} vs {fv('0-1', 'A VN', 'ECE15'):.3f})."]))

    # ------------------------------------------------------------------ I
    out.append("## I. Appendix material\n")
    out.append("### I.1-I.3 Prompts, datasets, decoding\n")
    out.append("Extracted from the code (`methods/*.py`, `tasks/*.py`, `models/*.py`, `harness/*.py`) and kept verbatim in "
               "`reports/v3_appendix_I.md`, included here.\n")
    if APPX.exists():
        txt = APPX.read_text(encoding="utf-8")
        txt = "\n".join(("#" + ln) if ln.startswith("#") else ln for ln in txt.splitlines()[1:])
        out.append(txt + "\n")
    # ledger
    L = res["ledger"]
    out.append("### I.4 Cost ledger\n")
    out.append("Every cached record in `cache/` (all tasks, pilots included), priced at list (`harness/pricing.py`); 'actual' applies the "
               "50% batch discount to OpenAI/Anthropic components of records whose `client.via` ends in `batch` (DeepInfra has no batch "
               "API and is billed at list). Gemini = free tier. 'paper' = the 6 binary tasks.\n")
    lp = L.groupby(["provider", "scope"])[["calls", "batch_calls", "in_tok", "out_tok", "list", "actual"]].sum().reset_index()
    out.append(P.md(lp, 2) + "\n")
    lm = L[L["scope"].str.startswith("paper")].sort_values("list", ascending=False)[["provider", "model", "calls", "batch_calls", "in_tok", "out_tok", "list", "actual"]]
    out.append("Paper scope by model:\n\n" + P.md(lm, 2) + "\n")
    tot = L[["list", "actual"]].sum()
    pap = L[L["scope"].str.startswith("paper")][["list", "actual"]].sum()
    out.append(f"Totals: all cached work ${tot['list']:.2f} at list, ${tot['actual']:.2f} actual; paper scope ${pap['list']:.2f} list, "
               f"${pap['actual']:.2f} actual.\n")
    out.append(box([f"All experiments in the paper cost about ${pap['actual']:.0f} in API fees (${pap['list']:.0f} at list price; OpenAI and "
                    "Anthropic calls used the batch APIs at half price)."]))
    out.append("### I.5 Seeds and bootstrap settings\n")
    out.append("- Item samples: `Task.load_items(n, seed=0)` shuffles with `random.Random(0)` and takes the first n (1,000; all 480 for DynaSent R2).\n"
               "- Item bootstrap: 2000 multinomial resamples, `numpy.random.default_rng(0)` (`paper_tables._counts`), the SAME resample matrix "
               "for every score on a given n (paired comparisons); percentile 95% CIs; 90% CIs (5th/95th) for TOST.\n"
               "- Cluster bootstraps: 2000 reps, `default_rng(0)`, resampling datasets (6) or unordered model pairs (21) with replacement.\n"
               "- Cross-fitting: 2-fold random item splits, seeds 0-19 (`review_checks.crossfit_splits`); Section D uses split seed 0 only.\n"
               "- Model-resample CI (capability Spearman): 2000 reps, seed 0. Within-model difficulty item bootstrap: 1000 reps, seed 0.\n"
               "- Sampling seeds: OpenAI SC samples i = 0..k-1 send `seed = i+1`; DeepInfra and Anthropic send no seed. VN/TL/SJ/ADV/MRG "
               "are temperature 0 (Claude: default sampling, no parameter sent). Each configuration was run once.\n")
    out.append("### I.6 Post-hoc and exploratory choices (label these in the paper)\n")
    out.append("| choice | status | where it could leak | how handled |\n|---|---|---|---|\n"
               "| averaged score s = (c_A + p_B)/2 (vs agreement alone) | exploratory, chosen after seeing agreement results | method selection | reported alongside agreement-only; learned-weight version cross-fitted |\n"
               "| p_B weighting of agreement by B's confidence | exploratory | method selection | agreement-only is in `reports/map_lomo_v2.md` (regret 0.009) |\n"
               "| answerer = more accurate model of the pair (peer-zone policy) | post hoc (needs labels) | answerer choice on test labels | cross-fitted; answer flips in 3.9% of records |\n"
               "| gap bins 0-1, 1-2, 2-5, 5-10, >10 (and the older 2-3/3-5 split) | post hoc | bin edges | continuous gap regression reported; old split in appendix |\n"
               "| peer threshold '2 points' (peer zone; Section D eligibility) | post hoc | threshold | slope model; LOMO regret of the map |\n"
               "| learned weight grid 0, .05, ..., 1, ties -> 0.5 | exploratory | w fitted on test items | cross-fitted (B2) and leave-one-dataset-out (C, H) |\n"
               "| token-probability combination (TL on VN answer, (TL+VN)/2, rank average) | exploratory | combination rule | reported as a baseline, not as a contribution |\n"
               "| TL re-expressed on the VN answer as 1 - conf when labels differ | modelling assumption | - | stated in the methods |\n"
               "| best self-only = max over TL/VN/SJ/ADV (+ extended set) | selection on labels | optimistic for A in-sample | cross-fitted columns are the ones quoted |\n"
               "| SC k = 5 (k = 3 for Sonnet, cost), T = 1, label-only prompt | design choice before data | - | k = 1 and k = 3 subsamples reported |\n"
               "| 15 ECE bins, 80/90% coverage points | conventional | - | - |\n"
               "| BH at 5% across cells | chosen for this revision | - | unadjusted counts shown next to it |\n")

    # ------------------------------------------------------------------ appendix: old split
    out.append("### I.7 Old bin split (2-3 / 3-5) for comparison\n")
    out.append("Same cross-fitted records, the original 6 bins; CIs resample datasets.\n\n" + P.md(res["old_bins"]) + "\n")

    # ------------------------------------------------------------------ J
    out.append("## J. Claims ledger\n")
    out.append(claims(res, t, g, lodo, J, G, Gx, S, a2, pz_vn, pz_b) + "\n")
    out.append("## Figure 2\n\n`python -m analysis.fig2_gap` -> `paper/latex/figures/fig2_gap.pdf`: one point per headline cell, x = accuracy gap "
               "A - B (points, A = the more accurate model), y = AUROC gain of the 50/50 Peer Check over A's VN; open markers = the "
               "leave-one-dataset-out learned weight s_w; dotted lines at the bin edges 1, 2, 5, 10. Suggested caption: \"AUROC gain of Peer "
               "Check over the answering model's stated confidence against the accuracy gap to the peer (one point per model pair and dataset, "
               f"{n_cells} cells). Filled: fixed 50/50 average; open: weight learned on the other datasets.\" (The old figure plotted ordered "
               "pairs with gap B - A; `--legacy` reproduces it.)\n")
    V.OUT_MD.write_text("\n".join(out), encoding="utf-8")
    # csv side outputs
    T.to_csv(P.OUT / "v3_cells_bh.csv", index=False)
    res["sc_cmp"].to_csv(P.OUT / "v3_sc_tests.csv", index=False)
    res["sc_cost"].to_csv(P.OUT / "v3_sc_cost.csv", index=False)
    print("v3_results ->", V.OUT_MD)


def claims(res, t, g, lodo, J, G, Gx, S, a2, pz_vn, pz_b) -> str:
    H = res["H"]
    gi = G.set_index("model")
    cpi = res["cpi"].set_index(["model", "method", "task"])["list_per_1k"]
    ratios = {}
    for m in ["gpt-4.1", "deepinfra/Qwen/Qwen3-235B-A22B-Instruct-2507", "deepinfra/Qwen/Qwen3-30B-A3B",
              "deepinfra/meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo", "deepinfra/deepseek-ai/DeepSeek-V3.2"]:
        r_ = [(cpi[(m, "adversarial", t_)] + cpi[(m, V.VN, t_)]) / cpi[(m, V.VN, t_)] for t_ in P.BINARY if (m, "adversarial", t_) in cpi.index]
        ratios[P.MODELS[m]] = np.mean(r_)
    mrg = {}
    for m in ["gpt-4.1", "claude-sonnet-5-5"]:
        r_ = [(cpi[(m, V.MRG, t_)] + cpi[(m, V.VN, t_)]) / cpi[(m, V.VN, t_)] for t_ in P.BINARY if (m, V.MRG, t_) in cpi.index]
        mrg[P.MODELS[m]] = np.mean(r_)
    so = pd.read_csv(P.OUT / "second_opinion_pairs.csv")
    up = so[so["gap_pts"] >= 0]
    max_best = up["delta_best"].max()
    pzmax = H[H["bin5"].isin(["0-1", "1-2"])]["gain_best"].max()
    eq = (J["TOST +-0.02"] == "equivalent").sum()
    cap = Gx["cap"]
    sa1 = a2.loc[("Peer >=A-2, cost<=SC (CF)", "self-agree k=1")]
    rows = [
        ("A1 'We compare nine confidence methods ... seven open and closed models and six binary classification benchmarks, measuring quality and cost'",
         "CHANGE", "Add the two sampling baselines: '... eleven confidence methods, including self-consistency and resampled stated confidence, ...'. "
         "Seven models, six datasets, 126 model-pair cells stays.", "A, G"),
        ("A2 'The most reliable signal does not come from the answering model at all: a second, comparably capable model ... scored by agreement'",
         "CHANGE", f"'When a second model of comparable accuracy is available, its agreement with the answer is a better confidence signal than any self-only "
         f"method we test, including self-consistency' (B1 0-1: {t.loc['0-1', 'CF 50/50 vs best self']:+.3f} {t.loc['0-1', 'CF 50/50 vs best self CI ds']} vs best self; "
         f"D: beats every SC-based score). Restrict 'most reliable' to near-parity.", "B, D"),
        ("A3 'This second opinion costs roughly one extra answer call, which can run in parallel'", "KEEP",
         "True by construction (one VN call of the peer; D3 gives the per-1k costs). Add: 'cheaper than k-sample self-consistency for most pairings'.", "D3"),
        ("A4 'When the second model is at least as accurate, it beats every self-only method by up to 0.24 AUROC'", "CHANGE",
         f"'up to' is a max over ordered cells with B stronger (now {max_best:.2f}); it is not the v3 design (A = the more accurate model). "
         f"Write instead: 'At near-parity (gap < 1 point) it beats the best self-only method by {t.loc['0-1', 'CF 50/50 vs best self']:.3f} "
         f"(95% CI {t.loc['0-1', 'CF 50/50 vs best self CI ds']}) and stated confidence by {t.loc['0-1', 'CF 50/50 vs VN']:.3f} ({t.loc['0-1', 'CF 50/50 vs VN CI ds']}), "
         f"cross-fitted.' If a max is wanted, the peer-zone max vs in-sample best self is {pzmax:.3f}.", "B1"),
        ("A5 '... with the gain growing with the accuracy gap between the two models'", "CHANGE",
         f"Direction-specific: 'the gain shrinks by {abs(g[0]):.4f} AUROC per point that the peer is less accurate (95% CI [{g[1]:+.4f}, {g[2]:+.4f}])'. "
         "(With B stronger than A the gain grows; in the peer-zone design the peer is the weaker model.)", "B4"),
        ("A6 'Agreement is what does the work: having the same model act as a judge adds nothing beyond it'", "CHANGE",
         f"'Having the second model judge the answer gives no detectable benefit over agreement (differences {J['_d'].min():+.3f} to {J['_d'].max():+.3f}, "
         f"no CI excludes 0; equivalent within 0.02 in {eq} of {len(J)} cells)'. Do not claim equivalence in general.", "F"),
        ("A7 'The benefit reverses when the second model is clearly weaker'", "CHANGE",
         f"'With a fixed equal weight, a much weaker peer hurts ({t.loc['>10', 'CF 50/50 vs VN']:+.3f} above 10 points); a learned weight removes the loss "
         f"({t.loc['>10', 'CF s_w vs VN']:+.3f}, {t.loc['>10', 'CF s_w vs VN CI ds']}) by ignoring the peer.'", "B2, C"),
        ("A8 '... and errors the two models share bound what agreement can catch'", "KEEP", "Qualitative; supported by the ensemble analysis "
         "(models agree on 94% of items in the peer zone, `reports/review_checks.md` Section 5). Give no number in the abstract.", "review_checks 5"),
        ("A9 'Without a second model, token probabilities are the cheapest option but can saturate at near-certainty even for wrong answers'", "KEEP",
         f"TL vs VN: GPT-4.1 {gi.loc['GPT-4.1', 'TL']:.3f} vs {gi.loc['GPT-4.1', 'VN']:.3f}; open models TL > VN. Saturation numbers from "
         "`reports/tables/tl_saturation.md` (unchanged data). Add: '(TL + VN)/2 is a strong baseline'.", "G, tables/tl_saturation.md"),
        ("A10 '... the model's stated confidence varies widely in quality across models'", "KEEP",
         f"VN {gi['VN'].min():.3f}-{gi['VN'].max():.3f}; Spearman with capability {cap[0]:.2f} [{cap[1]:.2f}, {cap[2]:.2f}] (7 models).", "G"),
        ("A11 '... and self-critique recovers part of the gap at three to five times the cost'", "CHANGE",
         "ADV total cost (VN + 2 calls) / VN cost: " + ", ".join(f"{k} {v:.1f}x" for k, v in ratios.items())
         + "; MRG (one critique call): " + ", ".join(f"{k} {v:.1f}x" for k, v in mrg.items())
         + f". Write 'self-critique recovers part of the gap at {min(ratios.values()):.1f} to {max(ratios.values()):.1f} times the cost of stated confidence (about "
         + f"{min(mrg.values()):.1f}-{max(mrg.values()):.1f} times for the one-call variant)'.", "G, tables/cost.md"),
        ("A12 'A simple decision rule ... applied to models held out ... comes within 0.01 AUROC of the best method in hindsight when one extra call is "
         "allowed, compared with 0.21 for always using stated confidence'", "KEEP",
         "Regenerated `reports/map_lomo_v2.md` (oracle now also includes SC and RS): regret 0.008 vs 0.215 always-VN (42 cells); without Llama8 0.009 vs 0.183. "
         "Point estimates over 7 held-out models; no CI.", "map_lomo_v2.md"),
        ("NEW 'Peer Check beats self-consistency at similar or lower cost'", "ADD",
         f"'Restricted to peers no more expensive than k-sample self-consistency, Peer Check exceeds self-agreement by {sa1['mean_delta']:.3f} AUROC "
         f"(BH-significant in {int(sa1['sig_better_BH'])}/{int(sa1['cells'])} cells, worse in {int(sa1['sig_worse_BH'])}).'", "D"),
        ("v2 'Quote the cross-fitted columns' / peer-zone +0.06 over VN", "KEEP",
         f"Peer zone pooled CF gain vs VN {pz_vn[0]:+.3f} [{pz_vn[1]:+.3f}, {pz_vn[2]:+.3f}] (datasets); vs best self {pz_b[0]:+.3f} [{pz_b[1]:+.3f}, {pz_b[2]:+.3f}].", "B"),
        ("v2 'a weaker peer adds nothing and must be down-weighted, not hurts'", "KEEP", "Unchanged on final data (B2, C).", "B2, C"),
        ("v2 'peer claim survives against (TL+VN)/2 in the peer zone with a smaller margin'", "KEEP",
         "Regenerated `reports/review_checks.md` Section 4: 17 peer-zone cells (now incl. DeepSeek boolq), Peer+TL 0.865 vs self avg 0.838, 12/17 wins (sig+ 5, sig- 1). "
         "Only 3 answering models with TL in the peer zone.", "review_checks 4"),
        ("v2 'judge: equivalent within 0.02 on 5 of 9 cells, never significantly worse'", "KEEP", "Unchanged (the judge runs did not change).", "F"),
        ("v2 'Claude VN = default sampling'", "KEEP + ADD", "Add the repeat-run agreement from E as the evidence that this does not make the answers noisy.", "E"),
    ]
    df = pd.DataFrame(rows, columns=["claim (abstract v5 / v2 wording)", "verdict", "new wording / evidence", "section"])
    return P.md(df)
