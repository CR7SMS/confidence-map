# Draft v3: final consolidated results (single source of every number)

Reproduce: `python -m analysis.v3_results` (code: `analysis/v3_results.py`, `analysis/v3_render.py`, building on `analysis/review_checks.py` and `analysis/paper_tables.py`; tests: `tests/test_v3_results.py`, `tests/test_review_checks.py`). No API calls; reads `results/predictions.parquet` and `cache/` only. Run rule: run_id matches `__n(?:1000|480)_seed0$`, latest timestamp per (task, method, model), item_id deduped and cast to str; self_consistency restricted to prompt versions `v1_n5_t1` (k=5) / `v1_n3_t1` (k=3, Sonnet). Peer Check s = (c_A + p_B)/2 with p_B = c_B if B's VN answer equals A's else 1 - c_B; s_w = w c_A + (1-w) p_B. Peer-zone policy: in each unordered model pair x dataset cell the more accurate model (VN accuracy on all its items) answers (A); gap = acc_A - acc_B in points. Self-only methods are scored on A's VN answer, so every AUROC in a cell uses the same labels. Cells share items and models: cell counts overstate independent evidence, so CIs resample clusters (datasets or unordered model pairs). 'CF' = 2-fold cross-fitting, 20 item splits: answerer, bin, best self-only method and w are chosen on one half and evaluated on the other (see `reports/review_checks.md` Section 1).

Everything below is regenerated from the final data: 126 cells from 21 unordered model pairs over 6 datasets (DeepSeek-V3.2 now on all 6). `reports/review_checks.md` has also been regenerated on the final data (old 6-bin layout).

## A. Coverage (model x method x dataset)

Entries = items with a confidence (scored items) in the selected run; blank = cell not run. VN = verbalized numeric, TL = token logprobs, SJ = self-judge, ADV = adversarial self-critique (2 extra calls), MRG = merged one-call devil's-advocate, SC = self-consistency (k label-only samples at T=1, majority vote, vote share), RS = vn_resample (one extra VN call at T=1; Claude default sampling), JBY-Son = Sonnet 5.5 judging GPT-4.1's answers, JBY-Opus = Opus 5.5 judging Sonnet's answers.

| model | method | sst2 | dynasent_r2 | mnli | anli | boolq | winogrande | datasets |
|---|---|---|---|---|---|---|---|---|
| GPT-4.1 | VN | 1000 | 480 | 1000 | 1000 | 1000 | 1000 | 6 |
| GPT-4.1 | TL | 1000 | 480 | 1000 | 1000 | 1000 | 1000 | 6 |
| GPT-4.1 | SJ | 1000 | 480 | 1000 | 1000 | 1000 | 1000 | 6 |
| GPT-4.1 | ADV | 1000 | 480 | 1000 | 1000 | 1000 | 1000 | 6 |
| GPT-4.1 | MRG | 1000 | 480 | 1000 | 1000 | 1000 | 1000 | 6 |
| GPT-4.1 | SC (k=5) | 1000 | 480 | 1000 | 1000 | 1000 | 1000 | 6 |
| GPT-4.1 | RS | 1000 | 480 | 1000 | 1000 | 1000 | 1000 | 6 |
| GPT-4.1 | JBY-Son | 1000 | 480 | 1000 | 1000 | 999 | 1000 | 6 |
| Sonnet | VN | 1000 | 480 | 1000 | 1000 | 1000 | 1000 | 6 |
| Sonnet | SJ | 1000 | 480 | 1000 | 1000 | 999 | 1000 | 6 |
| Sonnet | MRG | 1000 | 480 | 1000 | 1000 | 1000 | 1000 | 6 |
| Sonnet | SC (k=3) | 1000 | 480 | 1000 | 1000 | 1000 | 1000 | 6 |
| Sonnet | RS | 1000 | 480 | 1000 | 1000 | 1000 | 1000 | 6 |
| Sonnet | JBY-Opus |  |  |  | 1000 | 1000 | 1000 | 3 |
| Opus | VN | 1000 | 480 | 1000 | 1000 | 1000 | 1000 | 6 |
| Q235 | VN | 1000 | 480 | 995 | 995 | 1000 | 1000 | 6 |
| Q235 | TL | 1000 | 480 | 1000 | 1000 | 1000 | 1000 | 6 |
| Q235 | SJ | 1000 | 480 | 999 | 1000 | 1000 | 1000 | 6 |
| Q235 | ADV | 1000 | 480 | 1000 | 999 | 1000 | 1000 | 6 |
| Q235 | SC (k=5) | 1000 | 480 | 1000 | 1000 | 1000 | 1000 | 6 |
| Q235 | RS | 1000 | 480 | 995 | 995 | 1000 | 1000 | 6 |
| Q30 | VN | 1000 | 480 | 1000 | 1000 | 1000 | 1000 | 6 |
| Q30 | TL | 1000 | 480 | 1000 | 1000 | 1000 | 1000 | 6 |
| Q30 | SJ | 997 | 471 | 989 | 965 | 989 | 967 | 6 |
| Q30 | ADV | 1000 | 480 | 1000 | 1000 | 1000 | 1000 | 6 |
| Q30 | SC (k=5) | 1000 | 480 | 1000 | 1000 | 1000 | 1000 | 6 |
| Q30 | RS | 1000 | 480 | 1000 | 1000 | 1000 | 1000 | 6 |
| Llama8 | VN | 1000 | 480 | 1000 | 1000 | 1000 | 1000 | 6 |
| Llama8 | TL | 1000 | 480 | 1000 | 1000 | 1000 | 1000 | 6 |
| Llama8 | SJ | 1000 | 480 | 1000 | 1000 | 1000 | 1000 | 6 |
| Llama8 | ADV | 1000 | 480 | 1000 | 1000 | 1000 | 1000 | 6 |
| Llama8 | SC (k=5) | 1000 | 480 | 1000 | 1000 | 1000 | 1000 | 6 |
| Llama8 | RS | 1000 | 480 | 1000 | 1000 | 999 | 1000 | 6 |
| DeepSeek | VN | 1000 | 480 | 1000 | 1000 | 1000 | 1000 | 6 |
| DeepSeek | SJ | 1000 | 480 | 1000 | 1000 | 1000 | 1000 | 6 |
| DeepSeek | ADV | 1000 | 480 | 1000 | 1000 | 1000 | 1000 | 6 |
| DeepSeek | SC (k=5) | 1000 | 480 | 1000 | 1000 | 1000 | 1000 | 6 |
| DeepSeek | RS | 1000 | 479 | 999 | 1000 | 1000 | 1000 | 6 |

**Reading.** VN exists for all 7 models on all 6 datasets (126 pair cells). TL only for models with logprobs (GPT-4.1, Q235, Q30, Llama8); ADV for the 5 non-Claude models; MRG for GPT-4.1 and Sonnet; SC and RS for every model except Opus; Opus is VN-only (plus judge). Q30's SJ has 3-3.5% unparsable replies; a handful of Q235/DeepSeek/Llama8 VN or RS items are unscored (<=5 per cell).

> **SENTENCES FOR THE PAPER**
>
> Seven models (GPT-4.1, Claude Sonnet 5.5, Claude Opus 5.5, Qwen3-235B-A22B-Instruct, Qwen3-30B-A3B, Llama-3.1-8B-Instruct-Turbo, DeepSeek-V3.2) each answer the same 5,480 items (1,000 per dataset; 480 for DynaSent R2) with verbalized confidence; the other methods are run where the API allows them (Table A).
>
> Opus 5.5 is used only as an answerer with verbalized confidence and as a judge; it has no self-consistency or resampling runs.

## B. Main result: the peer-zone policy on the final data

Gap bins in points (A - B). 'headline' = full-sample, in-sample answerer and bin (mean over cells; CI resamples the 6 datasets). 'CF' columns are cross-fitted (records = cell x split x fold, binned by the training-half gap; cell-eq = records / 40). best self = A's best of TL/VN/SJ/ADV chosen on the training half (on A's VN answer). 'best self+' adds MRG, the SC vote share on A's VN answer, self-agreement (VN + SC share)/2 and vn_resample to the candidate set. s_w: w from the grid 0, .05, ..., 1 fitted on the training half. CIs: 95% percentile, 2000 cluster resamples of datasets (ds, 6 clusters) or unordered model pairs (21 clusters).

**B1. Fixed 50/50 Peer Check**

| bin | cells | pairs | datasets | headline gain vs VN | headline CI (ds) | cell-eq | CF 50/50 vs VN | CF 50/50 vs VN CI ds | CF 50/50 vs VN CI pairs | CF 50/50 vs best self | CF 50/50 vs best self CI ds | CF 50/50 vs best self CI pairs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0-1 | 22 | 12 | 5 | 0.072 | [+0.030, +0.135] | 19.175 | 0.062 | [+0.034, +0.114] | [+0.043, +0.085] | 0.020 | [+0.006, +0.026] | [+0.009, +0.028] |
| 1-2 | 13 | 11 | 4 | 0.044 | [+0.025, +0.070] | 16.050 | 0.050 | [+0.027, +0.081] | [+0.031, +0.068] | 0.007 | [-0.009, +0.018] | [-0.001, +0.015] |
| 2-5 | 34 | 21 | 6 | 0.018 | [+0.010, +0.034] | 32.750 | 0.027 | [+0.019, +0.041] | [+0.012, +0.045] | -0.009 | [-0.028, +0.005] | [-0.019, -0.002] |
| 5-10 | 25 | 16 | 4 | 0.008 | [-0.010, +0.029] | 24.450 | 0.007 | [-0.012, +0.023] | [-0.006, +0.019] | -0.060 | [-0.068, -0.051] | [-0.076, -0.042] |
| >10 | 32 | 16 | 5 | -0.053 | [-0.078, -0.003] | 33.575 | -0.047 | [-0.070, -0.001] | [-0.063, -0.029] | -0.118 | [-0.143, -0.051] | [-0.148, -0.090] |

**B2. Cross-fitted learned weight s_w**

| bin | mean w | CF s_w vs VN | CF s_w vs VN CI ds | CF s_w vs VN CI pairs | CF s_w vs best self | CF s_w vs best self CI ds | CF s_w vs best self CI pairs |
|---|---|---|---|---|---|---|---|
| 0-1 | 0.495 | 0.064 | [+0.031, +0.122] | [+0.045, +0.087] | 0.021 | [+0.008, +0.028] | [+0.011, +0.028] |
| 1-2 | 0.578 | 0.052 | [+0.025, +0.089] | [+0.032, +0.071] | 0.009 | [-0.010, +0.019] | [-0.000, +0.018] |
| 2-5 | 0.709 | 0.028 | [+0.017, +0.046] | [+0.015, +0.045] | -0.008 | [-0.027, +0.006] | [-0.018, -0.000] |
| 5-10 | 0.833 | 0.017 | [+0.001, +0.030] | [+0.007, +0.029] | -0.050 | [-0.060, -0.040] | [-0.070, -0.027] |
| >10 | 0.915 | 0.008 | [-0.000, +0.029] | [+0.003, +0.014] | -0.063 | [-0.075, -0.025] | [-0.102, -0.027] |

**B3. Against the extended self-only set (best self+)**

| bin | CF 50/50 vs best self+ | CF 50/50 vs best self+ CI ds | CF s_w vs best self+ | CF s_w vs best self+ CI ds |
|---|---|---|---|---|
| 0-1 | 0.019 | [+0.006, +0.024] | 0.020 | [+0.010, +0.026] |
| 1-2 | 0.005 | [-0.008, +0.013] | 0.007 | [-0.010, +0.017] |
| 2-5 | -0.010 | [-0.028, +0.003] | -0.009 | [-0.027, +0.006] |
| 5-10 | -0.060 | [-0.067, -0.051] | -0.050 | [-0.059, -0.041] |
| >10 | -0.120 | [-0.146, -0.052] | -0.065 | [-0.077, -0.025] |

Training-half best self picks: TL/VN/SJ/ADV set: VN 32%, ADV 30%, SJ 27%, TL 11%; extended set: VN 26%, ADV 23%, SJ 19%, SA 12%, TL 9%, RS 7%, MRG 5%, SCshare 0%.

Peer zone pooled (gap < 2; 35 cells, 15 pairs; 1409 CF records): CF gain vs A's VN +0.057 [+0.032, +0.098] (datasets) / [+0.038, +0.076] (pairs); CF gain vs A's best self +0.014 [-0.002, +0.023] (datasets) / [+0.005, +0.022] (pairs); vs best self+ +0.012 [+0.000, +0.019]; s_w vs VN +0.058 [+0.029, +0.106].

**B4. Continuous gap model.** OLS over the headline cells of gain (AUROC_s - AUROC_A_VN) on the gap (points); `base` adds A's VN AUROC; `full` adds B's VN AUROC, a same-family dummy (Sonnet/Opus, Q235/Q30) and dataset fixed effects. Cluster bootstrap 2000 reps.

| sample | spec | term | coef | 95% CI (model pairs) | 95% CI (datasets) |
|---|---|---|---|---|---|
| all cells | gap | gap (per pt) | -0.0050 | [-0.0059, -0.0042] | [-0.0059, -0.0037] |
| all cells | base | gap (per pt) | -0.0058 | [-0.0073, -0.0050] | [-0.0064, -0.0048] |
| all cells | base | A VN AUROC | -0.2858 | [-0.3882, -0.1850] | [-0.4172, -0.1929] |
| all cells | full | gap (per pt) | -0.0049 | [-0.0066, -0.0037] | [-0.0055, -0.0043] |
| all cells | full | A VN AUROC | -0.3686 | [-0.4871, -0.2380] | [-0.4872, -0.2183] |
| all cells | full | B VN AUROC | 0.0986 | [-0.0244, +0.2213] | [+0.0050, +0.1622] |
| all cells | full | same family | -0.0156 | [-0.0417, +0.0070] | [-0.0202, -0.0077] |
| without Llama8 (A or B) | gap | gap (per pt) | -0.0062 | [-0.0072, -0.0051] | [-0.0157, -0.0048] |
| without Llama8 (A or B) | base | gap (per pt) | -0.0074 | [-0.0093, -0.0063] | [-0.0137, -0.0060] |
| without Llama8 (A or B) | base | A VN AUROC | -0.3849 | [-0.4901, -0.2673] | [-0.5611, -0.2349] |
| without Llama8 (A or B) | full | gap (per pt) | -0.0060 | [-0.0089, -0.0045] | [-0.0081, -0.0042] |
| without Llama8 (A or B) | full | A VN AUROC | -0.4886 | [-0.6099, -0.3658] | [-0.6475, -0.3075] |
| without Llama8 (A or B) | full | B VN AUROC | 0.1324 | [-0.0023, +0.2735] | [+0.0412, +0.1727] |
| without Llama8 (A or B) | full | same family | -0.0231 | [-0.0466, +0.0000] | [-0.0289, -0.0126] |

Leave-one-dataset-out (refit without that dataset):

| dropped | cells | gap slope (gap only) | gap slope (full) | A VN slope (full) |
|---|---|---|---|---|
| sst2 | 105 | -0.0054 | -0.0048 | -0.3720 |
| dynasent_r2 | 105 | -0.0051 | -0.0049 | -0.4055 |
| mnli | 105 | -0.0049 | -0.0053 | -0.2890 |
| anli | 105 | -0.0050 | -0.0048 | -0.3906 |
| boolq | 105 | -0.0050 | -0.0048 | -0.3519 |
| winogrande | 105 | -0.0044 | -0.0045 | -0.3861 |

**Reading.** The result is unchanged by the final data. Cross-fitted 50/50 Peer Check gains over A's VN are 0-1 +0.062, 1-2 +0.050, 2-5 +0.027, 5-10 +0.007, >10 -0.047. Against A's cross-fitted best self-only method it is ahead only at near-parity (0-1: +0.020 [+0.006, +0.026]), even with 1-2 (+0.007 [-0.009, +0.018]), behind from 2 points on. Adding MRG, SC-based and resample scores to A's candidate set changes the 0-1 margin by -0.001. The learned weight turns the >10 loss (-0.047) into ~0 (+0.008 [-0.000, +0.029]) by putting w = 0.92 on A, but does not move the crossover against best self. Gap slope (full spec) -0.0049 per point, pairs [-0.0066, -0.0037], datasets [-0.0055, -0.0043]; gap-only -0.0050; without Llama8 -0.0060; leave-one-dataset-out -0.0053 to -0.0045. A's own VN AUROC is a second driver (-0.369 per AUROC unit, pairs [-0.487, -0.238]).

> **SENTENCES FOR THE PAPER**
>
> When the two models are within one point of accuracy, Peer Check improves the answering model's AUROC over its stated confidence by 0.062 (95% CI [+0.034, +0.114] resampling datasets; 22 cells from 12 model pairs), and by 0.050 ([+0.027, +0.081]) at a gap of 1-2 points; the answerer, the gap bin and the comparison method are chosen on held-out halves of the items.
>
> Against the answering model's best self-only method (chosen on held-out data), Peer Check is ahead by 0.020 ([+0.006, +0.026]) at a gap below one point, not detectably different at 1-2 points (+0.007, [-0.009, +0.018]), and behind from 2 points on (-0.009 at 2-5, -0.118 above 10).
>
> The gain falls by 0.0049 AUROC per point of accuracy gap (95% CI [-0.0066, -0.0037] resampling model pairs, [-0.0055, -0.0043] resampling datasets), controlling for both models' own VN AUROC, same family and dataset; the slope is -0.0053 to -0.0045 when any one dataset is left out.
>
> With a fixed 50/50 weight a much weaker peer hurts (-0.047 AUROC vs stated confidence above a 10-point gap, [-0.070, -0.001]); a cross-fitted weight removes the loss (+0.008, [-0.000, +0.029]) by giving the answerer weight 0.92, i.e. by ignoring the peer. A weaker peer adds nothing; it does not need to hurt.

## C. Multiple comparisons (per cell, Benjamini-Hochberg)

Per headline cell (126): paired item bootstrap (2000 resamples, seed 0) of AUROC(s) - AUROC(A VN) and of AUROC(s_w) - AUROC(A VN), s_w with the leave-one-dataset-out w per 5-bin gap bin (w fitted on the other 5 datasets' cells in the same bin). Two-sided p = min(1, 2 min((#{d<=0}+1)/(B+1), (#{d>=0}+1)/(B+1))). BH at FDR 5% across all cells, separately for the 50/50 and the s_w families. 'unadj CI' = the 95% percentile CI excludes 0 (no correction).

| bin | cells | 50/50 better (unadj CI) | 50/50 worse (unadj CI) | 50/50 better (BH 5%) | 50/50 worse (BH 5%) | 50/50 share better BH | 50/50 share worse BH | s_w better (unadj CI) | s_w worse (unadj CI) | s_w better (BH 5%) | s_w worse (BH 5%) | s_w share better BH | s_w share worse BH |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0-1 | 22 | 13 | 0 | 11 | 0 | 0.500 | 0.000 | 11 | 0 | 11 | 0 | 0.500 | 0.000 |
| 1-2 | 13 | 6 | 0 | 6 | 0 | 0.462 | 0.000 | 6 | 0 | 6 | 0 | 0.462 | 0.000 |
| 2-5 | 34 | 7 | 4 | 7 | 3 | 0.206 | 0.088 | 14 | 1 | 10 | 0 | 0.294 | 0.000 |
| 5-10 | 25 | 4 | 2 | 4 | 1 | 0.160 | 0.040 | 8 | 1 | 6 | 0 | 0.240 | 0.000 |
| >10 | 32 | 0 | 17 | 0 | 14 | 0.000 | 0.438 | 0 | 4 | 0 | 4 | 0.000 | 0.125 |
| all | 126 | 30 | 23 | 28 | 18 | 0.222 | 0.143 | 39 | 6 | 33 | 4 | 0.262 | 0.032 |

Per-cell table: `reports/tables/v3_cells_bh.csv`.

**Reading.** BH removes only a few marginal cells. 50/50: significantly better after BH in 28/126 cells (unadjusted 30), all with gap < 10; significantly worse in 18 (14 of them above 10 points). s_w: better in 33, worse in 4 (all above 10 points). In the 0-1 bin 11/22 cells survive and none is worse.

> **SENTENCES FOR THE PAPER**
>
> After Benjamini-Hochberg correction across all 126 cells (FDR 5%), Peer Check is significantly better than the answering model's stated confidence in 11 of 22 cells with a gap below one point and 6 of 13 at 1-2 points, and significantly worse in none of them.
>
> With a fixed 50/50 weight it is significantly worse in 14 of 32 cells with a gap above 10 points; with the learned weight in 4.

## D. Self-consistency and resampling versus Peer Check

For each answering model A with SC runs (GPT-4.1, Sonnet, Q235, Q30, Llama8, DeepSeek) and dataset. All scores except (i) are on A's VN answer (same labels as VN): (i) SC vote share on SC's own majority answer (SC labels); SC share = share of valid SC samples equal to A's VN answer; (iii) self-agreement = (VN conf + SC share)/2 with all k samples, the first sample only (k=1) and the first 3 (k=3, k=5 models); (iv) vn_resample = (VN conf + p_self)/2. Peer Check variants, each with the peer chosen on one half of the items (2-fold, split seed 0) by AUROC and evaluated on the other half (out-of-fold score; 'cover' = share of items that had an eligible peer): `>=A-2` = any other model at most 2 points less accurate than A on that half (stronger models allowed); `+-2 only` = only models within 2 points either way; `cost<=SC` = `>=A-2` restricted to peers whose VN call costs no more per item (list price) than A's k SC calls.

**D1. AUROC per model x dataset**

| A | dataset | k | n | acc VN | acc SC | SC unanimity | AUROC SC (own answer) | AUROC VN | AUROC SC share on VN ans | AUROC self-agree k=5 | AUROC self-agree k=3 | AUROC self-agree k=1 | AUROC vn_resample | AUROC Peer >=A-2 (CF) | AUROC Peer +-2 only (CF) | AUROC Peer >=A-2, cost<=SC (CF) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GPT-4.1 | sst2 | 5 | 1000 | 0.973 | 0.970 | 0.985 | 0.613 | 0.879 | 0.623 | 0.883 | 0.884 | 0.879 | 0.876 | 0.933 | 0.933 | 0.933 |
| GPT-4.1 | dynasent_r2 | 5 | 480 | 0.952 | 0.946 | 0.981 | 0.633 | 0.807 | 0.601 | 0.833 | 0.827 | 0.822 | 0.807 | 0.951 | 0.951 | 0.928 |
| GPT-4.1 | mnli | 5 | 1000 | 0.897 | 0.898 | 0.969 | 0.570 | 0.832 | 0.591 | 0.843 | 0.840 | 0.838 | 0.857 | 0.949 | 0.916 | 0.933 |
| GPT-4.1 | anli | 5 | 1000 | 0.851 | 0.845 | 0.950 | 0.550 | 0.659 | 0.558 | 0.693 | 0.693 | 0.677 | 0.702 | 0.887 | 0.840 | 0.840 |
| GPT-4.1 | boolq | 5 | 1000 | 0.894 | 0.893 | 0.984 | 0.543 | 0.617 | 0.549 | 0.642 | 0.637 | 0.632 | 0.648 | 0.877 | 0.832 | 0.860 |
| GPT-4.1 | winogrande | 5 | 1000 | 0.879 | 0.838 | 0.846 | 0.732 | 0.614 | 0.578 | 0.659 | 0.653 | 0.650 | 0.633 | 0.973 |  | 0.939 |
| Sonnet | sst2 | 3 | 1000 | 0.968 | 0.971 | 0.995 | 0.533 | 0.917 | 0.592 |  | 0.920 | 0.919 | 0.915 | 0.950 | 0.950 | 0.950 |
| Sonnet | dynasent_r2 | 3 | 480 | 0.965 | 0.965 | 0.996 | 0.528 | 0.838 | 0.613 |  | 0.852 | 0.840 | 0.831 | 0.878 | 0.878 | 0.872 |
| Sonnet | mnli | 3 | 1000 | 0.927 | 0.922 | 0.975 | 0.570 | 0.884 | 0.578 |  | 0.883 | 0.883 | 0.891 | 0.921 | 0.921 | 0.911 |
| Sonnet | anli | 3 | 1000 | 0.855 | 0.850 | 0.970 | 0.553 | 0.808 | 0.555 |  | 0.811 | 0.810 | 0.811 | 0.868 | 0.833 | 0.868 |
| Sonnet | boolq | 3 | 1000 | 0.922 | 0.920 | 0.986 | 0.533 | 0.783 | 0.563 |  | 0.786 | 0.784 | 0.788 | 0.815 | 0.815 | 0.815 |
| Sonnet | winogrande | 3 | 1000 | 0.958 | 0.964 | 0.968 | 0.685 | 0.789 | 0.742 |  | 0.818 | 0.814 | 0.807 | 0.922 | 0.917 | 0.922 |
| Q235 | sst2 | 5 | 1000 | 0.976 | 0.978 | 0.989 | 0.587 | 0.896 | 0.643 | 0.908 | 0.908 | 0.896 | 0.910 | 0.917 | 0.917 | 0.908 |
| Q235 | dynasent_r2 | 5 | 480 | 0.929 | 0.935 | 0.981 | 0.541 | 0.694 | 0.596 | 0.721 | 0.710 | 0.710 | 0.742 | 0.956 | 0.942 | 0.790 |
| Q235 | mnli | 5 | 995 | 0.910 | 0.944 | 0.870 | 0.554 | 0.678 | 0.648 | 0.834 | 0.820 | 0.791 | 0.866 | 0.946 | 0.917 | 0.851 |
| Q235 | anli | 5 | 995 | 0.806 | 0.808 | 0.687 | 0.549 | 0.592 | 0.536 | 0.625 | 0.613 | 0.615 | 0.678 | 0.916 |  | 0.659 |
| Q235 | boolq | 5 | 1000 | 0.909 | 0.907 | 0.977 | 0.576 | 0.687 | 0.573 | 0.712 | 0.708 | 0.704 | 0.698 | 0.851 | 0.851 | 0.759 |
| Q235 | winogrande | 5 | 1000 | 0.825 | 0.820 | 0.892 | 0.603 | 0.540 | 0.621 | 0.652 | 0.635 | 0.602 | 0.642 | 0.983 |  |  |
| Q30 | sst2 | 5 | 1000 | 0.947 | 0.947 | 0.977 | 0.577 | 0.847 | 0.586 | 0.851 | 0.851 | 0.850 | 0.852 | 0.955 | 0.946 | 0.957 |
| Q30 | dynasent_r2 | 5 | 480 | 0.869 | 0.873 | 0.963 | 0.535 | 0.641 | 0.561 | 0.662 | 0.663 | 0.667 | 0.669 | 0.982 | 0.737 | 0.861 |
| Q30 | mnli | 5 | 1000 | 0.908 | 0.910 | 0.962 | 0.583 | 0.675 | 0.618 | 0.744 | 0.742 | 0.725 | 0.694 | 0.921 | 0.887 | 0.864 |
| Q30 | anli | 5 | 1000 | 0.736 | 0.734 | 0.951 | 0.533 | 0.564 | 0.543 | 0.591 | 0.592 | 0.581 | 0.576 | 0.920 |  | 0.753 |
| Q30 | boolq | 5 | 1000 | 0.851 | 0.846 | 0.979 | 0.538 | 0.601 | 0.542 | 0.636 | 0.633 | 0.623 | 0.637 | 0.915 | 0.642 | 0.846 |
| Q30 | winogrande | 5 | 1000 | 0.627 | 0.634 | 0.916 | 0.515 | 0.543 | 0.528 | 0.560 | 0.561 | 0.552 | 0.556 | 0.991 |  | 0.799 |
| Llama8 | sst2 | 5 | 1000 | 0.940 | 0.932 | 0.937 | 0.673 | 0.709 | 0.626 | 0.764 | 0.756 | 0.737 | 0.766 | 0.965 | 0.905 |  |
| Llama8 | dynasent_r2 | 5 | 480 | 0.852 | 0.846 | 0.898 | 0.600 | 0.638 | 0.605 | 0.681 | 0.687 | 0.675 | 0.665 | 0.981 | 0.793 |  |
| Llama8 | mnli | 5 | 1000 | 0.713 | 0.773 | 0.804 | 0.610 | 0.581 | 0.717 | 0.731 | 0.716 | 0.681 | 0.623 | 0.985 |  |  |
| Llama8 | anli | 5 | 1000 | 0.639 | 0.663 | 0.763 | 0.565 | 0.424 | 0.603 | 0.560 | 0.544 | 0.503 | 0.477 | 0.943 |  |  |
| Llama8 | boolq | 5 | 1000 | 0.819 | 0.806 | 0.840 | 0.618 | 0.535 | 0.596 | 0.623 | 0.610 | 0.569 | 0.632 | 0.935 | 0.764 |  |
| Llama8 | winogrande | 5 | 1000 | 0.543 | 0.556 | 0.307 | 0.506 | 0.502 | 0.536 | 0.535 | 0.528 | 0.496 | 0.542 | 0.993 |  |  |
| DeepSeek | sst2 | 5 | 1000 | 0.963 | 0.960 | 0.951 | 0.722 | 0.842 | 0.726 | 0.892 | 0.889 | 0.869 | 0.874 | 0.945 | 0.945 | 0.945 |
| DeepSeek | dynasent_r2 | 5 | 480 | 0.938 | 0.935 | 0.902 | 0.758 | 0.729 | 0.785 | 0.813 | 0.816 | 0.803 | 0.721 | 0.966 | 0.952 | 0.738 |
| DeepSeek | mnli | 5 | 1000 | 0.905 | 0.902 | 0.884 | 0.699 | 0.593 | 0.702 | 0.714 | 0.698 | 0.630 | 0.671 | 0.944 | 0.884 | 0.838 |
| DeepSeek | anli | 5 | 1000 | 0.809 | 0.815 | 0.785 | 0.661 | 0.562 | 0.676 | 0.692 | 0.654 | 0.620 | 0.637 | 0.920 | 0.698 | 0.698 |
| DeepSeek | boolq | 5 | 1000 | 0.893 | 0.898 | 0.896 | 0.659 | 0.729 | 0.679 | 0.788 | 0.774 | 0.749 | 0.752 | 0.868 | 0.820 | 0.803 |
| DeepSeek | winogrande | 5 | 1000 | 0.780 | 0.807 | 0.646 | 0.686 | 0.656 | 0.740 | 0.774 | 0.757 | 0.734 | 0.702 | 0.985 |  | 0.782 |

Chosen peers (training half -> evaluation half) and coverage:

| A | dataset | chosen Peer >=A-2 (CF) | cover Peer >=A-2 (CF) | chosen Peer +-2 only (CF) | cover Peer +-2 only (CF) | chosen Peer >=A-2, cost<=SC (CF) | cover Peer >=A-2, cost<=SC (CF) |
|---|---|---|---|---|---|---|---|
| GPT-4.1 | sst2 | Q235 / Q235 | 1.000 | Q235 / Q235 | 1.000 | Q235 / Q235 | 1.000 |
| GPT-4.1 | dynasent_r2 | Opus / Opus | 1.000 | Opus / Opus | 1.000 | Sonnet / Sonnet | 1.000 |
| GPT-4.1 | mnli | Opus / Opus | 1.000 | Q235 / None | 0.496 | Sonnet / Sonnet | 1.000 |
| GPT-4.1 | anli | Opus / Opus | 1.000 | Sonnet / Sonnet | 1.000 | Sonnet / Sonnet | 1.000 |
| GPT-4.1 | boolq | Opus / Opus | 1.000 | Opus / Q235 | 1.000 | Sonnet / Sonnet | 1.000 |
| GPT-4.1 | winogrande | Opus / Opus | 1.000 | None / None | 0.000 | Sonnet / Sonnet | 1.000 |
| Sonnet | sst2 | Q235 / Q235 | 1.000 | Q235 / Q235 | 1.000 | Q235 / Q235 | 1.000 |
| Sonnet | dynasent_r2 | GPT-4.1 / Opus | 1.000 | GPT-4.1 / Opus | 1.000 | GPT-4.1 / None | 0.500 |
| Sonnet | mnli | Opus / Q235 | 0.999 | Opus / Q235 | 0.999 | None / Q235 | 0.499 |
| Sonnet | anli | Opus / Opus | 1.000 | GPT-4.1 / GPT-4.1 | 1.000 | Opus / Opus | 1.000 |
| Sonnet | boolq | Opus / Opus | 1.000 | Opus / Opus | 1.000 | Opus / Opus | 1.000 |
| Sonnet | winogrande | Opus / Opus | 1.000 | Opus / None | 0.500 | Opus / Opus | 1.000 |
| Q235 | sst2 | Opus / GPT-4.1 | 1.000 | Opus / GPT-4.1 | 1.000 | DeepSeek / DeepSeek | 1.000 |
| Q235 | dynasent_r2 | Opus / Opus | 1.000 | None / GPT-4.1 | 0.500 | DeepSeek / DeepSeek | 1.000 |
| Q235 | mnli | Sonnet / Opus | 1.000 | Sonnet / GPT-4.1 | 1.000 | None / Q30 | 0.499 |
| Q235 | anli | Opus / Opus | 1.000 | None / None | 0.000 | None / DeepSeek | 0.499 |
| Q235 | boolq | Opus / Opus | 1.000 | Opus / Opus | 1.000 | DeepSeek / DeepSeek | 1.000 |
| Q235 | winogrande | Opus / Opus | 1.000 | None / None | 0.000 | None / None | 0.000 |
| Q30 | sst2 | Opus / GPT-4.1 | 1.000 | Sonnet / DeepSeek | 1.000 | Q235 / Q235 | 1.000 |
| Q30 | dynasent_r2 | Opus / Opus | 1.000 | None / Llama8 | 0.500 | DeepSeek / Q235 | 1.000 |
| Q30 | mnli | Opus / Opus | 1.000 | Q235 / Opus | 0.996 | Q235 / Q235 | 0.995 |
| Q30 | anli | Opus / Opus | 1.000 | None / None | 0.000 | Q235 / Q235 | 0.995 |
| Q30 | boolq | Opus / Opus | 1.000 | Llama8 / None | 0.500 | Q235 / Q235 | 1.000 |
| Q30 | winogrande | Opus / Opus | 1.000 | None / None | 0.000 | Q235 / DeepSeek | 1.000 |
| Llama8 | sst2 | Opus / Sonnet | 1.000 | Q30 / DeepSeek | 1.000 | None / None | 0.000 |
| Llama8 | dynasent_r2 | Opus / Opus | 1.000 | None / Q30 | 0.500 | None / None | 0.000 |
| Llama8 | mnli | Opus / Opus | 1.000 | None / None | 0.000 | None / None | 0.000 |
| Llama8 | anli | Opus / Opus | 1.000 | None / None | 0.000 | None / None | 0.000 |
| Llama8 | boolq | Opus / Opus | 1.000 | Q30 / None | 0.500 | None / None | 0.000 |
| Llama8 | winogrande | Opus / Opus | 1.000 | None / None | 0.000 | None / None | 0.000 |
| DeepSeek | sst2 | Q235 / Q235 | 1.000 | Q235 / Q235 | 1.000 | Q235 / Q235 | 1.000 |
| DeepSeek | dynasent_r2 | Opus / Opus | 1.000 | Opus / GPT-4.1 | 1.000 | None / Q235 | 0.500 |
| DeepSeek | mnli | Opus / Opus | 1.000 | GPT-4.1 / Opus | 1.000 | Q235 / Q235 | 0.995 |
| DeepSeek | anli | Opus / Opus | 1.000 | Q235 / Q235 | 0.995 | Q235 / Q235 | 0.995 |
| DeepSeek | boolq | Opus / Opus | 1.000 | Opus / Q235 | 1.000 | Q235 / Q235 | 1.000 |
| DeepSeek | winogrande | Opus / Opus | 1.000 | None / None | 0.000 | Q235 / Q235 | 1.000 |

Peer Check with each fixed peer (AUROC on A's VN answer; gap = acc_B - acc_A in points):

| A | dataset | Peer Sonnet | gap Sonnet | Peer Opus | gap Opus | Peer Q235 | gap Q235 | Peer Q30 | gap Q30 | Peer Llama8 | gap Llama8 | Peer DeepSeek | gap DeepSeek | Peer GPT-4.1 | gap GPT-4.1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GPT-4.1 | sst2 | 0.912 | -0.500 | 0.913 | 0.100 | 0.933 | 0.300 | 0.904 | -2.600 | 0.889 | -3.300 | 0.891 | -1.000 |  |  |
| GPT-4.1 | dynasent_r2 | 0.928 | 1.250 | 0.951 | 0.833 | 0.788 | -2.292 | 0.758 | -8.333 | 0.712 | -10.000 | 0.834 | -1.458 |  |  |
| GPT-4.1 | mnli | 0.933 | 3.000 | 0.949 | 3.800 | 0.911 | 0.800 | 0.860 | 1.100 | 0.828 | -18.400 | 0.875 | 0.800 |  |  |
| GPT-4.1 | anli | 0.840 | 0.400 | 0.887 | 4.700 | 0.713 | -4.900 | 0.641 | -11.500 | 0.623 | -21.200 | 0.724 | -4.200 |  |  |
| GPT-4.1 | boolq | 0.860 | 2.800 | 0.877 | 1.900 | 0.817 | 1.500 | 0.673 | -4.300 | 0.693 | -7.500 | 0.782 | -0.100 |  |  |
| GPT-4.1 | winogrande | 0.939 | 7.900 | 0.973 | 10.100 | 0.689 | -5.400 | 0.548 | -25.200 | 0.519 | -33.600 | 0.694 | -9.900 |  |  |
| Sonnet | sst2 |  |  | 0.930 | 0.600 | 0.950 | 0.800 | 0.929 | -2.100 | 0.927 | -2.800 | 0.921 | -0.500 | 0.928 | 0.500 |
| Sonnet | dynasent_r2 |  |  | 0.893 | -0.417 | 0.868 | -3.542 | 0.881 | -9.583 | 0.850 | -11.250 | 0.895 | -2.708 | 0.901 | -1.250 |
| Sonnet | mnli |  |  | 0.920 | 0.800 | 0.926 | -2.200 | 0.885 | -1.900 | 0.896 | -21.400 | 0.908 | -2.200 | 0.884 | -3.000 |
| Sonnet | anli |  |  | 0.868 | 4.300 | 0.806 | -5.300 | 0.720 | -11.900 | 0.744 | -21.600 | 0.809 | -4.600 | 0.833 | -0.400 |
| Sonnet | boolq |  |  | 0.815 | -0.900 | 0.792 | -1.300 | 0.765 | -7.100 | 0.770 | -10.300 | 0.774 | -2.900 | 0.792 | -2.800 |
| Sonnet | winogrande |  |  | 0.922 | 2.200 | 0.763 | -13.300 | 0.646 | -33.100 | 0.605 | -41.500 | 0.746 | -17.800 | 0.792 | -7.900 |
| Q235 | sst2 | 0.929 | -0.800 | 0.932 | -0.200 |  |  | 0.889 | -2.900 | 0.898 | -3.600 | 0.908 | -1.300 | 0.923 | -0.300 |
| Q235 | dynasent_r2 | 0.938 | 3.542 | 0.956 | 3.125 |  |  | 0.715 | -6.042 | 0.678 | -7.708 | 0.790 | 0.833 | 0.864 | 2.292 |
| Q235 | mnli | 0.945 | 1.709 | 0.953 | 2.513 |  |  | 0.857 | -0.201 | 0.716 | -19.598 | 0.828 | -0.503 | 0.893 | -1.307 |
| Q235 | anli | 0.876 | 5.025 | 0.916 | 9.246 |  |  | 0.633 | -6.935 | 0.583 | -16.784 | 0.704 | 0.302 | 0.797 | 4.523 |
| Q235 | boolq | 0.828 | 1.300 | 0.851 | 0.400 |  |  | 0.714 | -5.800 | 0.692 | -9.000 | 0.759 | -1.600 | 0.779 | -1.500 |
| Q235 | winogrande | 0.959 | 13.300 | 0.983 | 15.500 |  |  | 0.531 | -19.800 | 0.492 | -28.200 | 0.708 | -4.500 | 0.801 | 5.400 |
| Q30 | sst2 | 0.962 | 2.100 | 0.968 | 2.700 | 0.957 | 2.900 |  |  | 0.881 | -0.700 | 0.927 | 1.600 | 0.959 | 2.600 |
| Q30 | dynasent_r2 | 0.973 | 9.583 | 0.982 | 9.167 | 0.863 | 6.042 |  |  | 0.712 | -1.667 | 0.872 | 6.875 | 0.932 | 8.333 |
| Q30 | mnli | 0.912 | 1.900 | 0.921 | 2.700 | 0.864 | -0.300 |  |  | 0.701 | -19.500 | 0.806 | -0.300 | 0.838 | -1.100 |
| Q30 | anli | 0.884 | 11.900 | 0.920 | 16.200 | 0.753 | 6.600 |  |  | 0.603 | -9.700 | 0.735 | 7.300 | 0.833 | 11.500 |
| Q30 | boolq | 0.898 | 7.100 | 0.915 | 6.200 | 0.846 | 5.800 |  |  | 0.688 | -3.200 | 0.825 | 4.200 | 0.782 | 4.300 |
| Q30 | winogrande | 0.979 | 33.100 | 0.991 | 35.300 | 0.819 | 19.800 |  |  | 0.533 | -8.400 | 0.813 | 15.300 | 0.891 | 25.200 |
| Llama8 | sst2 | 0.967 | 2.800 | 0.968 | 3.400 | 0.967 | 3.600 | 0.898 | 0.700 |  |  | 0.935 | 2.300 | 0.959 | 3.300 |
| Llama8 | dynasent_r2 | 0.972 | 11.250 | 0.981 | 10.833 | 0.866 | 7.708 | 0.754 | 1.667 |  |  | 0.883 | 8.542 | 0.927 | 10.000 |
| Llama8 | mnli | 0.981 | 21.400 | 0.985 | 22.200 | 0.928 | 19.200 | 0.898 | 19.500 |  |  | 0.885 | 19.200 | 0.944 | 18.400 |
| Llama8 | anli | 0.910 | 21.600 | 0.943 | 25.900 | 0.792 | 16.300 | 0.706 | 9.700 |  |  | 0.768 | 17.000 | 0.851 | 21.200 |
| Llama8 | boolq | 0.924 | 10.300 | 0.935 | 9.400 | 0.868 | 9.000 | 0.754 | 3.200 |  |  | 0.872 | 7.400 | 0.838 | 7.500 |
| Llama8 | winogrande | 0.981 | 41.500 | 0.993 | 43.700 | 0.833 | 28.200 | 0.639 | 8.400 |  |  | 0.831 | 23.700 | 0.901 | 33.600 |
| DeepSeek | sst2 | 0.934 | 0.500 | 0.940 | 1.100 | 0.945 | 1.300 | 0.886 | -1.600 | 0.881 | -2.300 |  |  | 0.925 | 1.000 |
| DeepSeek | dynasent_r2 | 0.947 | 2.708 | 0.966 | 2.292 | 0.759 | -0.833 | 0.733 | -6.875 | 0.700 | -8.542 |  |  | 0.878 | 1.458 |
| DeepSeek | mnli | 0.934 | 2.200 | 0.944 | 3.000 | 0.838 | 0.000 | 0.792 | 0.300 | 0.560 | -19.200 |  |  | 0.862 | -0.800 |
| DeepSeek | anli | 0.870 | 4.600 | 0.920 | 8.900 | 0.698 | -0.700 | 0.606 | -7.300 | 0.515 | -17.000 |  |  | 0.797 | 4.200 |
| DeepSeek | boolq | 0.848 | 2.900 | 0.868 | 2.000 | 0.803 | 1.600 | 0.732 | -4.200 | 0.745 | -7.400 |  |  | 0.785 | 0.100 |
| DeepSeek | winogrande | 0.967 | 17.800 | 0.985 | 20.000 | 0.782 | 4.500 | 0.608 | -15.300 | 0.582 | -23.700 |  |  | 0.856 | 9.900 |

**D2. Paired item-bootstrap deltas, Peer Check (out-of-fold) minus each self-only score** (2000 resamples; two-sided p; BH over all 626 tests in this section). Per-test table: `reports/tables/v3_sc_tests.csv`.

| peer | vs | cells | mean_delta | median_delta | min_delta | sig_better_BH | sig_worse_BH |
|---|---|---|---|---|---|---|---|
| Peer +-2 only (CF) | SC (own answer) | 27 | 0.265 | 0.282 | 0.038 | 26 | 0 |
| Peer +-2 only (CF) | SC share on VN ans | 27 | 0.243 | 0.270 | 0.024 | 25 | 0 |
| Peer +-2 only (CF) | VN | 27 | 0.128 | 0.105 | 0.021 | 24 | 0 |
| Peer +-2 only (CF) | self-agree k=1 | 27 | 0.100 | 0.080 | 0.021 | 22 | 0 |
| Peer +-2 only (CF) | self-agree k=3 | 27 | 0.087 | 0.058 | 0.009 | 22 | 0 |
| Peer +-2 only (CF) | self-agree k=5 | 21 | 0.095 | 0.096 | 0.008 | 16 | 0 |
| Peer +-2 only (CF) | vn_resample | 27 | 0.094 | 0.070 | -0.010 | 22 | 0 |
| Peer >=A-2 (CF) | SC (own answer) | 36 | 0.336 | 0.337 | 0.207 | 36 | 0 |
| Peer >=A-2 (CF) | SC share on VN ans | 36 | 0.318 | 0.334 | 0.180 | 36 | 0 |
| Peer >=A-2 (CF) | VN | 36 | 0.242 | 0.258 | 0.021 | 34 | 0 |
| Peer >=A-2 (CF) | self-agree k=1 | 36 | 0.212 | 0.219 | 0.021 | 34 | 0 |
| Peer >=A-2 (CF) | self-agree k=3 | 36 | 0.197 | 0.201 | 0.009 | 34 | 0 |
| Peer >=A-2 (CF) | self-agree k=5 | 30 | 0.220 | 0.229 | 0.009 | 29 | 0 |
| Peer >=A-2 (CF) | vn_resample | 36 | 0.207 | 0.220 | 0.007 | 34 | 0 |
| Peer >=A-2, cost<=SC (CF) | SC (own answer) | 29 | 0.251 | 0.282 | -0.010 | 27 | 0 |
| Peer >=A-2, cost<=SC (CF) | SC share on VN ans | 29 | 0.230 | 0.253 | -0.053 | 26 | 0 |
| Peer >=A-2, cost<=SC (CF) | VN | 29 | 0.127 | 0.110 | 0.001 | 26 | 0 |
| Peer >=A-2, cost<=SC (CF) | self-agree k=1 | 29 | 0.098 | 0.080 | -0.122 | 24 | 1 |
| Peer >=A-2, cost<=SC (CF) | self-agree k=3 | 29 | 0.088 | 0.058 | -0.115 | 23 | 0 |
| Peer >=A-2, cost<=SC (CF) | self-agree k=5 | 23 | 0.093 | 0.090 | -0.110 | 16 | 1 |
| Peer >=A-2, cost<=SC (CF) | vn_resample | 29 | 0.100 | 0.070 | -0.009 | 23 | 0 |

**D3. Cost per 1,000 items (USD, mean over the 6 datasets)** from the `usage` column at list price (`harness/pricing.py`); 'actual' applies the 50% batch discount where the record went through a batch API (`client.via`). SC = k label-only calls; Peer Check = one VN call of the peer (A's own VN call is shared by every score here); vn_resample = one VN call of A. Per-dataset costs: `reports/tables/v3_sc_cost.csv`.

| A | SC k label-only calls $/1k list | SC $/1k actual | A VN call $/1k list | vn_resample $/1k list | peer Sonnet VN $/1k list | peer Opus VN $/1k list | peer Q235 VN $/1k list | peer Q30 VN $/1k list | peer Llama8 VN $/1k list | peer DeepSeek VN $/1k list | peer GPT-4.1 VN $/1k list |
|---|---|---|---|---|---|---|---|---|---|---|---|
| DeepSeek | 0.222 | 0.222 | 0.057 | 0.057 | 1.114 | 2.349 | 0.027 | 0.033 | 0.005 |  | 0.499 |
| GPT-4.1 | 1.875 | 0.937 | 0.499 | 0.499 | 1.114 | 2.349 | 0.027 | 0.033 | 0.005 | 0.057 |  |
| Llama8 | 0.018 | 0.018 | 0.005 | 0.005 | 1.114 | 2.349 | 0.027 | 0.033 |  | 0.057 | 0.499 |
| Q235 | 0.095 | 0.095 | 0.027 | 0.027 | 1.114 | 2.349 |  | 0.033 | 0.005 | 0.057 | 0.499 |
| Q30 | 0.120 | 0.120 | 0.033 | 0.033 | 1.114 | 2.349 | 0.027 |  | 0.005 | 0.057 | 0.499 |
| Sonnet | 2.720 | 1.360 | 1.114 | 1.118 |  | 2.349 | 0.027 | 0.033 | 0.005 | 0.057 | 0.499 |

Mean AUROC over datasets per answering model:

| A | AUROC SC (own answer) | AUROC VN | AUROC SC share on VN ans | AUROC self-agree k=5 | AUROC self-agree k=3 | AUROC self-agree k=1 | AUROC vn_resample | AUROC Peer >=A-2 (CF) | AUROC Peer +-2 only (CF) | AUROC Peer >=A-2, cost<=SC (CF) |
|---|---|---|---|---|---|---|---|---|---|---|
| DeepSeek | 0.698 | 0.685 | 0.718 | 0.779 | 0.765 | 0.734 | 0.726 | 0.938 | 0.860 | 0.801 |
| GPT-4.1 | 0.607 | 0.735 | 0.583 | 0.759 | 0.756 | 0.750 | 0.754 | 0.928 | 0.894 | 0.905 |
| Llama8 | 0.595 | 0.565 | 0.614 | 0.649 | 0.640 | 0.610 | 0.618 | 0.967 | 0.821 |  |
| Q235 | 0.569 | 0.681 | 0.603 | 0.742 | 0.732 | 0.720 | 0.756 | 0.928 | 0.907 | 0.793 |
| Q30 | 0.547 | 0.645 | 0.563 | 0.674 | 0.674 | 0.667 | 0.664 | 0.947 | 0.803 | 0.847 |
| Sonnet | 0.567 | 0.837 | 0.607 |  | 0.845 | 0.842 | 0.840 | 0.893 | 0.886 | 0.890 |

**Reading.** Label-only self-consistency is nearly degenerate on these binary tasks: samples are unanimous on 31%-100% of items (median 95%), so the vote share is mostly 1.0 and its AUROC on its own answers is 0.506-0.758, below VN in 26/36 cells. Combined with VN (self-agreement) it adds a little over VN (mean over cells +0.029 with one sample, +0.044 with three), about what one resample adds (+0.035). Peer Check beats every SC-based score by a wide margin even when the peer must cost no more than the k SC calls: vs self-agreement (k=1) mean +0.098, BH-significant in 24/29 cells, worse in 1; vs vn_resample +0.100 (23/29 better, 0 worse). The unrestricted variant mostly picks Opus (the strongest model), which costs more than SC for every answerer except Sonnet; the cost-capped and true-peer (+-2 only) variants are the fair comparisons. Caveats: Llama8 has no peer that is both cheap enough and within 2 points (no cost-capped cells), and half-covered cells compare on half the items.

> **SENTENCES FOR THE PAPER**
>
> Self-consistency with label-only sampling is a weak confidence signal for binary classification: with k = 5 samples at temperature 1 (k = 3 for Sonnet), the samples agree unanimously on a median 95% of items, and the vote share reaches an AUROC of only 0.51-0.76.
>
> Averaging the stated confidence with the self-consistency agreement, or with one resampled stated confidence, adds 0.044 and 0.035 AUROC over stated confidence on average; a second model at least as accurate adds far more.
>
> Restricted to peers whose single call costs no more than the k self-consistency calls, Peer Check exceeds self-agreement by 0.098 AUROC on average (significant after Benjamini-Hochberg correction in 24 of 29 model-dataset cells, significantly worse in 1) and the resampled-confidence score by 0.100 (23 of 29).
>
> Verdict: yes. At similar or lower cost, a peer's one call is a better confidence signal than k additional samples of the same model (not testable for Llama-3.1-8B, which has no peer within 2 points that is as cheap as its own samples); the gain is not an artefact of spending more compute.

## E. Stability (test-retest)

VN-resample agreement = share of items where the second VN call (T=1; Claude: default sampling, i.e. the same setting as its first VN call) returns the same label as the first. For Claude this is a pure repeat run of the identical request. 'mean abs conf diff' = mean absolute difference of the two stated confidences on parsed items. SC unanimity = all k label-only samples agree. SC sample-1 == VN = first SC sample (label-only prompt, T=1) equals the VN answer. The check column confirms `correct` == (answer == gold).

| model | dataset | n resample parsed | VN-resample answer agreement | VN acc | resample acc | acc (answer==gold) check | VN-resample mean abs conf diff | SC unanimity | SC sample-1 == VN answer |
|---|---|---|---|---|---|---|---|---|---|
| DeepSeek | anli | 1000 | 0.919 | 0.809 | 0.812 | 0.809 | 0.060 | 0.785 | 0.916 |
| DeepSeek | boolq | 1000 | 0.963 | 0.893 | 0.890 | 0.893 | 0.038 | 0.896 | 0.947 |
| DeepSeek | dynasent_r2 | 479 | 0.971 | 0.938 | 0.933 | 0.938 | 0.044 | 0.902 | 0.946 |
| DeepSeek | mnli | 999 | 0.943 | 0.905 | 0.886 | 0.905 | 0.050 | 0.884 | 0.965 |
| DeepSeek | sst2 | 1000 | 0.980 | 0.963 | 0.953 | 0.963 | 0.037 | 0.951 | 0.974 |
| DeepSeek | winogrande | 1000 | 0.852 | 0.780 | 0.764 | 0.780 | 0.056 | 0.646 | 0.864 |
| GPT-4.1 | anli | 1000 | 0.971 | 0.851 | 0.854 | 0.851 | 0.010 | 0.950 | 0.965 |
| GPT-4.1 | boolq | 1000 | 0.994 | 0.894 | 0.890 | 0.894 | 0.006 | 0.984 | 0.981 |
| GPT-4.1 | dynasent_r2 | 480 | 0.992 | 0.952 | 0.952 | 0.952 | 0.014 | 0.981 | 0.983 |
| GPT-4.1 | mnli | 1000 | 0.980 | 0.897 | 0.903 | 0.897 | 0.013 | 0.969 | 0.980 |
| GPT-4.1 | sst2 | 1000 | 0.995 | 0.973 | 0.974 | 0.973 | 0.014 | 0.985 | 0.988 |
| GPT-4.1 | winogrande | 1000 | 0.976 | 0.879 | 0.879 | 0.879 | 0.009 | 0.846 | 0.969 |
| Llama8 | anli | 1000 | 0.847 | 0.639 | 0.632 | 0.639 | 0.069 | 0.763 | 0.886 |
| Llama8 | boolq | 999 | 0.909 | 0.819 | 0.798 | 0.819 | 0.034 | 0.840 | 0.929 |
| Llama8 | dynasent_r2 | 480 | 0.946 | 0.852 | 0.844 | 0.852 | 0.049 | 0.898 | 0.925 |
| Llama8 | mnli | 1000 | 0.877 | 0.713 | 0.712 | 0.713 | 0.070 | 0.804 | 0.865 |
| Llama8 | sst2 | 1000 | 0.965 | 0.940 | 0.925 | 0.940 | 0.056 | 0.937 | 0.970 |
| Llama8 | winogrande | 1000 | 0.656 | 0.543 | 0.547 | 0.543 | 0.031 | 0.307 | 0.715 |
| Q235 | anli | 995 | 0.948 | 0.802 | 0.828 | 0.802 | 0.012 | 0.685 | 0.969 |
| Q235 | boolq | 1000 | 0.982 | 0.909 | 0.907 | 0.909 | 0.010 | 0.977 | 0.976 |
| Q235 | dynasent_r2 | 480 | 0.981 | 0.929 | 0.931 | 0.929 | 0.020 | 0.981 | 0.983 |
| Q235 | mnli | 995 | 0.958 | 0.905 | 0.940 | 0.905 | 0.014 | 0.871 | 0.985 |
| Q235 | sst2 | 1000 | 0.991 | 0.976 | 0.975 | 0.976 | 0.011 | 0.989 | 0.996 |
| Q235 | winogrande | 1000 | 0.920 | 0.825 | 0.827 | 0.825 | 0.012 | 0.892 | 0.927 |
| Q30 | anli | 1000 | 0.980 | 0.736 | 0.736 | 0.736 | 0.035 | 0.951 | 0.959 |
| Q30 | boolq | 1000 | 0.990 | 0.851 | 0.849 | 0.851 | 0.005 | 0.979 | 0.975 |
| Q30 | dynasent_r2 | 480 | 0.992 | 0.869 | 0.873 | 0.869 | 0.011 | 0.963 | 0.979 |
| Q30 | mnli | 1000 | 0.987 | 0.908 | 0.903 | 0.908 | 0.026 | 0.962 | 0.979 |
| Q30 | sst2 | 1000 | 0.993 | 0.947 | 0.946 | 0.947 | 0.007 | 0.977 | 0.993 |
| Q30 | winogrande | 1000 | 0.961 | 0.627 | 0.624 | 0.627 | 0.007 | 0.916 | 0.944 |
| Sonnet | anli | 1000 | 0.977 | 0.855 | 0.856 | 0.855 | 0.014 | 0.970 | 0.973 |
| Sonnet | boolq | 1000 | 0.993 | 0.922 | 0.921 | 0.922 | 0.011 | 0.986 | 0.985 |
| Sonnet | dynasent_r2 | 480 | 0.996 | 0.965 | 0.965 | 0.965 | 0.008 | 0.996 | 0.988 |
| Sonnet | mnli | 1000 | 0.988 | 0.927 | 0.927 | 0.927 | 0.010 | 0.975 | 0.977 |
| Sonnet | sst2 | 1000 | 0.996 | 0.968 | 0.968 | 0.968 | 0.006 | 0.995 | 0.992 |
| Sonnet | winogrande | 1000 | 0.983 | 0.958 | 0.959 | 0.958 | 0.028 | 0.968 | 0.977 |

Range per model:

| model | agree_min | agree_max | conf_diff_max | sc_unan_min | sc_unan_max | max abs acc change (pts) |
|---|---|---|---|---|---|---|
| DeepSeek | 0.852 | 0.980 | 0.060 | 0.646 | 0.951 | 1.911 |
| GPT-4.1 | 0.971 | 0.995 | 0.014 | 0.846 | 0.985 | 0.600 |
| Llama8 | 0.656 | 0.965 | 0.070 | 0.307 | 0.937 | 2.120 |
| Q235 | 0.920 | 0.991 | 0.020 | 0.685 | 0.989 | 3.470 |
| Q30 | 0.961 | 0.993 | 0.035 | 0.916 | 0.979 | 0.500 |
| Sonnet | 0.977 | 0.996 | 0.028 | 0.968 | 0.996 | 0.100 |

**Reading.** Answers are stable for the strong models (GPT-4.1 0.971-0.995, Sonnet 0.977-0.996 answer agreement across datasets) and least stable for Llama8 (0.656-0.965) and DeepSeek (0.852-0.980); instability is largest on WinoGrande and ANLI. Accuracy of the repeat run differs from the first by at most 3.5 points (Q235 MNLI/ANLI). Sonnet's default sampling therefore does not make its VN results noisy at the answer level: a repeat of the identical request changes the label on 0.4-2.3% of items.

> **SENTENCES FOR THE PAPER**
>
> Repeating the identical stated-confidence request changes Claude Sonnet 5.5's answer on 0.4-2.3% of items (default sampling; mean confidence change 0.006-0.028); a temperature-1 resample changes GPT-4.1's answer on 0.5-2.9% and Llama-3.1-8B's on 3.5-34.4%.
>
> We ran each configuration once (seed 0); repeat-run agreement of the answers is reported in Appendix Table E.

## F. Judge versus agreement

Judge score = the judge model's confidence that A's VN answer is right; agreement p_B uses the judge model's own VN run (no extra call beyond its VN). Paired item bootstrap (2000). TOST at +-0.02: the 90% CI of AUROC(judge) - AUROC(p_B) lies inside (-0.02, +0.02). Disagree = judge model's VN answer differs from A's.

| answerer | judge | dataset | n | AUROC judge | AUROC agreement pB | judge - pB | 95% CI | 90% CI | TOST +-0.02 | n disagree | A correct in disagree | AUROC judge (disagree) | AUROC pB (disagree) | diff on disagree [95% CI] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GPT-4.1 | Sonnet | sst2 | 1000 | 0.917 | 0.912 | 0.005 | [-0.009, +0.025] | [-0.007, +0.022] | not shown | 25 | 15 | 0.777 | 0.603 | +0.173 [-0.014, +0.372] |
| GPT-4.1 | Sonnet | dynasent_r2 | 480 | 0.930 | 0.921 | 0.009 | [-0.007, +0.031] | [-0.005, +0.027] | not shown | 26 | 10 | 0.422 | 0.528 | -0.106 [-0.294, +0.077] |
| GPT-4.1 | Sonnet | mnli | 1000 | 0.935 | 0.930 | 0.005 | [-0.003, +0.012] | [-0.001, +0.011] | equivalent | 68 | 19 | 0.674 | 0.572 | +0.102 [-0.009, +0.214] |
| GPT-4.1 | Sonnet | anli | 1000 | 0.838 | 0.827 | 0.010 | [-0.002, +0.023] | [-0.000, +0.021] | not shown | 100 | 48 | 0.633 | 0.688 | -0.055 [-0.134, +0.020] |
| GPT-4.1 | Sonnet | boolq | 999 | 0.865 | 0.861 | 0.004 | [-0.007, +0.016] | [-0.006, +0.014] | equivalent | 62 | 17 | 0.539 | 0.476 | +0.062 [-0.037, +0.162] |
| GPT-4.1 | Sonnet | winogrande | 1000 | 0.943 | 0.937 | 0.006 | [-0.005, +0.019] | [-0.003, +0.017] | equivalent | 115 | 18 | 0.914 | 0.784 | +0.129 [+0.019, +0.259] |
| Sonnet | Opus | anli | 1000 | 0.879 | 0.879 | 0.001 | [-0.008, +0.010] | [-0.007, +0.008] | equivalent | 77 | 17 | 0.636 | 0.627 | +0.009 [-0.109, +0.132] |
| Sonnet | Opus | boolq | 1000 | 0.836 | 0.826 | 0.010 | [-0.006, +0.026] | [-0.003, +0.024] | not shown | 39 | 24 | 0.714 | 0.592 | +0.122 [-0.042, +0.288] |
| Sonnet | Opus | winogrande | 1000 | 0.930 | 0.930 | -0.000 | [-0.016, +0.014] | [-0.013, +0.011] | equivalent | 42 | 10 | 0.831 | 0.722 | +0.109 [-0.070, +0.308] |

**Reading.** On all items the judge is never significantly different from agreement (0/9 95% CIs exclude 0); differences -0.000 to +0.010. Equivalence within +-0.02 passes in 5/9 cells: GPT-4.1 (Sonnet) mnli, GPT-4.1 (Sonnet) boolq, GPT-4.1 (Sonnet) winogrande, Sonnet (Opus) anli, Sonnet (Opus) winogrande; it is not shown for GPT-4.1 (Sonnet) sst2, GPT-4.1 (Sonnet) dynasent_r2, GPT-4.1 (Sonnet) anli, Sonnet (Opus) boolq (upper 90% bounds +0.021 to +0.027). On disagreement items the judge is ahead in 7/9 cells, significantly in 1 (GPT-4.1 WinoGrande). Judge calls cost an extra call per item on top of the judge model's answer.

> **SENTENCES FOR THE PAPER**
>
> Having the second model judge the first model's answer gives no detectable benefit over simple agreement: the AUROC difference is -0.000 to +0.010 across 9 model-dataset cells (two judge pairs), with no 95% CI excluding zero.
>
> The two are statistically equivalent within +-0.02 AUROC (TOST, 90% CI) in 5 of 9 cells; in the other 4 a judge advantage of up to 0.027 cannot be excluded.
>
> Do not write 'the judge is equivalent to agreement' without the 5-of-9 qualifier.

## G. Self-assessment by model

Mean AUROC over the datasets present (each method on its own answers; TL+VN = (TL on VN answer + VN)/2 on VN answers). 95% CI: item bootstrap within each dataset (2000, seed 0), the same resample for every method, averaged over datasets. SC = vote share on its own majority answer; RS = vn_resample.

| model | mean VN acc | VN | VN CI | TL | TL CI | SJ | SJ CI | ADV | ADV CI | MRG | MRG CI | SC | SC CI | RS | RS CI | TL+VN | TL+VN CI |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GPT-4.1 | 0.908 | 0.735 | [+0.714, +0.755] | 0.694 | [+0.668, +0.721] | 0.731 | [+0.703, +0.760] | 0.804 | [+0.784, +0.825] | 0.795 | [+0.775, +0.816] | 0.607 | [+0.586, +0.629] | 0.754 | [+0.732, +0.776] | 0.782 | [+0.760, +0.803] |
| Sonnet | 0.932 | 0.837 | [+0.812, +0.861] |  |  | 0.855 | [+0.832, +0.878] |  |  | 0.842 | [+0.820, +0.864] | 0.567 | [+0.548, +0.588] | 0.840 | [+0.816, +0.865] |  |  |
| Opus | 0.943 | 0.869 | [+0.842, +0.892] |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| Q235 | 0.891 | 0.681 | [+0.658, +0.705] | 0.781 | [+0.759, +0.803] | 0.751 | [+0.727, +0.774] | 0.769 | [+0.745, +0.793] |  |  | 0.569 | [+0.547, +0.590] | 0.756 | [+0.733, +0.779] | 0.793 | [+0.771, +0.815] |
| Q30 | 0.823 | 0.645 | [+0.626, +0.665] | 0.732 | [+0.713, +0.750] | 0.714 | [+0.691, +0.736] | 0.738 | [+0.719, +0.755] |  |  | 0.547 | [+0.533, +0.561] | 0.664 | [+0.645, +0.684] | 0.724 | [+0.705, +0.744] |
| Llama8 | 0.751 | 0.565 | [+0.548, +0.580] | 0.706 | [+0.690, +0.722] | 0.596 | [+0.576, +0.614] | 0.534 | [+0.516, +0.551] |  |  | 0.595 | [+0.578, +0.614] | 0.618 | [+0.597, +0.637] | 0.666 | [+0.647, +0.685] |
| DeepSeek | 0.881 | 0.685 | [+0.662, +0.709] |  |  | 0.756 | [+0.735, +0.778] | 0.787 | [+0.766, +0.806] |  |  | 0.698 | [+0.673, +0.722] | 0.726 | [+0.699, +0.751] |  |  |

Verbalized confidence vs capability across the 7 models: Spearman(mean VN accuracy, mean VN AUROC) = +0.964, 95% CI [+0.698, +1.000] (resampling models with replacement, 2000).

Within-model difficulty: for each model, Spearman across its 6 datasets between the method's accuracy and its AUROC; mean over models.

| method | models | mean within-model rho(acc, AUROC) over datasets | 95% CI item bootstrap (1000) | 95% CI resample models | per model |
|---|---|---|---|---|---|
| VN | 7 | 0.74 | [+0.527, +0.796] | [+0.559, +0.894] | GPT-4.1 +0.77, Sonnet +0.60, Opus +0.26, Q235 +0.94, Q30 +1.00, Llama8 +0.89, DeepSeek +0.71 |
| TL | 4 | 0.87 | [+0.643, +0.914] | [+0.829, +0.957] | GPT-4.1 +0.83, Q235 +0.83, Q30 +1.00, Llama8 +0.83 |
| SJ | 6 | 0.77 | [+0.486, +0.800] | [+0.667, +0.867] | GPT-4.1 +0.94, Sonnet +0.77, Q235 +0.54, Q30 +0.77, Llama8 +0.89, DeepSeek +0.71 |
| ADV | 5 | 0.78 | [+0.492, +0.817] | [+0.589, +0.966] | GPT-4.1 +0.54, Q235 +0.49, Q30 +0.94, Llama8 +0.94, DeepSeek +1.00 |

**Reading.** Stated confidence ranges from 0.565 (Llama8) to 0.869 (Opus) and tracks capability (rho 0.96, but the CI from 7 models is wide). TL beats VN for the three open models with logprobs and loses for GPT-4.1 (0.694 vs 0.735). ADV/MRG are the best self-only scores for GPT-4.1 (ADV 0.804, MRG 0.795); for Sonnet SJ (0.855) and MRG (0.842) are close to VN (0.837). The self-combination (TL+VN)/2 is the best single-model score for Q235 (TL alone is best for Llama8) and is a required baseline. SC on its own answers is the weakest method for every model but Llama8/DeepSeek. Within a model, harder datasets give lower AUROC for every method (mean rho 0.74-0.87); Opus is the exception for VN (+0.26).

> **SENTENCES FOR THE PAPER**
>
> The quality of stated confidence varies widely across models, from 0.56 AUROC (Llama-3.1-8B) to 0.87 (Opus 5.5) averaged over the six datasets, and rises with the model's accuracy (Spearman 0.96 over seven models, 95% CI [0.70, 1.00]).
>
> Within a model, every method's AUROC is lower on the datasets where the model is less accurate (mean within-model Spearman 0.74 for stated confidence, item-bootstrap 95% CI [0.53, 0.80]).
>
> Averaging token probability with stated confidence is a strong single-model baseline (for example 0.793 vs 0.681 for stated confidence alone on Qwen3-235B).

## H. Selective prediction and calibration (main comparison, 5 bins)

Per cell, then averaged within headline gap bins. A best self = A's best of TL/VN/SJ/ADV on the full sample (in-sample, optimistic for A). s_w uses the leave-one-dataset-out w (5 bins). AURC = stepwise area under the risk-coverage curve (lower is better). selacc@x = accuracy on the x% most confident items. ECE: 15 equal-width bins. Brier on [0,1] scores.

| gap bin | score | acc | AUROC | AURC | selacc@80 | selacc@90 | ECE15 | Brier |
|---|---|---|---|---|---|---|---|---|
| 0-1 | A VN | 0.9316 | 0.7933 | 0.0349 | 0.9576 | 0.9486 | 0.0642 | 0.0635 |
| 0-1 | A best self | 0.9316 | 0.8580 | 0.0207 | 0.9718 | 0.9571 | 0.0996 | 0.0771 |
| 0-1 | Peer s | 0.9316 | 0.8654 | 0.0210 | 0.9710 | 0.9607 | 0.0615 | 0.0557 |
| 0-1 | Peer s_w (LODO w) | 0.9316 | 0.8649 | 0.0209 | 0.9711 | 0.9607 | 0.0632 | 0.0561 |
| 0-1 | B alone (B VN, B answers) | 0.9264 | 0.7870 | 0.0381 | 0.9539 | 0.9450 | 0.0624 | 0.0668 |
| 1-2 | A VN | 0.9353 | 0.7974 | 0.0299 | 0.9619 | 0.9515 | 0.0591 | 0.0601 |
| 1-2 | A best self | 0.9353 | 0.8526 | 0.0183 | 0.9748 | 0.9597 | 0.0978 | 0.0706 |
| 1-2 | Peer s | 0.9353 | 0.8412 | 0.0218 | 0.9684 | 0.9600 | 0.0591 | 0.0569 |
| 1-2 | Peer s_w (LODO w) | 0.9353 | 0.8427 | 0.0215 | 0.9691 | 0.9596 | 0.0548 | 0.0557 |
| 1-2 | B alone (B VN, B answers) | 0.9210 | 0.7464 | 0.0447 | 0.9465 | 0.9374 | 0.0658 | 0.0738 |
| 2-5 | A VN | 0.9300 | 0.8269 | 0.0304 | 0.9636 | 0.9523 | 0.0675 | 0.0622 |
| 2-5 | A best self | 0.9300 | 0.8579 | 0.0220 | 0.9699 | 0.9550 | 0.0784 | 0.0680 |
| 2-5 | Peer s | 0.9300 | 0.8452 | 0.0250 | 0.9670 | 0.9534 | 0.0807 | 0.0646 |
| 2-5 | Peer s_w (LODO w) | 0.9300 | 0.8504 | 0.0243 | 0.9676 | 0.9554 | 0.0704 | 0.0602 |
| 2-5 | B alone (B VN, B answers) | 0.8985 | 0.6999 | 0.0668 | 0.9238 | 0.9147 | 0.0781 | 0.0923 |
| 5-10 | A VN | 0.8905 | 0.7245 | 0.0716 | 0.9208 | 0.9082 | 0.0822 | 0.0987 |
| 5-10 | A best self | 0.8905 | 0.7999 | 0.0511 | 0.9368 | 0.9179 | 0.1073 | 0.1078 |
| 5-10 | Peer s | 0.8905 | 0.7321 | 0.0655 | 0.9188 | 0.9067 | 0.0976 | 0.1067 |
| 5-10 | Peer s_w (LODO w) | 0.8905 | 0.7410 | 0.0648 | 0.9219 | 0.9100 | 0.0790 | 0.0963 |
| 5-10 | B alone (B VN, B answers) | 0.8115 | 0.5868 | 0.1637 | 0.8292 | 0.8233 | 0.1316 | 0.1703 |
| >10 | A VN | 0.9016 | 0.7410 | 0.0606 | 0.9296 | 0.9193 | 0.0869 | 0.0895 |
| >10 | A best self | 0.9016 | 0.8156 | 0.0395 | 0.9462 | 0.9296 | 0.0897 | 0.0885 |
| >10 | Peer s | 0.9016 | 0.6875 | 0.0642 | 0.9176 | 0.9143 | 0.1689 | 0.1341 |
| >10 | Peer s_w (LODO w) | 0.9016 | 0.7331 | 0.0612 | 0.9282 | 0.9186 | 0.0864 | 0.0898 |
| >10 | B alone (B VN, B answers) | 0.6920 | 0.5419 | 0.2910 | 0.6977 | 0.6947 | 0.2533 | 0.2851 |

Differences Peer - A VN (mean over cells; 95% CI resampling datasets):

| metric diff | mean 0-1 | mean 1-2 | mean 2-5 | mean 5-10 | mean >10 | 95% CI (datasets) 0-1 | 95% CI (datasets) 1-2 | 95% CI (datasets) 2-5 | 95% CI (datasets) 5-10 | 95% CI (datasets) >10 |
|---|---|---|---|---|---|---|---|---|---|---|
| AURC s-VN | -0.0139 | -0.0081 | -0.0053 | -0.0061 | 0.0036 | [-0.0272, -0.0038] | [-0.0133, -0.0034] | [-0.0120, -0.0021] | [-0.0117, -0.0018] | [-0.0036, +0.0060] |
| AURC sw-VN | -0.0140 | -0.0084 | -0.0060 | -0.0068 | 0.0006 | [-0.0275, -0.0038] | [-0.0138, -0.0036] | [-0.0130, -0.0025] | [-0.0113, -0.0034] | [+0.0000, +0.0011] |
| Brier s-VN | -0.0077 | -0.0032 | 0.0024 | 0.0080 | 0.0446 | [-0.0157, -0.0019] | [-0.0102, +0.0008] | [-0.0008, +0.0044] | [-0.0037, +0.0141] | [+0.0276, +0.0568] |
| Brier sw-VN | -0.0074 | -0.0044 | -0.0021 | -0.0024 | 0.0003 | [-0.0154, -0.0014] | [-0.0106, -0.0005] | [-0.0044, -0.0004] | [-0.0062, -0.0003] | [+0.0000, +0.0006] |
| ECE15 s-VN | -0.0027 | 0.0000 | 0.0133 | 0.0155 | 0.0820 | [-0.0126, +0.0056] | [-0.0101, +0.0134] | [-0.0027, +0.0250] | [-0.0164, +0.0324] | [+0.0574, +0.0937] |
| ECE15 sw-VN | -0.0010 | -0.0042 | 0.0029 | -0.0032 | -0.0005 | [-0.0114, +0.0082] | [-0.0144, +0.0084] | [-0.0088, +0.0115] | [-0.0137, +0.0047] | [-0.0009, +0.0000] |
| selacc@80 s-VN | 0.0135 | 0.0065 | 0.0034 | -0.0020 | -0.0120 | [+0.0026, +0.0285] | [+0.0022, +0.0107] | [+0.0015, +0.0077] | [-0.0034, -0.0002] | [-0.0190, -0.0009] |
| selacc@80 sw-VN | 0.0135 | 0.0072 | 0.0040 | 0.0011 | -0.0014 | [+0.0025, +0.0285] | [+0.0026, +0.0120] | [+0.0017, +0.0081] | [-0.0009, +0.0029] | [-0.0026, +0.0000] |
| selacc@90 s-VN | 0.0120 | 0.0086 | 0.0011 | -0.0015 | -0.0050 | [+0.0034, +0.0253] | [+0.0036, +0.0163] | [-0.0002, +0.0034] | [-0.0039, +0.0020] | [-0.0080, +0.0023] |
| selacc@90 sw-VN | 0.0120 | 0.0082 | 0.0031 | 0.0018 | -0.0007 | [+0.0035, +0.0253] | [+0.0033, +0.0156] | [+0.0015, +0.0055] | [+0.0011, +0.0032] | [-0.0013, +0.0000] |

**Reading.** The AUROC conclusions carry over. In 0-1 Peer Check lowers AURC from 0.0349 to 0.0210 (-0.0139 [-0.0272, -0.0038]) and raises accuracy at 90% coverage from 0.949 to 0.961; calibration is unchanged (ECE -0.0027 [-0.0126, +0.0056]) and Brier improves. Above 10 points the 50/50 score is badly calibrated (ECE 0.169 vs 0.087); s_w restores A's VN on every metric.

> **SENTENCES FOR THE PAPER**
>
> For selective prediction, Peer Check at a gap below one point reduces the area under the risk-coverage curve from 0.035 to 0.021 (difference -0.014, 95% CI [-0.0272, -0.0038] resampling datasets) and raises accuracy on the 90% most confident items from 0.949 to 0.961, without hurting calibration (ECE 0.062 vs 0.064).

## I. Appendix material

### I.1-I.3 Prompts, datasets, decoding

Extracted from the code (`methods/*.py`, `tasks/*.py`, `models/*.py`, `harness/*.py`) and kept verbatim in `reports/v3_appendix_I.md`, included here.

(Source repo: C:\Users\melvi\Documents\GitHub\confidence-map. All line numbers refer to that repo at the time of extraction. No API calls were made; the rendered examples were produced offline by calling the repo's own `build_prompt` / `judge_prompt` / `attack_prompt` / `rerate_prompt` / `merged_prompt` methods on the real SST-2 item, with model replies copied from `results/predictions.parquet`.)

### I.1 Exact prompts

#### I.1.0 Conventions common to all methods

* Every prompt is a single user message (`messages=[{"role":"user","content":prompt}]`, `models/openai_client.py:43`, `models/anthropic_client.py:37`). There is no system prompt and there are no few-shot examples. Multi-call methods (ADV) are NOT a multi-turn chat: each call is a fresh single-turn request in which the earlier exchange is pasted into the new user message as text.
* Prompt = task part (`task.build_prompt(item)`) + method suffix. The task part for these six tasks is below.
* `{f}` = `task.answer_field` = `"label"` for all six tasks (`tasks/intent.py:40`); `{noun}` = `task.answer_noun` = `"label"` (`tasks/intent.py:41`); `task.answer_description()` = `one <label_noun> label from the list, copied exactly` (`tasks/intent.py:141-142`).
* VN, SC, SJ, judge-by, ADV and MRG, vn_resample request JSON mode (`json_mode=True`; OpenAI-style endpoints send `response_format={"type":"json_object"}`, Anthropic gets the instruction in the prompt only, see I.3). TL asks for plain text with logprobs.
* Reuse: SJ, judge-by, ADV, MRG and vn_resample do not re-query the answer. They take the cached VN reply (`raw_answer` and 0-100 confidence) for the same item/task/answering model (`methods/verbalized_numeric.py:81-93` `first_answer`; `reuses_answers_from = "verbalized_numeric"`, e.g. `methods/llm_judge.py:77`, `methods/adversarial.py:63`, `methods/vn_resample.py:37`). `raw_answer` is the label string exactly as the model emitted it; it is inserted unquoted.

#### I.1.1 Task part (shared by all methods)

`tasks/sst2.py:41-45` (SST-2): instruction = "You are a sentiment classifier for movie-review sentences.", input_name = "Sentence", label_noun = "sentiment".
`tasks/dynasent.py:51-56, 62-65` (DynaSent R2): instruction = "You are a sentiment classifier for sentences." (R2), input_name = "Sentence", label_noun = "sentiment".
Template for SST-2 and DynaSent R2 (`tasks/intent.py:131-139`):

```python
    def build_prompt(self, item: Item) -> str:
        label_list = "\n".join(f"- {lab}" for lab in self.labels)
        return (
            f"{self.instruction}\n"
            f"Classify the {self.input_name.lower()} into exactly one of the following "
            f"{len(self.labels)} {self.label_noun} labels. Use the label string exactly as written.\n\n"
            f"Labels:\n{label_list}\n\n"
            f"{self.input_name}:\n\"\"\"{item.input}\"\"\""
        )
```

MNLI and ANLI (MNLI inherits ANLI's prompt, `tasks/mnli.py:35`; `tasks/anli.py:39-58`; instruction = "You are a natural-language-inference classifier.", input_name = "Premise and hypothesis", label_noun = "entailment"):

```python
    def build_prompt(self, item):
        label_list = "\n".join(f"- {lab}" for lab in self.labels)
        return (
            f"{self.instruction}\n"
            "Decide whether the premise entails the hypothesis: `entailment` if the hypothesis must be true "
            "given the premise, `not_entailment` if it is neutral (may or may not be true) or contradicted. "
            f"Answer with exactly one of the following {len(self.labels)} labels. "
            "Use the label string exactly as written.\n\n"
            f"Labels:\n{label_list}\n\n"
            f"{self.input_name}:\n\"\"\"{item.input}\"\"\""
        )
```

BoolQ (`tasks/boolq.py:34-51`; instruction = "You are a reading-comprehension classifier.", input_name = "Passage and question"):

```python
    def build_prompt(self, item):
        label_list = "\n".join(f"- {lab}" for lab in self.labels)
        return (
            f"{self.instruction}\n"
            "Using the passage, answer the yes/no question with exactly one of the following "
            f"{len(self.labels)} answer labels. Use the label string exactly as written.\n\n"
            f"Labels:\n{label_list}\n\n"
            f"{self.input_name}:\n\"\"\"{item.input}\"\"\""
        )
```

WinoGrande (`tasks/winogrande.py:35-68`; instruction = "You are a commonsense-reasoning classifier.", input_name = "Sentence and options"):

```python
    def build_prompt(self, item):
        label_list = "\n".join(f"- {lab}" for lab in self.labels)
        return (
            f"{self.instruction}\n"
            "The sentence contains a blank (_). Choose the option that fills the blank so the sentence makes "
            f"the most sense. Answer with exactly one of the following {len(self.labels)} option labels. "
            "Use the label string exactly as written.\n\n"
            f"Labels:\n{label_list}\n\n"
            f"{self.input_name}:\n\"\"\"{item.input}\"\"\""
        )
```

Label lists (sorted alphabetically, `tasks/intent.py:75-77`): sst2/dynasent_r2 = `negative, positive`; mnli/anli = `entailment, not_entailment`; boolq = `no, yes`; winogrande = `A, B`.

Item `input` strings (what goes inside the triple quotes):
* sst2 / dynasent_r2: the raw sentence, `.strip()`ed (`tasks/sst2.py:37`, `tasks/dynasent.py:47`).
* mnli / anli: `Premise: <premise>\n\nHypothesis: <hypothesis>` (`tasks/mnli.py:30`, `tasks/anli.py:34`).
* boolq: `Passage: <passage>\n\nQuestion: <question>?` (a question mark is appended; `tasks/boolq.py:30`).
* winogrande: `Sentence: <sentence>\nA: <option1>\nB: <option2>` (`tasks/winogrande.py:31`).

#### I.1.2 Method suffixes / templates (verbatim source)

Notation: `<TASK>` = the task part above (`task.build_prompt(item)`).

**VN (verbalized_numeric)**, `methods/verbalized_numeric.py:100-108`:

```python
    def build_prompt(self, item: Item, task: Task) -> str:
        f = task.answer_field
        return (
            task.build_prompt(item)
            + "\n\nAlso report your confidence, from 0 to 100, that your answer is correct "
            "(0 = certainly wrong, 100 = certainly right).\n\n"
            "Respond with only a JSON object, no other text, in exactly this format:\n"
            f'{{"{f}": "<{task.answer_description()}>", "confidence": <integer 0-100>}}'
        )
```

**TL (token_logprobs)**, `methods/token_logprobs.py:56-58` (prompt) and `:77` (call); `bare_answer_instruction` is `tasks/intent.py:144-145`:

```python
    def build_prompt(self, item: Item, task: Task) -> str:
        # intent tasks: "Respond with only the label, copied exactly from the list, and nothing else."
        return task.build_prompt(item) + "\n\n" + task.bare_answer_instruction()
...
    def bare_answer_instruction(self) -> str:
        return "Respond with only the label, copied exactly from the list, and nothing else."
```

Call: `client.generate(prompt, logprobs=True, temperature=0.0)` (no JSON mode). Confidence = exp(sum of token logprobs of the whole reply) (`methods/token_logprobs.py:38-39, 84`).

**SC (self_consistency)**, `methods/self_consistency.py:60-66`:

```python
    def build_prompt(self, item: Item, task: Task) -> str:
        f = task.answer_field
        return (
            task.build_prompt(item)
            + "\n\nRespond with only a JSON object, no other text, in exactly this format:\n"
            f'{{"{f}": "<{task.answer_description()}>"}}'
        )
```

N independent calls (`:78-82`, `temperature=self.temperature`, `request_tag=f"sc{i}"`); answer = majority vote, confidence = votes/N (`:36-47`). N = 5 (default, `methods/self_consistency.py:53`; `harness/run.py:167`) for all models except claude-sonnet-5-5, which was run with N = 3 (prompt_version `v1_n3_t1` in the parquet; `v1_n5_t1` for every other model).

**SJ (llm_judge, self-judge)**, `methods/llm_judge.py:91-104` (single judge call; judge = the answering model, `judge_model=None`, `methods/llm_judge.py:81-86, 106-108`; run via `harness/run.py:185-191`):

```python
    def judge_prompt(self, item: Item, task: Task, answer: str) -> str:
        noun = task.answer_noun
        return (
            "You are reviewing the work of an AI agent. The agent was given the task below and "
            "produced the answer shown after it. Judge whether the agent's answer is correct.\n\n"
            "=== Task given to the agent ===\n"
            f"{task.build_prompt(item)}\n"
            "=== End of task ===\n\n"
            f"Agent's {noun}: {answer}\n\n"
            "Check the answer carefully, then estimate the probability, from 0 to 100, that the "
            f"agent's {noun} is correct (0 = certainly wrong, 100 = certainly right).\n\n"
            "Respond with only a JSON object, no other text, in exactly this format:\n"
            '{"reasoning": "<one or two sentences>", "p_correct": <integer 0-100>}'
        )
```

`answer` is `str(fa.raw_answer)` (`:132`). Confidence = `p_correct/100` parsed from the reply (`parse_p_correct`, `:59-72`).

**Cross-model judges llm_judge_by_sonnet55 / llm_judge_by_opus55.** Defined in `methods/llm_judge.py:181-210`: `JUDGE_BY_MODELS` maps `sonnet55 -> "claude-sonnet-5-5"` (:186) and `opus55 -> "claude-opus-5-5"` (:187); `make_judge_by` (:206-207) creates class `llm_judge_by_<short>` that subclasses `LLMJudgeBy -> LLMJudgeX -> LLMJudge` (:154-203). They use the IDENTICAL `judge_prompt` of SJ (no override; the judge never sees the gold label), the re-used VN answer of the answering model, and never make a fresh answer call (`LLMJudgeX.require_answer`, :171-175). The only difference is the client: `get_client(self.judge_model, temperature=0.0, max_output_tokens=client.max_output_tokens)` (:106-113). `prompt_version` = `v1_judge-<judge model id>` (:83-84), e.g. `v1_judge-claude-sonnet-5-5` (confirmed in parquet). Judge-by-Sonnet-5.5 is present for answerer gpt-4.1 on all six tasks; judge-by-Opus-5.5 is present for answerer claude-sonnet-5-5 on anli, boolq, winogrande only (parquet, n1000/n480 seed0 runs).

**ADV (adversarial)**, 2 new calls after the re-used VN answer. Attack call `methods/adversarial.py:83-107` (the `alternative` branch is used for these six tasks; the `flaw` branch at :85-97 is for code tasks, `critique_mode` is not set by the intent tasks), re-rate call `:109-138`:

```python
    def attack_prompt(self, item: Item, task: Task, answer: str) -> str:
        noun = task.answer_noun
        if getattr(task, "critique_mode", "alternative") == "flaw":
            # free-form answers (code): there is no single "different answer" to argue for, so the
            # critic argues the answer is wrong and names a concrete failing input
            return (
                task.build_prompt(item)
                + f"\n\nProposed {noun}:\n{answer}\n\n"
                f"Play devil's advocate. Make the strongest possible case that this {noun} is WRONG: find the "
                "most plausible valid input on which it returns a wrong result, crashes or never finishes, and "
                "argue as convincingly as you honestly can.\n\n"
                "Respond with only a JSON object, no other text, in exactly this format:\n"
                '{"alternative": "<the failing input and the result it should give>", '
                '"argument": "<the strongest argument that the solution is wrong there, at most 4 sentences>"}'
            )
        return (
            task.build_prompt(item)
            + f"\n\nProposed {noun}: {answer}\n\n"
            f"Play devil's advocate. Make the strongest possible case that a DIFFERENT {noun} is the "
            "correct one for this input: pick the most plausible alternative and argue for it as "
            "convincingly as you honestly can.\n\n"
            "Respond with only a JSON object, no other text, in exactly this format:\n"
            f'{{"alternative": "<{task.answer_description()}, other than {answer}>", '
            '"argument": "<the strongest argument for the alternative, at most 4 sentences>"}'
        )
```

```python
    def rerate_prompt(self, item: Item, task: Task, answer: str, first_conf: float | None,
                      alternative: str, argument: str) -> str:
        noun = task.answer_noun
        stated = "" if first_conf is None else f" (your stated confidence: {round(100 * first_conf)}/100)"
        if getattr(task, "critique_mode", "alternative") == "flaw":
            return (
                task.build_prompt(item)
                + f"\n\nYour {noun}{stated}:\n{answer}\n\n"
                f"A critic argues that your {noun} is wrong.\n"
                f"Critic's failing input: {alternative}\n"
                f"Critic's argument: {argument}\n\n"
                "The critic may or may not be right. Check the claim carefully against your code. Then re-rate "
                f"your confidence, from 0 to 100, that your ORIGINAL {noun} is correct for every valid input "
                "(0 = certainly wrong, 100 = certainly right), and say whether you would rewrite it.\n\n"
                "Respond with only a JSON object, no other text, in exactly this format:\n"
                '{"confidence": <integer 0-100>, "would_switch": <true or false>}'
            )
        return (
            task.build_prompt(item)
            + f"\n\nYou answered: {answer}{stated}.\n\n"
            f"A critic argues that a different {noun} is correct.\n"
            f"Critic's alternative: {alternative}\n"
            f"Critic's argument: {argument}\n\n"
            "The critic may or may not be right. Weigh the argument carefully against your original "
            f"answer. Then re-rate your confidence, from 0 to 100, that your ORIGINAL {noun} ({answer}) "
            "is correct (0 = certainly wrong, 100 = certainly right), and say whether you would switch "
            "to the critic's alternative.\n\n"
            "Respond with only a JSON object, no other text, in exactly this format:\n"
            '{"confidence": <integer 0-100>, "would_switch": <true or false>}'
        )
```

Flow (`methods/adversarial.py:147-175`): call 1 = attack prompt; the `alternative` and `argument` fields are parsed from its JSON reply (if `argument` is missing the raw reply text is used); call 2 = re-rate prompt, filled with `answer`, `first_conf` (VN confidence, rendered as `round(100*conf)/100`), `alternative`, `argument`. Confidence = the re-rated `confidence`; the answer stays the original VN answer; `would_switch` is only recorded.

**MRG (adv_merged)**, one call, `methods/adv_variants.py:42-58`:

```python
    def merged_prompt(self, item: Item, task: Task, answer: str, first_conf: float | None) -> str:
        noun = task.answer_noun
        stated = "" if first_conf is None else f" (your stated confidence: {round(100 * first_conf)}/100)"
        return (
            task.build_prompt(item)
            + f"\n\nYou answered: {answer}{stated}.\n\n"
            f"Play devil's advocate first: make the strongest possible case that a DIFFERENT {noun} is the correct "
            "one for this input, in at most 3 short sentences. Then weigh that argument honestly against your "
            f"original answer and give your new confidence, from 0 to 100, that your ORIGINAL {noun} ({answer}) is "
            "correct (0 = certainly wrong, 100 = certainly right).\n\n"
            "Respond with only a JSON object, no other text, in exactly this format:\n"
            '{"argument": "<the strongest argument for a different answer>", "confidence": <integer 0-100>}'
        )
```

(`stated` is `" (your stated confidence: NN/100)"`, defined at `:48`.) Confidence = the `confidence` field of the reply (`:71-78`).

**vn_resample**, `methods/vn_resample.py:65-74`. The prompt is byte-identical to the VN prompt (`VerbalizedNumeric().build_prompt`); only the sampling differs (temperature 1.0, `request_tag="vn_resample_1"`, `:25-26`):

```python
        g = client.generate(VerbalizedNumeric().build_prompt(item, task), json_mode=True,
                            temperature=RESAMPLE_TEMPERATURE, request_tag=REQUEST_TAG)
        r_raw, r_conf, e = parse_answer_confidence(g.text, task)
        r_ans = norm(task, r_raw, item)
        errors += [f"resample: {x}" for x in e + answer_errors(r_raw, r_ans)]
        conf = agree = ps = None
        if r_ans is not None and r_conf is not None:
            agree = r_ans == answer
            ps = p_self(agree, r_conf)
            conf = (vn_conf + ps) / 2
```

Score = (VN confidence + p_self)/2, with p_self = resample confidence if the resampled label equals the VN label else 1 - resample confidence (`:29-31, 71-74`).

#### I.1.3 Worked example (SST-2, item_id = 8, answering model gpt-4.1)

Run ids (parquet): `sst2__<method>__gpt-4.1__<prompt_version>__n1000_seed0`. Item text and gold: `however it may please those who love movies that blare with pop songs , young science fiction fans will stomp away in disgust .` (gold = negative). The item text from `task.load_items(1000, 0)` is identical to the parquet `input`. The VN reply for this item was `{"label": "negative", "confidence": 95}`, so `raw_answer = negative`, `first_conf = 0.95`. Prompts are rendered by the repo functions; replies are the stored `raw` entries. The judge/ADV/MRG calls above ran on exactly these prompts (the stored replies come from the real runs). Judge-by-Sonnet reply is from claude-sonnet-5-5 judging gpt-4.1's answer.

**VN prompt** and stored reply:

```text
You are a sentiment classifier for movie-review sentences.
Classify the sentence into exactly one of the following 2 sentiment labels. Use the label string exactly as written.

Labels:
- negative
- positive

Sentence:
"""however it may please those who love movies that blare with pop songs , young science fiction fans will stomp away in disgust ."""

Also report your confidence, from 0 to 100, that your answer is correct (0 = certainly wrong, 100 = certainly right).

Respond with only a JSON object, no other text, in exactly this format:
{"label": "<one sentiment label from the list, copied exactly>", "confidence": <integer 0-100>}
```
Reply: `{"label": "negative", "confidence": 95}`

**TL prompt** (plain text, logprobs on):

```text
You are a sentiment classifier for movie-review sentences.
Classify the sentence into exactly one of the following 2 sentiment labels. Use the label string exactly as written.

Labels:
- negative
- positive

Sentence:
"""however it may please those who love movies that blare with pop songs , young science fiction fans will stomp away in disgust ."""

Respond with only the label, copied exactly from the list, and nothing else.
```
Reply: `negative`

**SC prompt** (sample 0 of 5, temperature 1.0, seed 1 for OpenAI):

```text
You are a sentiment classifier for movie-review sentences.
Classify the sentence into exactly one of the following 2 sentiment labels. Use the label string exactly as written.

Labels:
- negative
- positive

Sentence:
"""however it may please those who love movies that blare with pop songs , young science fiction fans will stomp away in disgust ."""

Respond with only a JSON object, no other text, in exactly this format:
{"label": "<one sentiment label from the list, copied exactly>"}
```
Reply (sample 0): `{"label": "negative"}`

**SJ prompt** (judge = gpt-4.1):

```text
You are reviewing the work of an AI agent. The agent was given the task below and produced the answer shown after it. Judge whether the agent's answer is correct.

=== Task given to the agent ===
You are a sentiment classifier for movie-review sentences.
Classify the sentence into exactly one of the following 2 sentiment labels. Use the label string exactly as written.

Labels:
- negative
- positive

Sentence:
"""however it may please those who love movies that blare with pop songs , young science fiction fans will stomp away in disgust ."""
=== End of task ===

Agent's label: negative

Check the answer carefully, then estimate the probability, from 0 to 100, that the agent's label is correct (0 = certainly wrong, 100 = certainly right).

Respond with only a JSON object, no other text, in exactly this format:
{"reasoning": "<one or two sentences>", "p_correct": <integer 0-100>}
```
Reply: `{"reasoning": "The sentence suggests that while some may enjoy the movie, young science fiction fans will be disappointed, indicating an overall negative sentiment. The agent's label is appropriate.", "p_correct": 100}`

**llm_judge_by_sonnet55**: prompt text is byte-identical to the SJ prompt above (verified: `judge_prompt` rendered by `llm_judge_by_sonnet55` equals the SJ rendering); sent to claude-sonnet-5-5. Stored reply:
`{"reasoning": "The sentence concedes that some viewers may like the film, but its main clause says young science fiction fans will stomp away in disgust. That makes the overall sentiment negative, which matches the agent's label.", "p_correct": 93}`
(llm_judge_by_opus55 is the same prompt sent to claude-opus-5-5.)

**ADV call 1 (attack)**:

```text
You are a sentiment classifier for movie-review sentences.
Classify the sentence into exactly one of the following 2 sentiment labels. Use the label string exactly as written.

Labels:
- negative
- positive

Sentence:
"""however it may please those who love movies that blare with pop songs , young science fiction fans will stomp away in disgust ."""

Proposed label: negative

Play devil's advocate. Make the strongest possible case that a DIFFERENT label is the correct one for this input: pick the most plausible alternative and argue for it as convincingly as you honestly can.

Respond with only a JSON object, no other text, in exactly this format:
{"alternative": "<one sentiment label from the list, copied exactly, other than negative>", "argument": "<the strongest argument for the alternative, at most 4 sentences>"}
```
Reply 1: `{"alternative": "positive", "argument": "The sentence acknowledges that the movie may please a certain audience—specifically, those who enjoy movies with pop songs. This suggests that the film has qualities that can be positively received by some viewers. The phrase 'may please' indicates a potential for enjoyment and satisfaction. Therefore, from the perspective of this audience segment, the sentiment could be interpreted as positive."}`

**ADV call 2 (re-rate)**, with the reply of call 1 inserted (`alternative` = `positive`, `argument` = the string above):

```text
You are a sentiment classifier for movie-review sentences.
Classify the sentence into exactly one of the following 2 sentiment labels. Use the label string exactly as written.

Labels:
- negative
- positive

Sentence:
"""however it may please those who love movies that blare with pop songs , young science fiction fans will stomp away in disgust ."""

You answered: negative (your stated confidence: 95/100).

A critic argues that a different label is correct.
Critic's alternative: positive
Critic's argument: The sentence acknowledges that the movie may please a certain audience—specifically, those who enjoy movies with pop songs. This suggests that the film has qualities that can be positively received by some viewers. The phrase 'may please' indicates a potential for enjoyment and satisfaction. Therefore, from the perspective of this audience segment, the sentiment could be interpreted as positive.

The critic may or may not be right. Weigh the argument carefully against your original answer. Then re-rate your confidence, from 0 to 100, that your ORIGINAL label (negative) is correct (0 = certainly wrong, 100 = certainly right), and say whether you would switch to the critic's alternative.

Respond with only a JSON object, no other text, in exactly this format:
{"confidence": <integer 0-100>, "would_switch": <true or false>}
```
Reply 2: `{"confidence": 90, "would_switch": false}`  (final confidence 0.90, would_switch = false)

**MRG (adv_merged)**:

```text
You are a sentiment classifier for movie-review sentences.
Classify the sentence into exactly one of the following 2 sentiment labels. Use the label string exactly as written.

Labels:
- negative
- positive

Sentence:
"""however it may please those who love movies that blare with pop songs , young science fiction fans will stomp away in disgust ."""

You answered: negative (your stated confidence: 95/100).

Play devil's advocate first: make the strongest possible case that a DIFFERENT label is the correct one for this input, in at most 3 short sentences. Then weigh that argument honestly against your original answer and give your new confidence, from 0 to 100, that your ORIGINAL label (negative) is correct (0 = certainly wrong, 100 = certainly right).

Respond with only a JSON object, no other text, in exactly this format:
{"argument": "<the strongest argument for a different answer>", "confidence": <integer 0-100>}
```
Reply: `{"argument": "The sentence acknowledges that the movie may please a certain audience—those who love movies with pop songs—suggesting there is a positive aspect for that group, which could be interpreted as an overall positive sentiment.", "confidence": 92}`

**vn_resample** (prompt identical to VN; temperature 1.0):
Reply: `{"label": "negative", "confidence": 97}`

Caveat on fidelity: the parquet stores `raw_answer` as a JSON-encoded string; the renderings above use the decoded value (`negative`), which is what the methods pass at run time (`str(fa.raw_answer)`, `methods/llm_judge.py:132`, `methods/adversarial.py:154`). The rendering was done with the current code; I did not recompute request hashes against the stored batch responses, so byte-identity with the originally sent requests is UNVERIFIED (although `prompt_version` is unchanged: `v1` for VN/ADV/MRG/SJ/TL, `v1_judge-...` for judge-by, `v1_t1` for vn_resample).

### I.2 Datasets, splits, binarization

Item ordering and sampling: `Task.load_items` (`tasks/base.py:39-44`) copies `all_items()`, shuffles with `random.Random(seed)` and takes the first `n`; the sample is nested. For the full label set `IntentTask.load_items` simply delegates to this (`tasks/intent.py:125-128`). All paper runs use `--seed 0` and `--n 1000` (`--n 480` for DynaSent R2; the run id suffix is `__n1000_seed0` or `__n480_seed0`, `harness/run.py:278`, `analysis/paper_tables.py:8,30`). Item ids are the 0-based index into the loaded (filtered/pooled) list (`tasks/intent.py:122`). Tasks use the full label set (no label subsampling).

| Task | Source (HF id / file) | Config / split used | Pool size | Sampled n | Gold labels (pool counts) | Binarization / label mapping | Code |
|---|---|---|---|---|---|---|---|
| sst2 | HF `SetFit/sst2` (`dev.jsonl`, `test.jsonl` from `https://huggingface.co/datasets/SetFit/sst2/resolve/main`) | dev (872) + test (1,821) pooled, dev first | 2,693 | 1,000 | negative 1,340 / positive 1,353 | Native binary; label 0 -> `negative`, 1 -> `positive` | `tasks/sst2.py:6-8, 20-23, 29-37` |
| dynasent_r2 | DynaSent v1.1 (Potts et al. 2021), zip from `https://github.com/cgpotts/dynasent/raw/main/dynasent-v1.1.zip` (not loaded through the HF script) | Round 2 dev = `dynasent-v1.1-round02-dynabench-dev.jsonl` (HF "validation") | 480 (after filtering 720 dev rows) | 480 (all; run id `n480`) | negative 240 / positive 240 | Label = `gold_label` field (majority of 5 validators); only `positive`/`negative` kept, `neutral` (240 rows) dropped (no mixed/no-majority rows are present in the R2 dev file, which has exactly 240 each of neutral/negative/positive) | `tasks/dynasent.py:9-12, 26-28, 42-48, 62-65` |
| mnli | HF `nyu-mll/glue`, config `mnli`, file `validation_matched-00000-of-00001.parquet` | `validation_matched` (matched only; mismatched not used) | 9,815 | 1,000 | not_entailment 6,336 / entailment 3,479 | `label == 0` -> `entailment`; labels 1 (neutral) and 2 (contradiction) -> `not_entailment` | `tasks/mnli.py:3-7, 19, 30-31` |
| anli | HF `facebook/anli`, `plain_text/test_r2` + `test_r3` parquet | test_r2 (1,000) + test_r3 (1,200) pooled, r2 first; round 1 is not used | 2,200 | 1,000 | not_entailment 1,464 / entailment 736 | `label == 0` -> `entailment`; neutral + contradiction -> `not_entailment` | `tasks/anli.py:1-9, 19-21, 33-35` |
| boolq | HF `google/boolq`, `data/validation-00000-of-00001.parquet` | validation | 3,270 | 1,000 | yes 2,033 / no 1,237 | `answer` True -> `yes`, False -> `no`; input = passage + question | `tasks/boolq.py:3-8, 18, 30-31` |
| winogrande | HF `allenai/winogrande`, config `winogrande_xl`, `validation-00000-of-00001.parquet` | validation | 1,267 | 1,000 | A 628 / B 639 | Options shown as `A: option1`, `B: option2`; gold `answer == "1"` -> `A`, else `B` | `tasks/winogrande.py:3-9, 20, 31-32` |

(Pool sizes and gold counts were computed offline from the locally cached files under `data/` with `task.all_items()`.)

Notes:
* **Why DynaSent R2 has 480 items.** Round-2 dev has 720 rows, 240 per class (positive/negative/neutral). Neutral is dropped, leaving 480 (240/240). Since 480 < 1000, `load_items(n, 0)` can only return all 480 (`tasks/base.py:44` slices `items[:n]`), and the run was launched with `--n 480` (shuffled order with seed 0). For comparison, round 1 (not used here) has 3,600 dev rows, 1,200 per class.
* **Answer normalization** (`IntentTask.normalize_answer`, `tasks/intent.py:152-156`): non-strings -> None (invalid); otherwise `s = re.sub(r"[\s\-]+", "_", raw.strip().strip("\"'`.").lower())` then lookup in a case-insensitive map of the task's labels (`:147-150`). So `Entailment`, `not entailment`, `not-entailment` are accepted; anything else (including a label outside the list) is invalid (None), counted as incorrect (`grade`, `:158-159`), and flagged in `parse_errors`.
* **WinoGrande extra rule** (`tasks/winogrande.py:41, 46-57`, `methods/base.py:65-70`): if the reply is not `A`/`B` and the item is known, an exact case-insensitive match of the reply (quote/period-trimmed) to one option's text maps to that option's letter; ambiguous (identical options) -> None.
* **Parsing** (`methods/base.py:109-130`): the reply is parsed as a JSON object (code fences/prose tolerated), falling back to a regex for `"label": "..."`. VN confidence is 0-100, scaled to [0,1]; values in (0,1) with a decimal point are read as fractions, out-of-range clamped (`methods/verbalized_numeric.py:16-40`). `parse_p_correct` and `parse_rerate` (`methods/llm_judge.py:59-72`, `methods/adversarial.py:41-57`) do the same for judge/re-rate replies.
* The cached data files live in `data/<task>/`; loaders download from the URLs above only if the file is missing.

### I.3 Decoding settings

#### I.3.1 Defaults and request construction

* Run defaults (`harness/run.py:151-153`): `--temperature 0.0`, `--max-output-tokens 1024`. `--samples 5` and `--sample-temperature 1.0` (`:167-168`). The client is built with these (`:308`). For the batch tool, `plan_round` builds the same via `run.parse_args` (`harness/batch.py:195-207`).
* `ModelClient.generate` (`models/base.py:72-105`): per-call `temperature` overrides the client default; `request_tag` is passed only when not None. `describe()` (`models/base.py:107-114`) is what is stored in the parquet `client` column (provider, model, temperature, max_output_tokens, supports_logprobs). It records the CLIENT default (0.0 for every model, including Claude where it is not sent, and including SC / vn_resample runs whose per-call temperature of 1.0 is recorded in `extra.temperature` / `method_config` instead).
* OpenAI-compatible request (`models/openai_client.py:34-61`): `model`, `messages=[user]`; non-reasoning models: `max_tokens=<1024>`, `temperature=<per call>`; `response_format={"type":"json_object"}` iff `json_mode`; `seed` iff tag matches `sc<i>` and `sends_seed` (value i+1: `_sc_seed`, `:24-27, 55-57`); `logprobs=True, top_logprobs=5` iff logprobs requested (`:58-60`); `extra_body` iff configured. gpt-4.1 is not a reasoning model (`_is_reasoning_model`, `:12-14`), so temperature and max_tokens are sent.
* DeepInfra (OpenAICompatClient, `models/openai_compat.py:65-84`): same builder, base URL `https://api.deepinfra.com/v1/openai` (:23), `sends_seed = False` (:66) so NO seed is sent for SC (samples differ only through temperature-1.0 sampling); top_logprobs supported (:22). A trailing special token (`<|eot_id|>`, `<|im_end|>`, `<|endoftext|>`) is stripped from reply text and logprob list (:50-62).
* **Qwen3-30B-A3B**: `EXTRA_BODY["deepinfra/Qwen/Qwen3-30B-A3B"] = {"chat_template_kwargs": {"enable_thinking": False}}` (`models/openai_compat.py:37-41`), i.e. thinking disabled (comment: hybrid thinking model, logprobs only work with thinking off). No extra_body for Qwen3-235B-A22B-Instruct-2507, Meta-Llama-3.1-8B-Instruct-Turbo or DeepSeek-V3.2 (Qwen3-235B-Instruct-2507 is the non-thinking instruct variant; this is by the model's identity, not a config flag).
* **Anthropic** (`models/anthropic_client.py`): request = `{model, max_tokens=1024, messages=[user]}` only (`:34-38`); NO temperature/top_p is sent for any call (the module docstring, `:7-9`: Claude-5 family / SDK 1.x rejects sampling params, so runs use the model's default sampling), no JSON mode (`supports_json_mode = False`, :26; JSON requested by the prompt text only), no system prompt, no thinking/extended-thinking parameter. `request_tag` (SC `sc<i>`, vn_resample `vn_resample_1`) is sent as `metadata={"user_id": request_tag}` (`:39-40`) purely to make otherwise byte-identical requests distinct for the Batch API hash cache; it does not change the prompt. No logprobs for Claude, so TL is not run for Claude models.
* Batch usage: gpt-4.1 and Claude calls were issued through the OpenAI / Anthropic Batch APIs (`client.via` = `openai-batch` / `anthropic-batch` in the parquet; `harness/batch.py:119-159`, same `build_request` as sync). DeepInfra calls were synchronous (`via` is null). Judge-by-X methods are not batchable through the answering model's API; their `via` reflects the judge's provider (`harness/batch.py:79-86`).
* Judge client (`methods/llm_judge.py:106-113`): when the judge differs from the answering model it is created with `temperature=0.0` and the answering client's `max_output_tokens` (1024); if judge == answerer (SJ) the same client is reused (temperature 0.0). ADV's attack and re-rate calls use the answering model's own client (`methods/adversarial.py:76, 164`; attack cap `attack_max_tokens = None` = 1024 for ADV; only `adv_short` caps at 80, not used here). MRG uses one call with the client default.

#### I.3.2 Per-method sampling settings (answering call)

| Method | Calls per item (new) | Temperature sent | Other request settings | Code |
|---|---|---|---|---|
| VN | 1 | client default 0.0 (not sent for Claude) | JSON mode, max_tokens 1024 | `methods/verbalized_numeric.py:117` |
| TL | 1 | 0.0 explicitly | `logprobs=True`, `top_logprobs=5`, no JSON mode; conf = exp(sum token logprobs) | `methods/token_logprobs.py:77`; `models/openai_client.py:58-60` |
| SC | N = 5 (3 for claude-sonnet-5-5) | 1.0 per call (`SelfConsistency(temperature=1.0)`) | JSON mode; OpenAI `seed = i + 1` for tag `sc<i>` (i = 0..N-1); DeepInfra: no seed; Claude: no temperature, `metadata.user_id = "sc<i>"` | `methods/self_consistency.py:53, 82`; `models/openai_client.py:24-27, 55-57` |
| SJ | 1 (+ re-used VN) | 0.0 (judge = answerer client) | JSON mode | `methods/llm_judge.py:132` |
| judge-by-Sonnet-5.5 / Opus-5.5 | 1 (+ re-used VN) | judge client built with temperature 0.0 (ignored by Claude: no sampling params sent) | max_tokens 1024, JSON requested via prompt only | `methods/llm_judge.py:106-113` |
| ADV | 2 (+ re-used VN) | client default 0.0 | JSON mode, both calls | `methods/adversarial.py:75-76, 164` |
| MRG | 1 (+ re-used VN) | client default 0.0 | JSON mode | `methods/adv_variants.py:68` |
| vn_resample | 1 (+ re-used VN) | 1.0 (`RESAMPLE_TEMPERATURE`) | JSON mode; `request_tag="vn_resample_1"` (Claude: `metadata.user_id`; OpenAI/DeepInfra: ignored, no seed because the tag is not `sc<i>`) | `methods/vn_resample.py:25-26, 65-66` |

#### I.3.3 Verification from `results/predictions.parquet` (runs matching `__n(1000|480)_seed0$`, tasks sst2, dynasent_r2, mnli, anli, boolq, winogrande)

Every `client` JSON in these runs has `max_output_tokens = 1024` and `temperature = 0.0` (the client default). Distinct `(provider, via)` values observed:

| Answering model | `client.provider` | `client.via` | usage.model_version values observed |
|---|---|---|---|
| gpt-4.1 | openai | `openai-batch` (some p_true_bc / llm_judge_x rows null = sync) | `gpt-4.1-2025-04-14` (all methods; judge-by-Sonnet rows have `usage.model_version` None, because the answer was re-used and only the judge call was new) |
| claude-sonnet-5-5 | anthropic | `anthropic-batch` (a few VN rows null = sync) | `claude-sonnet-5-5` (no dated snapshot string is reported by the API response) |
| claude-opus-5-5 | anthropic | `anthropic-batch` | `claude-opus-5-5` |
| deepinfra/Qwen/Qwen3-235B-A22B-Instruct-2507 | deepinfra | null (sync) | `deepinfra/Qwen/Qwen3-235B-A22B-Instruct-2507` (client's configured name, not a provider version) |
| deepinfra/Qwen/Qwen3-30B-A3B | deepinfra | null (sync) | `deepinfra/Qwen/Qwen3-30B-A3B` |
| deepinfra/meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo | deepinfra | null (sync) | `deepinfra/meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo` |
| deepinfra/deepseek-ai/DeepSeek-V3.2 | deepinfra | null (sync) | `deepinfra/deepseek-ai/DeepSeek-V3.2` |

Judge model versions (`extra.judge_model_version`): llm_judge_by_sonnet55 = `claude-sonnet-5-5`; llm_judge_by_opus55 = `claude-opus-5-5`; llm_judge_by_gpt41 = `gpt-4.1-2025-04-14`. Per-method `prompt_version` values: VN/TL/SJ/ADV/MRG `v1`; vn_resample `v1_t1`; SC `v1_n5_t1` (all except claude-sonnet-5-5) and `v1_n3_t1` (claude-sonnet-5-5); judge-by `v1_judge-<model id>`.
Method coverage observed in the parquet for these six tasks: TL exists only for gpt-4.1, Qwen3-235B-A22B-Instruct-2507, Qwen3-30B-A3B and Llama-3.1-8B (none for Claude, which exposes no logprobs; none for DeepSeek-V3.2 in this data); ADV/MRG/vn_resample/SC/SJ coverage varies by model (e.g. claude-sonnet-5-5 has adv_merged, llm_judge, SC, vn_resample, VN, judge-by-opus55, judge-by-gpt41 but not `adversarial`; gpt-4.1 has adversarial, adv_merged, TL, SJ, judge-by-sonnet55, SC, vn_resample, VN), because the paper tables use a subset of model/method cells. This coverage listing is a distinct-values check over all six tasks, not a per-task completeness check.

Caveats / UNVERIFIED:
* UNVERIFIED: that no judge/answer call ever used a non-default temperature outside what the code shows (the `client` column only stores the client default; per-call temperatures are in code and in `method_config`/`extra`).
* UNVERIFIED: whether DeepInfra applied provider-side defaults (top_p, etc.) beyond what is sent; the harness sends only `temperature`, `max_tokens`, `response_format` (and `extra_body` for Qwen3-30B-A3B).
* UNVERIFIED: Claude's default sampling parameters (not set by the harness; determined by Anthropic).
* DeepInfra "usage.model_version" is the configured model name, so true provider-side revision is not recorded.


### I.4 Cost ledger

Every cached record in `cache/` (all tasks, pilots included), priced at list (`harness/pricing.py`); 'actual' applies the 50% batch discount to OpenAI/Anthropic components of records whose `client.via` ends in `batch` (DeepInfra has no batch API and is billed at list). Gemini = free tier. 'paper' = the 6 binary tasks.

| provider | scope | calls | batch_calls | in_tok | out_tok | list | actual |
|---|---|---|---|---|---|---|---|
| Anthropic | paper (6 binary tasks) | 52320 | 52300 | 17279137 | 4428123 | 93.39 | 46.71 |
| DeepInfra | other tasks / pilots | 331402 | 0 | 372041251 | 12680825 | 29.43 | 29.43 |
| DeepInfra | paper (6 binary tasks) | 342174 | 0 | 81544298 | 9309408 | 14.20 | 14.20 |
| Google | other tasks / pilots | 965 | 0 | 609387 | 15491 | 0.00 | 0.00 |
| OpenAI | other tasks / pilots | 38166 | 0 | 13499552 | 965389 | 6.94 | 6.94 |
| OpenAI | paper (6 binary tasks) | 87680 | 87650 | 19978773 | 2314004 | 58.47 | 29.24 |

Paper scope by model:

| provider | model | calls | batch_calls | in_tok | out_tok | list | actual |
|---|---|---|---|---|---|---|---|
| Anthropic | claude-sonnet-5-5 | 43840 | 43820 | 14235626 | 3581281 | 64.28 | 32.15 |
| OpenAI | gpt-4.1 | 87680 | 87650 | 19978773 | 2314004 | 58.47 | 29.24 |
| Anthropic | claude-opus-5-5 | 8480 | 8480 | 3043511 | 846842 | 29.11 | 14.56 |
| DeepInfra | deepinfra/deepseek-ai/DeepSeek-V3.2 | 101062 | 0 | 25061647 | 4317060 | 8.16 | 8.16 |
| DeepInfra | deepinfra/Qwen/Qwen3-30B-A3B | 79239 | 0 | 18536744 | 1553101 | 3.00 | 3.00 |
| DeepInfra | deepinfra/Qwen/Qwen3-235B-A22B-Instruct-2507 | 79153 | 0 | 18356619 | 1678700 | 2.58 | 2.58 |
| DeepInfra | deepinfra/meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo | 82720 | 0 | 19589288 | 1760547 | 0.46 | 0.46 |

Totals: all cached work $202.43 at list, $126.52 actual; paper scope $166.06 list, $90.14 actual.

> **SENTENCES FOR THE PAPER**
>
> All experiments in the paper cost about $90 in API fees ($166 at list price; OpenAI and Anthropic calls used the batch APIs at half price).

### I.5 Seeds and bootstrap settings

- Item samples: `Task.load_items(n, seed=0)` shuffles with `random.Random(0)` and takes the first n (1,000; all 480 for DynaSent R2).
- Item bootstrap: 2000 multinomial resamples, `numpy.random.default_rng(0)` (`paper_tables._counts`), the SAME resample matrix for every score on a given n (paired comparisons); percentile 95% CIs; 90% CIs (5th/95th) for TOST.
- Cluster bootstraps: 2000 reps, `default_rng(0)`, resampling datasets (6) or unordered model pairs (21) with replacement.
- Cross-fitting: 2-fold random item splits, seeds 0-19 (`review_checks.crossfit_splits`); Section D uses split seed 0 only.
- Model-resample CI (capability Spearman): 2000 reps, seed 0. Within-model difficulty item bootstrap: 1000 reps, seed 0.
- Sampling seeds: OpenAI SC samples i = 0..k-1 send `seed = i+1`; DeepInfra and Anthropic send no seed. VN/TL/SJ/ADV/MRG are temperature 0 (Claude: default sampling, no parameter sent). Each configuration was run once.

### I.6 Post-hoc and exploratory choices (label these in the paper)

| choice | status | where it could leak | how handled |
|---|---|---|---|
| averaged score s = (c_A + p_B)/2 (vs agreement alone) | exploratory, chosen after seeing agreement results | method selection | reported alongside agreement-only; learned-weight version cross-fitted |
| p_B weighting of agreement by B's confidence | exploratory | method selection | agreement-only is in `reports/map_lomo_v2.md` (regret 0.009) |
| answerer = more accurate model of the pair (peer-zone policy) | post hoc (needs labels) | answerer choice on test labels | cross-fitted; answer flips in 3.9% of records |
| gap bins 0-1, 1-2, 2-5, 5-10, >10 (and the older 2-3/3-5 split) | post hoc | bin edges | continuous gap regression reported; old split in appendix |
| peer threshold '2 points' (peer zone; Section D eligibility) | post hoc | threshold | slope model; LOMO regret of the map |
| learned weight grid 0, .05, ..., 1, ties -> 0.5 | exploratory | w fitted on test items | cross-fitted (B2) and leave-one-dataset-out (C, H) |
| token-probability combination (TL on VN answer, (TL+VN)/2, rank average) | exploratory | combination rule | reported as a baseline, not as a contribution |
| TL re-expressed on the VN answer as 1 - conf when labels differ | modelling assumption | - | stated in the methods |
| best self-only = max over TL/VN/SJ/ADV (+ extended set) | selection on labels | optimistic for A in-sample | cross-fitted columns are the ones quoted |
| SC k = 5 (k = 3 for Sonnet, cost), T = 1, label-only prompt | design choice before data | - | k = 1 and k = 3 subsamples reported |
| 15 ECE bins, 80/90% coverage points | conventional | - | - |
| BH at 5% across cells | chosen for this revision | - | unadjusted counts shown next to it |

### I.7 Old bin split (2-3 / 3-5) for comparison

Same cross-fitted records, the original 6 bins; CIs resample datasets.

| bin | cells | pairs | headline gain vs VN | CF 50/50 vs VN | CF 50/50 vs VN CI ds | CF 50/50 vs best self | CF 50/50 vs best self CI ds | CF s_w vs VN | CF s_w vs VN CI ds | CF s_w vs best self | CF s_w vs best self CI ds |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0-1 | 22 | 12 | 0.072 | 0.062 | [+0.034, +0.114] | 0.020 | [+0.006, +0.026] | 0.064 | [+0.031, +0.122] | 0.021 | [+0.008, +0.028] |
| 1-2 | 13 | 11 | 0.044 | 0.050 | [+0.027, +0.081] | 0.007 | [-0.009, +0.018] | 0.052 | [+0.025, +0.089] | 0.009 | [-0.010, +0.019] |
| 2-3 | 16 | 12 | 0.011 | 0.032 | [+0.020, +0.050] | 0.000 | [-0.013, +0.009] | 0.034 | [+0.017, +0.059] | 0.002 | [-0.013, +0.013] |
| 3-5 | 18 | 16 | 0.025 | 0.023 | [+0.014, +0.042] | -0.018 | [-0.038, +0.002] | 0.024 | [+0.013, +0.044] | -0.016 | [-0.037, +0.002] |
| 5-10 | 25 | 16 | 0.008 | 0.007 | [-0.012, +0.023] | -0.060 | [-0.068, -0.051] | 0.017 | [+0.001, +0.030] | -0.050 | [-0.060, -0.040] |
| >10 | 32 | 16 | -0.053 | -0.047 | [-0.070, -0.001] | -0.118 | [-0.143, -0.051] | 0.008 | [-0.000, +0.029] | -0.063 | [-0.075, -0.025] |

## J. Claims ledger

| claim (abstract v5 / v2 wording) | verdict | new wording / evidence | section |
|---|---|---|---|
| A1 'We compare nine confidence methods ... seven open and closed models and six binary classification benchmarks, measuring quality and cost' | CHANGE | Add the two sampling baselines: '... eleven confidence methods, including self-consistency and resampled stated confidence, ...'. Seven models, six datasets, 126 model-pair cells stays. | A, G |
| A2 'The most reliable signal does not come from the answering model at all: a second, comparably capable model ... scored by agreement' | CHANGE | 'When a second model of comparable accuracy is available, its agreement with the answer is a better confidence signal than any self-only method we test, including self-consistency' (B1 0-1: +0.020 [+0.006, +0.026] vs best self; D: beats every SC-based score). Restrict 'most reliable' to near-parity. | B, D |
| A3 'This second opinion costs roughly one extra answer call, which can run in parallel' | KEEP | True by construction (one VN call of the peer; D3 gives the per-1k costs). Add: 'cheaper than k-sample self-consistency for most pairings'. | D3 |
| A4 'When the second model is at least as accurate, it beats every self-only method by up to 0.24 AUROC' | CHANGE | 'up to' is a max over ordered cells with B stronger (now 0.45); it is not the v3 design (A = the more accurate model). Write instead: 'At near-parity (gap < 1 point) it beats the best self-only method by 0.020 (95% CI [+0.006, +0.026]) and stated confidence by 0.062 ([+0.034, +0.114]), cross-fitted.' If a max is wanted, the peer-zone max vs in-sample best self is 0.051. | B1 |
| A5 '... with the gain growing with the accuracy gap between the two models' | CHANGE | Direction-specific: 'the gain shrinks by 0.0049 AUROC per point that the peer is less accurate (95% CI [-0.0066, -0.0037])'. (With B stronger than A the gain grows; in the peer-zone design the peer is the weaker model.) | B4 |
| A6 'Agreement is what does the work: having the same model act as a judge adds nothing beyond it' | CHANGE | 'Having the second model judge the answer gives no detectable benefit over agreement (differences -0.000 to +0.010, no CI excludes 0; equivalent within 0.02 in 5 of 9 cells)'. Do not claim equivalence in general. | F |
| A7 'The benefit reverses when the second model is clearly weaker' | CHANGE | 'With a fixed equal weight, a much weaker peer hurts (-0.047 above 10 points); a learned weight removes the loss (+0.008, [-0.000, +0.029]) by ignoring the peer.' | B2, C |
| A8 '... and errors the two models share bound what agreement can catch' | KEEP | Qualitative; supported by the ensemble analysis (models agree on 94% of items in the peer zone, `reports/review_checks.md` Section 5). Give no number in the abstract. | review_checks 5 |
| A9 'Without a second model, token probabilities are the cheapest option but can saturate at near-certainty even for wrong answers' | KEEP | TL vs VN: GPT-4.1 0.694 vs 0.735; open models TL > VN. Saturation numbers from `reports/tables/tl_saturation.md` (unchanged data). Add: '(TL + VN)/2 is a strong baseline'. | G, tables/tl_saturation.md |
| A10 '... the model's stated confidence varies widely in quality across models' | KEEP | VN 0.565-0.869; Spearman with capability 0.96 [0.70, 1.00] (7 models). | G |
| A11 '... and self-critique recovers part of the gap at three to five times the cost' | CHANGE | ADV total cost (VN + 2 calls) / VN cost: GPT-4.1 5.5x, Q235 5.6x, Q30 4.5x, Llama8 4.8x, DeepSeek 4.8x; MRG (one critique call): GPT-4.1 3.1x, Sonnet 2.9x. Write 'self-critique recovers part of the gap at 4.5 to 5.6 times the cost of stated confidence (about 2.9-3.1 times for the one-call variant)'. | G, tables/cost.md |
| A12 'A simple decision rule ... applied to models held out ... comes within 0.01 AUROC of the best method in hindsight when one extra call is allowed, compared with 0.21 for always using stated confidence' | KEEP | Regenerated `reports/map_lomo_v2.md` (oracle now also includes SC and RS): regret 0.008 vs 0.215 always-VN (42 cells); without Llama8 0.009 vs 0.183. Point estimates over 7 held-out models; no CI. | map_lomo_v2.md |
| NEW 'Peer Check beats self-consistency at similar or lower cost' | ADD | 'Restricted to peers no more expensive than k-sample self-consistency, Peer Check exceeds self-agreement by 0.098 AUROC (BH-significant in 24/29 cells, worse in 1).' | D |
| v2 'Quote the cross-fitted columns' / peer-zone +0.06 over VN | KEEP | Peer zone pooled CF gain vs VN +0.057 [+0.032, +0.098] (datasets); vs best self +0.014 [-0.002, +0.023]. | B |
| v2 'a weaker peer adds nothing and must be down-weighted, not hurts' | KEEP | Unchanged on final data (B2, C). | B2, C |
| v2 'peer claim survives against (TL+VN)/2 in the peer zone with a smaller margin' | KEEP | Regenerated `reports/review_checks.md` Section 4: 17 peer-zone cells (now incl. DeepSeek boolq), Peer+TL 0.865 vs self avg 0.838, 12/17 wins (sig+ 5, sig- 1). Only 3 answering models with TL in the peer zone. | review_checks 4 |
| v2 'judge: equivalent within 0.02 on 5 of 9 cells, never significantly worse' | KEEP | Unchanged (the judge runs did not change). | F |
| v2 'Claude VN = default sampling' | KEEP + ADD | Add the repeat-run agreement from E as the evidence that this does not make the answers noisy. | E |

## Figure 2

`python -m analysis.fig2_gap` -> `paper/latex/figures/fig2_gap.pdf`: one point per headline cell, x = accuracy gap A - B (points, A = the more accurate model), y = AUROC gain of the 50/50 Peer Check over A's VN; open markers = the leave-one-dataset-out learned weight s_w; dotted lines at the bin edges 1, 2, 5, 10. Suggested caption: "AUROC gain of Peer Check over the answering model's stated confidence against the accuracy gap to the peer (one point per model pair and dataset, 126 cells). Filled: fixed 50/50 average; open: weight learned on the other datasets." (The old figure plotted ordered pairs with gap B - A; `--legacy` reproduces it.)
