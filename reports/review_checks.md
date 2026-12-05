# Review checks (free analyses, no API calls)

Reproduce: `python -m analysis.review_checks` (code: `analysis/review_checks.py`, tests: `tests/test_review_checks.py`). Data: `results/predictions.parquet`, run rule `__n(?:1000|480)_seed0$`, latest run per (task, method, model), item_id deduped. Peer Check s = (c_A + p_B)/2. Cells = unordered model pair x dataset; A = more accurate model (VN accuracy on all of its items, as in the headline). Self-only methods are scored on A's VN answer (TL: conf if TL's answer == VN's else 1 - conf), so every AUROC in a cell uses the same correctness labels. Cells share items and models, so cell counts overstate independent evidence; cluster bootstraps over the 21 unordered model pairs are used where a CI is given.

Coverage: 126 pair-dataset cells from 21 unordered pairs; cells per dataset: sst2 21, dynasent_r2 21, mnli 21, anli 21, boolq 21, winogrande 21. DeepSeek-V3.2 has VN on sst2, dynasent_r2, mnli, anli, boolq, winogrande only.

Headline reproduced: 0-1 +0.072 (22); 1-2 +0.044 (13); 2-3 +0.011 (16); 3-5 +0.025 (18); 5-10 +0.008 (25); >10 -0.053 (32). Boundary note: 1 cell(s) at gap 10.0 points (GPT-4.1~Llama8 dynasent_r2; float value 10.000000000000) fall in 5-10 only through floating-point rounding.

## 1. Cross-fitting (leakage of answerer / best-self / bin choice)

2-fold cross-fitting, 20 random item splits (seeds 0-19) per cell. On fold 1: the answerer (higher fold-1 accuracy; tie -> headline answerer), A's best self-only method among available TL/VN/SJ/ADV (highest fold-1 AUROC, on A's VN answer), the fold-1 gap and its bin. Evaluated on fold 2; then swapped. Each (cell, split, fold) is one record, binned by its fold-1 gap; 'cell-equivalents' = records / 40. 'Half-sample in-sample' makes all choices on the evaluation half itself (same noise level as cross-fitting, but leaky): the gap between it and the cross-fit column is the leakage; the gap between it and the full-sample column is half-sample noise. CIs: resample the 21 unordered model pairs, 2000 reps.

| gap bin (pts) | headline gain vs VN (full sample) | full-sample in-sample gain vs best self | records | CROSS-FIT gain vs A VN | CF vs VN 95% CI | CROSS-FIT gain vs A best self | CF vs best 95% CI | cell-equivalents | half-sample in-sample gain vs VN | half-sample in-sample gain vs best self |
|---|---|---|---|---|---|---|---|---|---|---|
| 0-1 | 0.072 | 0.007 | 767 | 0.062 | [+0.043, +0.085] | 0.020 | [+0.009, +0.028] | 19.175 | 0.063 | 0.009 |
| 1-2 | 0.044 | -0.011 | 642 | 0.050 | [+0.031, +0.068] | 0.007 | [-0.001, +0.015] | 16.050 | 0.048 | -0.003 |
| 2-3 | 0.011 | -0.000 | 596 | 0.032 | [+0.017, +0.049] | 0.000 | [-0.011, +0.008] | 14.900 | 0.030 | -0.011 |
| 3-5 | 0.025 | -0.024 | 714 | 0.023 | [+0.008, +0.042] | -0.018 | [-0.030, -0.006] | 17.850 | 0.022 | -0.024 |
| 5-10 | 0.008 | -0.068 | 978 | 0.007 | [-0.006, +0.019] | -0.060 | [-0.076, -0.042] | 24.450 | 0.010 | -0.063 |
| >10 | -0.053 | -0.128 | 1343 | -0.047 | [-0.063, -0.029] | -0.118 | [-0.148, -0.090] | 33.575 | -0.052 | -0.128 |

Answerer flips (fold-1 more-accurate model != headline A) in 3.9% of records; fold-1 bin differs from the headline bin in 30.7%. Best self-only picked on fold 1: VN 32%, ADV 30%, SJ 27%, TL 11%.

Peer zone (gap < 2): headline (full sample) mean gain vs VN +0.062, vs best self +0.000; cross-fitted vs VN +0.057, vs best self +0.014. For reference, the paper-style best self (each method scored on its OWN answers, so TL uses TL's labels) gives a full-sample peer-zone gain of +0.003.

**Reading.** The claim survives. Cross-fitted gains over A's VN by bin: 0-1 +0.062, 1-2 +0.050, 2-3 +0.032, 3-5 +0.023, 5-10 +0.007, >10 -0.047 (headline +0.072, +0.044, +0.011, +0.025, +0.008, -0.053); the largest move is 0.021, and the half-sample in-sample column is within 0.005 of the cross-fit column, so choosing the answerer and bin on test labels leaked almost nothing (the remaining differences from the headline are half-sample noise and bin reassignment). The choice of the best self-only method did leak, in A's favour: cross-fitted, Peer Check beats A's best self-only by +0.020 [CI in table] in 0-1 and +0.007 in 1-2 (in-sample +0.007 / -0.011). The decline with the gap and the >10 loss (-0.047 vs VN, -0.118 vs best self) are unchanged. Quote the cross-fitted columns.

## 2. Continuous gap model and the baseline-quality confound

OLS over the 126 headline cells: gain (AUROC_s - AUROC_A_VN) on gap (points), A's VN AUROC, B's VN AUROC, same-family dummy (Sonnet/Opus; Q235/Q30) and dataset fixed effects (`full`); `base` = gap + A VN AUROC; `gap` = gap only. 95% percentile CIs from cluster bootstraps (2000 reps) resampling unordered model pairs (21 clusters) or datasets (6 clusters).

Correlation over cells: gap vs A VN AUROC -0.23; gap vs B VN AUROC -0.63.

**all cells, spec `gap`** (126 cells, 21 pair clusters; R^2 = 0.45)

| term | coef | 95% CI (resample model pairs) | 95% CI (resample datasets) |
|---|---|---|---|
| gap (per pt) | -0.0050 | [-0.0059, -0.0042] | [-0.0059, -0.0037] |

**all cells, spec `base`** (126 cells, 21 pair clusters; R^2 = 0.66)

| term | coef | 95% CI (resample model pairs) | 95% CI (resample datasets) |
|---|---|---|---|
| gap (per pt) | -0.0058 | [-0.0073, -0.0050] | [-0.0064, -0.0048] |
| A VN AUROC | -0.2858 | [-0.3882, -0.1850] | [-0.4172, -0.1929] |

**all cells, spec `full`** (126 cells, 21 pair clusters; R^2 = 0.77)

| term | coef | 95% CI (resample model pairs) | 95% CI (resample datasets) |
|---|---|---|---|
| gap (per pt) | -0.0049 | [-0.0066, -0.0037] | [-0.0055, -0.0043] |
| A VN AUROC | -0.3686 | [-0.4871, -0.2380] | [-0.4872, -0.2183] |
| B VN AUROC | 0.0986 | [-0.0244, +0.2213] | [+0.0050, +0.1622] |
| same family | -0.0156 | [-0.0417, +0.0070] | [-0.0202, -0.0077] |

**without Llama8 (A or B), spec `gap`** (90 cells, 15 pair clusters; R^2 = 0.37)

| term | coef | 95% CI (resample model pairs) | 95% CI (resample datasets) |
|---|---|---|---|
| gap (per pt) | -0.0062 | [-0.0072, -0.0051] | [-0.0157, -0.0048] |

**without Llama8 (A or B), spec `base`** (90 cells, 15 pair clusters; R^2 = 0.72)

| term | coef | 95% CI (resample model pairs) | 95% CI (resample datasets) |
|---|---|---|---|
| gap (per pt) | -0.0074 | [-0.0093, -0.0063] | [-0.0137, -0.0060] |
| A VN AUROC | -0.3849 | [-0.4901, -0.2673] | [-0.5611, -0.2349] |

**without Llama8 (A or B), spec `full`** (90 cells, 15 pair clusters; R^2 = 0.84)

| term | coef | 95% CI (resample model pairs) | 95% CI (resample datasets) |
|---|---|---|---|
| gap (per pt) | -0.0060 | [-0.0089, -0.0045] | [-0.0081, -0.0042] |
| A VN AUROC | -0.4886 | [-0.6099, -0.3658] | [-0.6475, -0.3075] |
| B VN AUROC | 0.1324 | [-0.0023, +0.2735] | [+0.0412, +0.1727] |
| same family | -0.0231 | [-0.0466, +0.0000] | [-0.0289, -0.0126] |

Leave-one-dataset-out (refit, bin means without that dataset):

| dropped | cells | gap slope (gap only) | gap slope (full) | A VN slope (full) | mean gain 0-1 | mean gain 1-2 | mean gain 2-3 | mean gain 3-5 | mean gain 5-10 | mean gain >10 |
|---|---|---|---|---|---|---|---|---|---|---|
| sst2 | 105 | -0.0054 | -0.0048 | -0.3720 | 0.1000 | 0.0548 | 0.0073 | 0.0280 | 0.0076 | -0.0534 |
| dynasent_r2 | 105 | -0.0051 | -0.0049 | -0.4055 | 0.0785 | 0.0408 | 0.0097 | 0.0273 | 0.0192 | -0.0561 |
| mnli | 105 | -0.0049 | -0.0053 | -0.2890 | 0.0399 | 0.0369 | 0.0109 | 0.0325 | 0.0076 | -0.0656 |
| anli | 105 | -0.0050 | -0.0048 | -0.3906 | 0.0711 | 0.0438 | 0.0110 | 0.0264 | 0.0041 | -0.0545 |
| boolq | 105 | -0.0050 | -0.0048 | -0.3519 | 0.0733 | 0.0448 | 0.0151 | 0.0201 | 0.0069 | -0.0547 |
| winogrande | 105 | -0.0044 | -0.0045 | -0.3861 | 0.0721 | 0.0438 | 0.0109 | 0.0164 | 0.0020 | -0.0262 |

**Reading.** The gap effect survives the baseline-quality control. Gap-only slope -0.0050 AUROC per point [-0.0059, -0.0042] (pair clusters); with A's VN AUROC, B's VN AUROC, same-family and dataset FE it is -0.0049 [-0.0066, -0.0037] (pairs) / [-0.0055, -0.0043] (datasets), i.e. about -0.049 AUROC per 10 points; without Llama8 -0.0060 [-0.0089, -0.0045]; leave-one-dataset-out -0.0053 to -0.0045. Baseline quality is a second, independent driver: A's VN AUROC enters at -0.369 per AUROC unit [-0.487, -0.238] (a 0.1 better self-score -> -0.037 less gain), B's VN AUROC is +0.099 [-0.024, +0.221] (n.s.). The reviewer's specific mechanism (strong answerer whose VN is already good) does not explain the >10 bin: A's mean VN AUROC there is 0.741, below the 0-1 bin's 0.793. The >10 bin mean is negative in every leave-one-dataset-out fold (-0.066 to -0.026).

## 3. Learned weight s_w = w c_A + (1-w) p_B

(a) Cross-fitted: w from the grid 0, .05, ..., 1 maximising fold-1 AUROC (ties -> closest to .5), same 20 splits and fold-1 answerer as Section 1, evaluated on fold 2.

| gap bin (pts) | records | CF s (w=.5) gain vs VN | mean fitted w (fold 1) | CF s_w gain vs A VN | vs VN 95% CI | CF s_w gain vs A best self | vs best 95% CI |
|---|---|---|---|---|---|---|---|
| 0-1 | 767 | 0.062 | 0.495 | 0.064 | [+0.045, +0.087] | 0.021 | [+0.011, +0.028] |
| 1-2 | 642 | 0.050 | 0.578 | 0.052 | [+0.032, +0.071] | 0.009 | [-0.000, +0.018] |
| 2-3 | 596 | 0.032 | 0.640 | 0.034 | [+0.021, +0.049] | 0.002 | [-0.010, +0.010] |
| 3-5 | 714 | 0.023 | 0.767 | 0.024 | [+0.010, +0.043] | -0.016 | [-0.029, -0.005] |
| 5-10 | 978 | 0.007 | 0.833 | 0.017 | [+0.007, +0.029] | -0.050 | [-0.070, -0.027] |
| >10 | 1343 | -0.047 | 0.915 | 0.008 | [+0.003, +0.014] | -0.063 | [-0.102, -0.027] |

Fold-1 w quartiles by bin: 0-1 0.20/0.55/0.75; 1-2 0.30/0.70/0.80; 2-3 0.40/0.75/0.85; 3-5 0.70/0.85/0.95; 5-10 0.80/0.90/0.95; >10 0.90/0.95/1.00.

(b) Leave-one-dataset-out: one w per gap bin, chosen to maximise the mean full-sample AUROC of s_w over the cells of that bin on the other 5 datasets, applied to the held-out cell (headline answerer and bin). 'sig' = paired item bootstrap (2000) 95% CI excludes 0.

| gap bin | cells | LODO w (mean; range) | s_w gain vs VN | s_w sig worse than VN | s_w sig better than VN | s (50/50) gain vs VN | s sig worse than VN | s_w gain vs best self (in-sample best) | s_w sig worse than best self |
|---|---|---|---|---|---|---|---|---|---|
| 0-1 | 22 | 0.45 (0.40-0.50) | 0.072 | 0 | 11 | 0.072 | 0 | 0.003 | 2 |
| 1-2 | 13 | 0.65 (0.65-0.65) | 0.045 | 0 | 6 | 0.044 | 0 | -0.010 | 1 |
| 2-3 | 16 | 0.80 (0.80-0.80) | 0.016 | 0 | 6 | 0.011 | 2 | 0.005 | 0 |
| 3-5 | 18 | 0.86 (0.85-0.90) | 0.030 | 0 | 9 | 0.025 | 2 | -0.019 | 5 |
| 5-10 | 25 | 0.91 (0.90-0.95) | 0.016 | 1 | 8 | 0.008 | 2 | -0.060 | 11 |
| >10 | 32 | 0.98 (0.95-1.00) | -0.008 | 4 | 0 | -0.053 | 17 | -0.079 | 17 |

**Reading.** The >10 reversal is an artefact of the fixed 50/50 weight. Cross-fitted, s_w gains over A's VN in every bin 0-1 +0.064, 1-2 +0.052, 2-3 +0.034, 3-5 +0.024, 5-10 +0.017, >10 +0.008 (>10: -0.047 with 50/50), and the fitted weight on A rises smoothly with the gap 0.49, 0.58, 0.64, 0.77, 0.83, 0.92. With leave-one-dataset-out bin weights s_w is significantly worse than A's VN in 5/126 cells (4 in >10) vs 23/126 for 50/50 (17 in >10). But at w ~ 0.98 the peer is effectively ignored: s_w adds ~0 over VN in >10 and still loses to A's best self-only (-0.063 cross-fitted). So: say 'a weaker peer adds nothing and must be down-weighted', not 'a weaker peer hurts'. Against A's best self-only the learned weight does not move the boundary: +0.002 in 2-3, -0.016 in 3-5.

## 4. Self-signal combination baseline (models with TL)

Cells where A has TL (A in GPT-4.1, Q235, Q30, Llama8). Self-combination = (TL_on_VN_answer + VN)/2 and the rank average (mean of the two normalised ranks); Peer+TL = (TL_on_VN_answer + p_B)/2. Paired item bootstrap per cell, 1000 reps.

| subset | cells | A VN | TL(on VN ans) | self avg (TL+VN)/2 | self rank-avg | Peer s | Peer+TL (TL+pB)/2 | Peer+TL > self avg | Peer+TL > rank-avg |
|---|---|---|---|---|---|---|---|---|---|
| peer zone gap <= 2 | 17 | 0.765 | 0.815 | 0.838 | 0.844 | 0.851 | 0.865 | 12/17 (sig+ 5, sig- 1) | 12/17 (sig+ 4, sig- 0) |
| all gaps | 49 | 0.709 | 0.754 | 0.787 | 0.790 | 0.748 | 0.770 | 22/49 (sig+ 5, sig- 14) | 20/49 (sig+ 4, sig- 15) |

Peer-zone cells:

| A | B | dataset | gap | A VN | TL(on VN ans) | self avg (TL+VN)/2 | self rank-avg | Peer s | Peer+TL (TL+pB)/2 | Peer+TL - self avg [95% CI] | Peer+TL - rank-avg [95% CI] |
|---|---|---|---|---|---|---|---|---|---|---|---|
| GPT-4.1 | Sonnet | sst2 | 0.500 | 0.879 | 0.757 | 0.887 | 0.891 | 0.912 | 0.913 | +0.026 [+0.002, +0.051] | +0.022 [-0.002, +0.047] |
| Q235 | GPT-4.1 | sst2 | 0.300 | 0.896 | 0.908 | 0.917 | 0.918 | 0.923 | 0.914 | -0.003 [-0.045, +0.036] | -0.004 [-0.048, +0.034] |
| Q235 | GPT-4.1 | mnli | 0.800 | 0.678 | 0.832 | 0.870 | 0.832 | 0.893 | 0.889 | +0.019 [-0.011, +0.051] | +0.057 [+0.019, +0.096] |
| Q235 | GPT-4.1 | boolq | 1.500 | 0.687 | 0.795 | 0.795 | 0.787 | 0.779 | 0.815 | +0.020 [-0.011, +0.053] | +0.028 [-0.003, +0.059] |
| Q30 | GPT-4.1 | mnli | 1.100 | 0.675 | 0.840 | 0.775 | 0.835 | 0.838 | 0.901 | +0.126 [+0.082, +0.173] | +0.066 [+0.021, +0.112] |
| GPT-4.1 | DeepSeek | sst2 | 1.000 | 0.879 | 0.757 | 0.887 | 0.891 | 0.891 | 0.870 | -0.017 [-0.057, +0.016] | -0.021 [-0.059, +0.012] |
| GPT-4.1 | DeepSeek | dynasent_r2 | 1.460 | 0.807 | 0.707 | 0.843 | 0.847 | 0.834 | 0.869 | +0.025 [-0.034, +0.078] | +0.021 [-0.040, +0.076] |
| GPT-4.1 | DeepSeek | boolq | 0.100 | 0.617 | 0.594 | 0.656 | 0.657 | 0.782 | 0.779 | +0.123 [+0.074, +0.176] | +0.121 [+0.073, +0.174] |
| Q235 | Sonnet | sst2 | 0.800 | 0.896 | 0.908 | 0.917 | 0.918 | 0.929 | 0.924 | +0.008 [-0.038, +0.052] | +0.006 [-0.040, +0.053] |
| Q235 | Opus | sst2 | 0.200 | 0.896 | 0.908 | 0.917 | 0.918 | 0.932 | 0.930 | +0.013 [-0.036, +0.067] | +0.012 [-0.037, +0.067] |
| Q30 | Q235 | mnli | 0.300 | 0.675 | 0.840 | 0.776 | 0.835 | 0.864 | 0.906 | +0.130 [+0.086, +0.175] | +0.071 [+0.032, +0.116] |
| Q235 | DeepSeek | sst2 | 1.300 | 0.896 | 0.908 | 0.917 | 0.918 | 0.908 | 0.903 | -0.013 [-0.048, +0.019] | -0.014 [-0.051, +0.019] |
| Q235 | DeepSeek | mnli | 0.000 | 0.678 | 0.832 | 0.870 | 0.832 | 0.828 | 0.829 | -0.041 [-0.074, -0.009] | -0.004 [-0.055, +0.041] |
| Q235 | DeepSeek | boolq | 1.600 | 0.687 | 0.795 | 0.795 | 0.787 | 0.759 | 0.797 | +0.002 [-0.028, +0.031] | +0.010 [-0.022, +0.041] |
| Q30 | Llama8 | sst2 | 0.700 | 0.847 | 0.855 | 0.895 | 0.897 | 0.881 | 0.857 | -0.038 [-0.080, +0.005] | -0.040 [-0.081, +0.003] |
| Q30 | Llama8 | dynasent_r2 | 1.670 | 0.641 | 0.775 | 0.754 | 0.756 | 0.712 | 0.769 | +0.015 [-0.036, +0.075] | +0.013 [-0.041, +0.071] |
| Q30 | DeepSeek | mnli | 0.300 | 0.675 | 0.840 | 0.775 | 0.835 | 0.806 | 0.848 | +0.072 [+0.032, +0.113] | +0.013 [-0.026, +0.060] |

**Reading.** The peer claim survives in the peer zone, with a smaller margin. In the 17 peer-zone cells (gap <= 2) where A has TL, Peer+TL averages 0.865 vs 0.838 for the same-model (TL+VN)/2 and 0.844 for the rank average (plain Peer s 0.851); Peer+TL wins 12/17 cells vs the self average (sig+ 5, sig- 1) and 12/17 vs the rank average (sig+ 4, sig- 0); largest win: Q30 with Q235 on mnli (+0.130). Over all gaps (49 cells) the self-combination is better (0.787 vs 0.770; Peer+TL sig- in 14). The self-combination must be added as a baseline; only 17 cells and 3 answering models support the peer-zone comparison.

## 5. Two-model answer-level ensemble

Ensemble answer: the common answer if A and B agree (confidence = (c_A + c_B)/2); else the answer of the more confident model (ties -> A), confidence = 0.5 + |c_A - c_B|/2 (= the averaged probability of the chosen label) or the winner's own confidence. Peer Check keeps A's answers. AURC = stepwise area under the risk-coverage curve (lower = better; includes the accuracy level). Means over cells.

| bin | cells | agree | acc A | acc B | acc ens | AURC A VN | AURC Peer s | AURC ens (0.5+abs(dc)/2) | AURC ens (winner conf) | AUROC Peer s | AUROC ens (0.5+abs(dc)/2) | ens acc > A acc | ens AURC < Peer AURC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0-1 | 22 | 0.938 | 0.932 | 0.926 | 0.930 | 0.035 | 0.021 | 0.021 | 0.043 | 0.865 | 0.866 | 6 | 5 |
| 1-2 | 13 | 0.941 | 0.935 | 0.921 | 0.931 | 0.030 | 0.022 | 0.022 | 0.047 | 0.841 | 0.851 | 2 | 2 |
| 2-3 | 16 | 0.936 | 0.952 | 0.927 | 0.942 | 0.012 | 0.011 | 0.012 | 0.037 | 0.876 | 0.898 | 1 | 0 |
| 3-5 | 18 | 0.899 | 0.911 | 0.873 | 0.896 | 0.046 | 0.038 | 0.039 | 0.078 | 0.818 | 0.843 | 2 | 0 |
| 5-10 | 25 | 0.843 | 0.890 | 0.812 | 0.853 | 0.072 | 0.065 | 0.070 | 0.156 | 0.732 | 0.792 | 0 | 0 |
| >10 | 32 | 0.709 | 0.902 | 0.692 | 0.761 | 0.061 | 0.064 | 0.099 | 0.326 | 0.688 | 0.835 | 0 | 0 |

**Reading.** Discarding the peer's answer costs nothing. In the peer zone (gap < 2, 35 cells) the ensemble's accuracy is 0.930 vs A's 0.933 (higher in 8/35 cells) and its AURC 0.0216 equals Peer Check's 0.0213 (the models agree on 94% of items); with the winner's own confidence the AURC is much worse (0.0444). As the gap grows the ensemble loses accuracy (>10: 0.761 vs 0.902; AURC 0.0985 vs Peer 0.0642); it beats A's accuracy in 0 of 57 cells with gap >= 5. Caveat: A is the more accurate model by construction (full-sample labels). The paper can say the peer's answer adds no accuracy at equal capability, so using it only as a check loses nothing.

## 6. Selective prediction and calibration

Per cell then averaged within headline gap bins. A best self = A's best of TL/VN/SJ/ADV on the full sample (in-sample, optimistic for A). s_w uses the leave-one-dataset-out w of Section 3b. B alone = B's VN confidence on B's own answers (different answers, so its AURC includes B's lower accuracy). selacc@x = accuracy on the x% most confident items (ties split fractionally). ECE: 15 equal-width bins.

| gap bin | score | acc | AUROC | AURC | selacc@80 | selacc@90 | ECE15 | Brier |
|---|---|---|---|---|---|---|---|---|
| 0-1 | A VN | 0.932 | 0.793 | 0.035 | 0.958 | 0.949 | 0.064 | 0.063 |
| 0-1 | A best self | 0.932 | 0.858 | 0.021 | 0.972 | 0.957 | 0.100 | 0.077 |
| 0-1 | Peer s | 0.932 | 0.865 | 0.021 | 0.971 | 0.961 | 0.062 | 0.056 |
| 0-1 | Peer s_w (LODO w) | 0.932 | 0.865 | 0.021 | 0.971 | 0.961 | 0.063 | 0.056 |
| 0-1 | B alone (B VN, B answers) | 0.926 | 0.787 | 0.038 | 0.954 | 0.945 | 0.062 | 0.067 |
| 1-2 | A VN | 0.935 | 0.797 | 0.030 | 0.962 | 0.951 | 0.059 | 0.060 |
| 1-2 | A best self | 0.935 | 0.853 | 0.018 | 0.975 | 0.960 | 0.098 | 0.071 |
| 1-2 | Peer s | 0.935 | 0.841 | 0.022 | 0.968 | 0.960 | 0.059 | 0.057 |
| 1-2 | Peer s_w (LODO w) | 0.935 | 0.843 | 0.021 | 0.969 | 0.960 | 0.055 | 0.056 |
| 1-2 | B alone (B VN, B answers) | 0.921 | 0.746 | 0.045 | 0.947 | 0.937 | 0.066 | 0.074 |
| 2-3 | A VN | 0.952 | 0.865 | 0.012 | 0.983 | 0.973 | 0.059 | 0.044 |
| 2-3 | A best self | 0.952 | 0.876 | 0.011 | 0.986 | 0.975 | 0.081 | 0.051 |
| 2-3 | Peer s | 0.952 | 0.876 | 0.011 | 0.985 | 0.975 | 0.078 | 0.048 |
| 2-3 | Peer s_w (LODO w) | 0.952 | 0.881 | 0.010 | 0.985 | 0.976 | 0.068 | 0.044 |
| 2-3 | B alone (B VN, B answers) | 0.927 | 0.736 | 0.040 | 0.952 | 0.943 | 0.065 | 0.069 |
| 3-5 | A VN | 0.911 | 0.793 | 0.046 | 0.946 | 0.934 | 0.075 | 0.078 |
| 3-5 | A best self | 0.911 | 0.842 | 0.031 | 0.956 | 0.937 | 0.076 | 0.083 |
| 3-5 | Peer s | 0.911 | 0.818 | 0.038 | 0.951 | 0.935 | 0.083 | 0.079 |
| 3-5 | Peer s_w (LODO w) | 0.911 | 0.823 | 0.037 | 0.952 | 0.937 | 0.073 | 0.075 |
| 3-5 | B alone (B VN, B answers) | 0.873 | 0.668 | 0.090 | 0.899 | 0.890 | 0.090 | 0.113 |
| 5-10 | A VN | 0.890 | 0.724 | 0.072 | 0.921 | 0.908 | 0.082 | 0.099 |
| 5-10 | A best self | 0.890 | 0.800 | 0.051 | 0.937 | 0.918 | 0.107 | 0.108 |
| 5-10 | Peer s | 0.890 | 0.732 | 0.065 | 0.919 | 0.907 | 0.098 | 0.107 |
| 5-10 | Peer s_w (LODO w) | 0.890 | 0.741 | 0.065 | 0.922 | 0.910 | 0.079 | 0.096 |
| 5-10 | B alone (B VN, B answers) | 0.812 | 0.587 | 0.164 | 0.829 | 0.823 | 0.132 | 0.170 |
| >10 | A VN | 0.902 | 0.741 | 0.061 | 0.930 | 0.919 | 0.087 | 0.089 |
| >10 | A best self | 0.902 | 0.816 | 0.039 | 0.946 | 0.930 | 0.090 | 0.088 |
| >10 | Peer s | 0.902 | 0.688 | 0.064 | 0.918 | 0.914 | 0.169 | 0.134 |
| >10 | Peer s_w (LODO w) | 0.902 | 0.733 | 0.061 | 0.928 | 0.919 | 0.086 | 0.090 |
| >10 | B alone (B VN, B answers) | 0.692 | 0.542 | 0.291 | 0.698 | 0.695 | 0.253 | 0.285 |

Over the 126 cells, the sign of Peer s vs A VN agrees between AUROC and AURC in 89% of cells (Peer s vs A best self: 91%).

**Reading.** The AUROC conclusions hold under AURC and selective accuracy. Peer zone: AURC Peer s 0.0210 / 0.0218 vs A VN 0.0349 / 0.0299 (0-1 / 1-2), about equal to A's in-sample best self (0.0207 / 0.0183); selacc@90 in 0-1 0.961 vs 0.949. In >10 Peer s is worse than A VN (AURC 0.0642 vs 0.0606) and s_w recovers A VN (0.0612). Calibration: in the peer zone s is as calibrated as VN (ECE 0.062 vs 0.064) with lower Brier (0.056 vs 0.063); in >10 the 50/50 s is badly calibrated (ECE 0.169 vs 0.087), which s_w fixes (0.086). B alone is worse than A VN on every metric in every bin.

## 7. Judge vs agreement, disagreement-only subset, and equivalence

Judge score = the judge's confidence that A's VN answer is right (llm_judge_by_sonnet55: Sonnet judging GPT-4.1; llm_judge_by_opus55: Opus judging Sonnet). Agreement p_B uses the judge model's own VN run. Disagree = judge model's VN answer != A's VN answer; on that subset A is right exactly when the judge model's own answer is wrong, so n is small and one class can be tiny. TOST-style equivalence: paired item bootstrap (2000), 90% CI of AUROC(judge) - AUROC(p_B) inside +-0.02.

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

**Reading.** 'Judge = agreement' holds only as 'within ~0.01, judge never worse'. On all items the judge minus agreement AUROC is -0.000 to +0.010 (8/9 positive); equivalence within +-0.02 is shown in 5/9 cells (GPT-4.1 mnli, GPT-4.1 boolq, GPT-4.1 winogrande, Sonnet anli, Sonnet winogrande); the others have upper 90% bounds +0.021 to +0.027, so a small judge advantage cannot be excluded there. On disagreement items (n 25-115) the judge is ahead in 7/9 cells but significant in only 1 (GPT-4.1 winogrande); this is where the judge's extra reading of A's answer would show, and the evidence is weak. Say 'equivalent within 0.02 on 5 of 9 cells, never significantly worse, possibly a small judge edge on disagreements'.

## 8. Counts and wording facts

| bin | cells | unordered pairs | datasets | same-family cells | mean A VN AUROC | mean B VN AUROC | A models (cells) | B models (cells) |
|---|---|---|---|---|---|---|---|---|
| 0-1 | 22 | 12 | 5 | 5 | 0.793 | 0.787 | Opus 5, Q235 5, Sonnet 4, DeepSeek 3, Q30 3, GPT-4.1 2 | GPT-4.1 6, Sonnet 4, DeepSeek 4, Q235 4, Opus 3, Llama8 1 |
| 1-2 | 13 | 11 | 4 | 0 | 0.797 | 0.746 | Sonnet 3, Q235 3, Opus 2, Q30 2, GPT-4.1 2, DeepSeek 1 | DeepSeek 5, GPT-4.1 4, Q30 2, Q235 1, Llama8 1 |
| 2-3 | 16 | 12 | 5 | 2 | 0.865 | 0.736 | Sonnet 7, Opus 5, GPT-4.1 2, Q235 1, DeepSeek 1 | Q30 5, DeepSeek 5, Q235 2, Llama8 2, GPT-4.1 1, Sonnet 1 |
| 3-5 | 18 | 16 | 6 | 1 | 0.793 | 0.668 | Opus 7, GPT-4.1 4, Sonnet 3, Q235 2, Q30 1, DeepSeek 1 | Q235 4, Llama8 4, DeepSeek 4, GPT-4.1 3, Q30 2, Sonnet 1 |
| 5-10 | 25 | 16 | 4 | 3 | 0.724 | 0.587 | GPT-4.1 5, Opus 5, Q235 5, Sonnet 4, DeepSeek 4, Q30 2 | Q30 10, Llama8 9, Q235 3, DeepSeek 2, GPT-4.1 1 |
| >10 | 32 | 16 | 5 | 1 | 0.741 | 0.542 | Opus 9, Sonnet 9, GPT-4.1 5, Q235 4, DeepSeek 4, Q30 1 | Llama8 19, Q30 8, Q235 2, DeepSeek 2, GPT-4.1 1 |

Totals: 126 cells, 21 unordered pairs, 12 same-family cells.

Sampling settings (from the code):
- VN for OpenAI / OpenAI-compatible models (GPT-4.1, Q235, Q30, Llama8, DeepSeek): client default temperature 0.0 (`models/base.py` ModelClient default `temperature=0.0`, sent by `models/openai_client.py`); JSON mode on. Qwen3-30B-A3B is sent with `chat_template_kwargs.enable_thinking = False` (`models/openai_compat.py`).
- Claude (Sonnet 5.5, Opus 5.5): `models/anthropic_client.py` sends no sampling parameters at all (the Claude 5 API rejects `temperature`), so VN uses the model's default sampling.
- vn_resample (`methods/vn_resample.py`): byte-identical VN prompt, one extra call at temperature 1.0 for OpenAI-style clients; for Claude the temperature is ignored (default sampling) and the request carries `request_tag = 'vn_resample_1'`, sent as `metadata.user_id`, only so the batch cache does not return the cached VN reply. The answer is the cached VN answer.
- TL (`methods/token_logprobs.py`): greedy (temperature 0), prompt asks for the bare label; confidence = exp(sum of log-probs of all generated output tokens) = sequence probability of the GENERATED label string. It is NOT normalised over the two labels (the first-token top-5 alternatives are only stored in `extra`). To score A's VN answer we use conf if TL's label == VN's label else 1 - conf, which assumes the other label gets the remaining mass.

vn_resample coverage (binary tasks): DeepSeek anli 1000/1000; DeepSeek boolq 1000/1000; DeepSeek dynasent_r2 479/480; DeepSeek mnli 999/1000; DeepSeek sst2 1000/1000; DeepSeek winogrande 1000/1000; GPT-4.1 anli 1000/1000; GPT-4.1 boolq 1000/1000; GPT-4.1 dynasent_r2 480/480; GPT-4.1 mnli 1000/1000; GPT-4.1 sst2 1000/1000; GPT-4.1 winogrande 1000/1000; Llama8 anli 1000/1000; Llama8 boolq 999/1000; Llama8 dynasent_r2 480/480; Llama8 mnli 1000/1000; Llama8 sst2 1000/1000; Llama8 winogrande 1000/1000; Q235 anli 995/1000; Q235 boolq 1000/1000; Q235 dynasent_r2 480/480; Q235 mnli 995/1000; Q235 sst2 1000/1000; Q235 winogrande 1000/1000; Q30 anli 1000/1000; Q30 boolq 1000/1000; Q30 dynasent_r2 480/480; Q30 mnli 1000/1000; Q30 sst2 1000/1000; Q30 winogrande 1000/1000; Sonnet anli 1000/1000; Sonnet boolq 1000/1000; Sonnet dynasent_r2 480/480; Sonnet mnli 1000/1000; Sonnet sst2 1000/1000; Sonnet winogrande 1000/1000.

**Reading.** Bins differ in who is in them. The >10 bin (32 cells, 16 unordered pairs) is mostly a strong answerer with a weak peer (B: Llama8 19, Q30 8, Q235 2, DeepSeek 2, GPT-4.1 1; A: Opus 9, Sonnet 9, GPT-4.1 5, Q235 4, DeepSeek 4, Q30 1); the 0-1 bin (22 cells, 12 pairs) holds 5 of the 12 same-family cells. Quote 'cells (unordered pairs)' per bin: 0-1 22 (12), 1-2 13 (11), 2-3 16 (12), 3-5 18 (16), 5-10 25 (16), >10 32 (16); total 126 cells from 21 pairs. Wording: Claude VN = default sampling (no temperature), others temperature 0; vn_resample = temperature 1.0 (Claude: default sampling + request tag); TL = probability of the generated label sequence, not normalised over the two labels.
