# Power check for held-out test 2 (peer-augmented self stack)

Code: `analysis/heldout2_power.py` (no API calls; reads results/ only). Record machinery = the frozen `analysis/heldout2_prereg.py`. Existing data = the 9 binary datasets already run (sst2, dynasent_r2, mnli, anli, boolq, winogrande, paws, strategyqa, fever). Contrast = AUROC(A's VN/TL/SJ logistic stack + p_B) - AUROC(the same stack without p_B); peer zone = calibration-half |gap| < 2.

## 1. Existing evidence (records as pre-registered)

Version (b) on existing data uses LEAVE-ONE-DATASET-OUT frozen weights (fit on the other 8 datasets), i.e. exactly what version (b) does on a new dataset.

| models | contrast | peer zone (pooled, two-way cluster 95% CI) |
|---|---|---|
| 6 (no Opus) | d_a | +0.044 [+0.025, +0.068], p1=0.0005 (69 rec / 35 cells / 8 ds) |
| 6 (no Opus) | d_b_perA_w2 | +0.032 [+0.011, +0.061], p1=0.0015 (69 rec / 35 cells / 8 ds) |
| 6 (no Opus) | d_b_perA_w5 | +0.029 [+0.013, +0.049], p1=0.0010 (69 rec / 35 cells / 8 ds) |
| 6 (no Opus) | d_b_pooled_w2 | +0.040 [+0.020, +0.067], p1=0.0005 (69 rec / 35 cells / 8 ds) |
| 6 (no Opus) | d_b_pooled_w5 | +0.041 [+0.019, +0.069], p1=0.0005 (69 rec / 35 cells / 8 ds) |
| 7 (with Opus) | d_a | +0.042 [+0.023, +0.066], p1=0.0005 (102 rec / 52 cells / 9 ds) |
| 7 (with Opus) | d_b_perA_w2_7 | +0.029 [+0.011, +0.054], p1=0.0005 (102 rec / 52 cells / 9 ds) |
| 7 (with Opus) | d_b_perA_w5_7 | +0.026 [+0.012, +0.045], p1=0.0005 (102 rec / 52 cells / 9 ds) |
| 7 (with Opus) | d_b_pooled_w2_7 | +0.039 [+0.018, +0.068], p1=0.0005 (102 rec / 52 cells / 9 ds) |
| 7 (with Opus) | d_b_pooled_w5_7 | +0.040 [+0.018, +0.069], p1=0.0005 (102 rec / 52 cells / 9 ds) |

Frozen-weight fitting rule chosen for the pre-registration: **pooled_w2** (one stack per self-signal set, pooled over the answerers that share it, fit on existing units with full-sample |gap| < 2): best leave-one-dataset-out transfer above.

Secondary contrasts on the existing data (6 models; descriptive):

- weaker zone (B weaker by 2-10): d_a +0.007 [+0.001, +0.017], p1=0.0190 (80 rec / 80 cells / 9 ds); d_b -0.010 [-0.035, +0.011], p1=0.8106 (80 rec / 80 cells / 9 ds)
- peer zone Double Check (SJ_A + p_B)/2 - SJ_A: +0.073 [+0.047, +0.095], p1=0.0005 (69 rec / 35 cells / 8 ds)
- peer zone Peer Check (VN_A + p_B)/2 - SJ_A: +0.065 [+0.034, +0.095], p1=0.0005 (69 rec / 35 cells / 8 ds)
- peer zone AURC, version (a) (negative = better): -0.009 [-0.016, -0.004], p1=1.0000 (69 rec / 35 cells / 8 ds)

Per dataset (6 models, peer zone):

| dataset | records | cells | mean d_a | mean d_b |
|---|---|---|---|---|
| anli | 5.0 | 3.0 | +0.038 | +0.037 |
| boolq | 8.0 | 4.0 | +0.041 | +0.041 |
| dynasent_r2 | 12.0 | 6.0 | +0.047 | +0.049 |
| fever | 4.0 | 2.0 | +0.025 | +0.035 |
| mnli | 12.0 | 6.0 | +0.062 | +0.060 |
| paws | 4.0 | 2.0 | +0.061 | +0.053 |
| sst2 | 20.0 | 10.0 | +0.040 | +0.026 |
| strategyqa | 4.0 | 2.0 | +0.021 | +0.012 |

VN accuracy (%) of the 6 models on the existing datasets:

| model | sst2 | dynasent_r2 | mnli | anli | boolq | winogrande | paws | strategyqa | fever |
|---|---|---|---|---|---|---|---|---|---|
| GPT-4.1 | 97.3 | 95.2 | 89.7 | 85.1 | 89.4 | 87.9 | 82.1 | 80.8 | 89.3 |
| Sonnet | 96.8 | 96.5 | 92.7 | 85.5 | 92.2 | 95.8 | 90.4 | 92.1 | 93.5 |
| Q235 | 97.6 | 92.9 | 90.5 | 80.2 | 90.9 | 82.5 | 85.9 | 79.4 | 83.9 |
| Q30 | 94.7 | 86.9 | 90.8 | 73.6 | 85.1 | 62.7 | 83.7 | 68.4 | 75.4 |
| Llama8 | 94.0 | 85.2 | 71.3 | 63.9 | 81.9 | 54.3 | 62.4 | 66.0 | 77.6 |
| DeepSeek | 96.3 | 93.8 | 90.5 | 80.9 | 89.3 | 78.0 | 79.0 | 74.9 | 83.7 |

## 2. Variance components of the record contrast (peer zone, 6 models, REML)

| contrast | REML mean | raw mean | sd dataset | sd answerer | sd cell | sd residual | records |
|---|---|---|---|---|---|---|---|
| d_a | +0.0478 | +0.0441 | 0.0000 | 0.0245 | 0.0000 | 0.0443 | 69 |
| d_b_pooled_w2 | +0.0434 | +0.0400 | 0.0108 | 0.0254 | 0.0000 | 0.0408 | 69 |

## 3. Simulated power of the planned design

Gap noise: disagreement rate ~= 0.560 x (err_A + err_B) (least squares over all existing pairs). Validation: replaying the 9 existing datasets' own accuracies through the record model gives 39.3 expected peer-zone cells (6 models) vs **35 observed** (records need >= 10 of 40 halves in the zone).

Each configuration: 1000 simulated studies; per simulated dataset a template's accuracies + N(0, 2^2) jitter; n per dataset as planned (csqa2 1000, citizenship 1000, bbh_binary 1000, ethics_cm 1000, pubmedqa 890, truthfulqa_bin 790, legal_diversity 1000, halueval_dialog 1000, processbench 1000, cladder 1000, implicature 716, dynahate 1000; the first D in that order); record contrasts = delta + dataset + answerer + cell effects + residual (REML components of section 2; residual variance x 1000/n). **Answerer effects fixed** (`fixed`, default): the 6 models are the same as in the existing data, so their effects are held at their REML BLUPs (centred on the existing peer-zone records, so the expected pooled mean is about delta); Opus, when added, gets a random answerer effect per study. `random`: every answerer effect redrawn per study (generalising to other models; pessimistic). Power = share of studies in which the pre-registered rule confirms (estimate > 0, one-sided two-way cluster-bootstrap p < .05, >= 3 cells and >= 2 datasets). `alt` = the same with a dataset-only cluster bootstrap (NOT pre-registered; shown as a design option). delta = 0 gives the false-positive rate; `obs` = the existing leave-one-dataset-out effect (version a +0.044, version b +0.040).

| models | scenario | D | n | answerer effects | E[peer records] | E[cells] | P(>=3 cells, >=2 ds) | version | size (delta=0) | power +0.02 | power +0.03 | power obs | alt size | alt +0.02 | alt +0.03 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 6 (no Opus) | hard | 12 | plan | fixed | 41.9 | 22.1 | 1.00 | b | 0.005 | 0.43 | 0.83 | 0.97 | 0.082 | 0.85 | 0.98 |
| 6 (no Opus) | hard | 12 | plan | fixed | 41.9 | 22.1 | 1.00 | a | 0.005 | 0.47 | 0.85 | 0.99 | 0.066 | 0.82 | 0.98 |
| 6 (no Opus) | wide | 12 | plan | fixed | 26.2 | 13.8 | 1.00 | b | 0.014 | 0.36 | 0.71 | 0.91 | 0.141 | 0.78 | 0.95 |
| 6 (no Opus) | wide | 12 | plan | fixed | 26.2 | 13.8 | 1.00 | a | 0.010 | 0.35 | 0.68 | 0.95 | 0.105 | 0.70 | 0.93 |
| 6 (no Opus) | all9 | 12 | plan | fixed | 89.0 | 46.1 | 1.00 | b | 0.009 | 0.67 | 0.97 | 1.00 | 0.090 | 0.96 | 1.00 |
| 6 (no Opus) | all9 | 12 | plan | fixed | 89.0 | 46.1 | 1.00 | a | 0.004 | 0.77 | 0.99 | 1.00 | 0.066 | 0.98 | 1.00 |

Sensitivity and reference rows (6 models, no Opus):

| models | scenario | D | n | answerer effects | E[peer records] | E[cells] | P(>=3 cells, >=2 ds) | version | size (delta=0) | power +0.02 | power +0.03 | power obs | alt size | alt +0.02 | alt +0.03 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 6 (no Opus) | hard | 12 | plan | random | 41.4 | 21.8 | 1.00 | b | 0.048 | 0.36 | 0.63 | 0.85 | 0.187 | 0.70 | 0.89 |
| 6 (no Opus) | hard | 12 | plan | random | 41.4 | 21.8 | 1.00 | a | 0.039 | 0.38 | 0.64 | 0.92 | 0.190 | 0.70 | 0.91 |
| 6 (no Opus) | hard | 11 | plan | fixed | 38.2 | 20.2 | 1.00 | b | 0.007 | 0.39 | 0.80 | 0.96 | 0.080 | 0.83 | 0.97 |
| 6 (no Opus) | hard | 6 | plan | fixed | 20.8 | 11.0 | 1.00 | b | 0.014 | 0.29 | 0.59 | 0.82 | 0.120 | 0.66 | 0.86 |
| 6 (no Opus) | hard | 6 | plan | fixed | 20.8 | 11.0 | 1.00 | a | 0.010 | 0.29 | 0.60 | 0.89 | 0.085 | 0.65 | 0.86 |

Fixed answerer effects used (version b, BLUP, centred): GPT-4.1 +0.026, Sonnet -0.021, Q235 -0.019, Q30 +0.001, Llama8 +0.034, DeepSeek -0.002


## 4. Reading for the frozen design (12 datasets, 6 models, no Opus)

Run 2026-11-30 (`python -m analysis.heldout2_power --sims 1000`), after the six extra datasets were added and before
any model call on any of the 12. Expected peer-zone cells: **22** if the new datasets are as hard as anli /
winogrande / strategyqa (hard), 14 if the model spread is 1.5x wider (wide), 46 if they look like the existing nine.

| scenario | E[peer cells] | power +0.02 (b / a) | power +0.03 (b / a) | power at observed +0.040 / +0.044 (b / a) | false-positive rate (b / a) |
|---|---|---|---|---|---|
| hard (base case) | 22.1 | 0.43 / 0.47 | **0.83 / 0.85** | 0.97 / 0.99 | 0.005 / 0.005 |
| wide model spread | 13.8 | 0.36 / 0.35 | 0.71 / 0.68 | 0.91 / 0.95 | 0.014 / 0.010 |
| like the existing nine | 46.1 | 0.67 / 0.77 | 0.97 / 0.99 | 1.00 / 1.00 | 0.009 / 0.004 |
| hard, answerer effects redrawn (pessimistic) | 21.8 | 0.36 / 0.38 | 0.63 / 0.64 | 0.85 / 0.92 | 0.048 / 0.039 |
| hard, one dataset lost (D = 11) | 20.2 | 0.39 / - | 0.80 / - | 0.96 / - | 0.007 / - |
| reference: the earlier 6-dataset draft | 11.0 | 0.29 / 0.29 | 0.59 / 0.60 | 0.82 / 0.89 | 0.014 / 0.010 |

Plainly: the 12-dataset design reaches ~80% power at +0.03 only in the base case (0.83 for the primary version b);
it is **below 80% at +0.03** if the new datasets spread the models more widely (0.71) or if the answerer effects do
not carry over from the existing data (0.63), and it is **not powered for +0.02** in any scenario but the easiest
(0.36-0.47 in the hard/wide cases). It is well powered (>= 0.91 in all fixed-effect scenarios) for the effect seen on
the existing data. The two-way cluster bootstrap stays conservative (false-positive rate 0.5-1.4% with fixed
answerer effects, at most 4.8% when they are redrawn). No further datasets are added (author decision: 12).
