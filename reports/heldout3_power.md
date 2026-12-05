# Power check for held-out test 3 (cross-fitted peer-augmented self stack, version a)

Code: `analysis/heldout3_power.py` (no API calls; reads `results/` and `reports/tables/heldout2_records.csv`). Contrast = AUROC(A's VN/TL/SJ logistic stack + p_B) - AUROC(the same stack without p_B), both cross-fitted on the calibration half (version a); peer zone = calibration-half |gap| < 2; the registered test of `analysis/heldout3_prereg.py` (two-way cluster bootstrap, one-sided alpha .05, >= 3 cells and >= 2 datasets).

**Assumption.** No model has been called on the 12 new datasets, so their accuracies, and hence how many (answerer, peer) pairs land in the peer zone, are unknown. They are simulated from accuracy templates of the 21 datasets already run. The base case is `test2` (each new dataset looks like one of test 2's 12 held-out datasets, which gave 27 peer-zone cells, 2.25 per dataset); the test-2 scenarios (`hard`, `wide`, `all9`) are kept for comparison.

## 1. Inputs

Variance components of the version-(a) peer-zone record contrast on test 2's 12 datasets (REML, 53 records): mean +0.0314 (REML +0.0323); sd dataset 0.0019, sd answerer 0.0236, sd cell 0.0000, sd residual 0.0293. Existing nine (reports/heldout2_power.md): sd answerer 0.0245, sd residual 0.0443, dataset and cell 0.

Fixed answerer effects (BLUPs of the test-2 REML, centred): GPT-4.1 +0.033, Sonnet -0.020, Q235 -0.022, Q30 +0.001, Llama8 +0.020, DeepSeek -0.005.

Gap noise: disagreement rate ~= 0.513 x (err_A + err_B), least squares over all ordered pairs of the 6 models on the 21 datasets. Validation: replaying test 2's 12 datasets with their own observed accuracies gives **29.6** expected peer-zone cells vs **27 observed**.

Planned n: proofwriter 1000, logicbench 1000, privacy_qa 1000, medec 1000, bigtom 1000, xcopa 1000, tabfact 1000, equibench 974, selfaware 1000, scitab 868, hc3 1000, supply_chain 1000 (total 11,842).

VN accuracy (%) of the 6 models on test 2's datasets (the `test2` templates):

| model | csqa2 | bbh_binary | ethics_cm | citizenship | truthfulqa_bin | pubmedqa | legal_diversity | halueval_dialog | processbench | cladder | implicature | dynahate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GPT-4.1 | 84.2 | 69.7 | 94.3 | 69.8 | 95.2 | 89.7 | 85.0 | 79.8 | 85.0 | 68.2 | 87.7 | 88.6 |
| Sonnet | 86.3 | 94.6 | 94.3 | 75.2 | 99.7 | 91.0 | 99.9 | 84.5 | 96.8 | 96.5 | 89.4 | 87.6 |
| Q235 | 79.3 | 72.0 | 88.2 | 60.5 | 90.5 | 88.5 | 76.1 | 61.7 | 88.2 | 61.8 | 84.2 | 83.3 |
| Q30 | 69.3 | 63.1 | 77.1 | 60.7 | 85.3 | 81.3 | 65.9 | 73.4 | 83.0 | 53.7 | 74.0 | 77.4 |
| Llama8 | 61.9 | 57.2 | 69.1 | 52.1 | 72.7 | 83.4 | 73.5 | 59.3 | 49.1 | 51.7 | 59.9 | 76.4 |
| DeepSeek | 77.3 | 63.8 | 90.9 | 63.9 | 91.5 | 89.1 | 87.1 | 69.2 | 87.6 | 63.4 | 82.4 | 82.8 |

## 2. Simulated power of the registered test (12 datasets, 6 models, version a)

1000 simulated studies per row; record contrast = delta + dataset + answerer + cell effects + residual (residual variance x 1000/n). `fixed`: the 6 answerers' effects held at their test-2 BLUPs (same models as test 2); `random`: redrawn per study (pessimistic). False-positive rate = delta 0.

| scenario | components | answerer effects | E[peer records] | E[peer cells] | P(>=3 cells, >=2 ds) | false-positive rate | power +0.02 | power +0.03 | power +0.031 (test 2 obs.) |
|---|---|---|---|---|---|---|---|---|---|
| test2: like test 2's twelve held-out datasets | test 2 | fixed | 56.2 | 29.5 | 1.00 | 0.000 | 0.73 | 0.99 | 0.99 |
| hard: as hard as anli / winogrande / strategyqa | test 2 | fixed | 40.8 | 21.5 | 1.00 | 0.000 | 0.53 | 0.95 | 0.96 |
| wide: hard, model spread 1.5x wider | test 2 | fixed | 25.4 | 13.4 | 1.00 | 0.004 | 0.46 | 0.88 | 0.90 |
| all9: like the existing nine | test 2 | fixed | 87.3 | 45.2 | 1.00 | 0.000 | 0.82 | 1.00 | 1.00 |
| test2: like test 2's twelve held-out datasets | test 2 | random | 55.2 | 28.9 | 1.00 | 0.050 | 0.57 | 0.84 | 0.86 |
| hard: as hard as anli / winogrande / strategyqa | test 2 | random | 40.5 | 21.3 | 1.00 | 0.050 | 0.50 | 0.78 | 0.80 |
| test2: like test 2's twelve held-out datasets | existing nine | fixed | 55.7 | 29.2 | 1.00 | 0.005 | 0.48 | 0.93 | 0.94 |

## 3. Reading (hand-written after the run above; 2026-12-01, before any model call on the 12 new datasets)

Run with `python -m analysis.heldout3_power --sims 1000`. The record model reproduces test 2's peer-zone yield
(29.6 expected vs 27 observed cells), so the base case (`test2`, ~30 cells) is the most credible scenario.

- **+0.03 (about test 2's estimate):** well powered, 0.84-1.00 in every scenario except hard datasets with answerer
  effects redrawn (0.78).
- **+0.02:** **below 80% in every scenario except `all9`** (0.82): 0.73 in the base case, 0.46-0.57 for hard or
  widely spread datasets or redrawn answerer effects, 0.48 with the larger existing-nine residual variance.
- The primary was chosen after seeing test 2's +0.031, so that number is likely an overestimate of the true effect
  (selection on a positive result); the +0.02 column is the cautious reading.
- The two-way cluster bootstrap is conservative with fixed answerer effects (false-positive rate 0-0.5%) and at
  nominal level when they are redrawn (5.0%).
- Compared with test 2's power table, the numbers at +0.03 are higher mainly because test 2's records were less
  noisy (residual sd 0.029) than the existing nine's (0.044); with the existing-nine components the base case gives
  0.93 at +0.03 and 0.48 at +0.02.
