# Pre-registration: held-out test of Peer Check

Frozen 2026-11-30, **before any model call on the held-out datasets**. This file, the task code, and the analysis
code `analysis/heldout_prereg.py` are committed together; the commit hash is the registration. Any later change to
these definitions is a deviation and will be reported as such next to the results. Results will be reported
**whatever the outcome**, including null or negative results, in the paper (main text or appendix) and in
`reports/heldout_results.md`.

## 1. Data

| dataset (`--task`) | family | n | pool | labels |
|---|---|---|---|---|
| `paws` | paraphrase identification | 1,000 | 8,000 (PAWS-Wiki labeled_final test) | paraphrase / not_paraphrase |
| `strategyqa` | yes/no multi-step reasoning, closed-book | 1,000 | 2,290 | yes / no |
| `fever` | fact verification, closed-book (SUPPORTS vs REFUTES, NEI dropped) | 1,000 | 6,505 | true / false |

Sample: `Task.load_items(1000, seed=0)`. Dataset ids, pinned revisions, splits, binarization and prompts:
`preregistration/heldout_datasets.md`. None of these families is among the six original datasets (sst2, dynasent_r2, mnli,
anli, boolq, winogrande), and none of the held-out data has been looked at beyond label counts and prompt lengths.

## 2. Models and methods run

Models (7): `gpt-4.1`, `claude-sonnet-5-5`, `claude-opus-5-5`, `deepinfra/Qwen/Qwen3-235B-A22B-Instruct-2507`,
`deepinfra/Qwen/Qwen3-30B-A3B`, `deepinfra/meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo`,
`deepinfra/deepseek-ai/DeepSeek-V3.2`.

| method | models | notes |
|---|---|---|
| `verbalized_numeric` (VN) | all 7 | the answer and its stated 0-100 confidence; prompt_version v1 |
| `token_logprobs` (TL) | gpt-4.1, Q235, Q30, Llama8 | models exposing logprobs (as on the original six) |
| `llm_judge` (SJ, self-judge) | all 7, incl. Opus | reuses the model's cached VN answer |

Settings as on the original six: `--n 1000 --seed 0`, temperature 0 (Claude 5 models: default sampling, no
temperature parameter), max output tokens 1024; OpenAI and Anthropic through the Batch APIs (`harness/batch.py`,
identical requests to the sync path), DeepInfra models through `harness.run` (sync). Run selection: run_id ending
`__n1000_seed0`, latest timestamp per (task, method, model), as `analysis.paper_tables.load`.
`vn_multi`, `option_swap` and every other method are **not** part of this confirmatory test.

## 3. Frozen Peer Check definition

For answering model A, peer B and item i (c = VN confidence in [0, 1], a = VN answer):

- p_B = c_B if a_B == a_A, else 1 - c_B
- **s = (c_A + p_B) / 2** (primary score; the answer scored is always A's VN answer, so accuracy = A's VN accuracy)
- learned-weight variant **s_w = w c_A + (1 - w) p_B**, with w fixed per gap bin (gap = acc_A - acc_B in points,
  bins [0,1), [1,2), [2,5), [5,10), [10,inf)), fit on the **six original datasets only**:

| gap bin (points) | 0-1 | 1-2 | 2-5 | 5-10 | >10 |
|---|---|---|---|---|---|
| **frozen w** | **0.45** | **0.65** | **0.80** | **0.90** | **1.00** |
| original cells in bin | 22 | 13 | 34 | 25 | 32 |
| mean AUROC of s_w at w (vs at 0.5) | 0.8657 (0.8654) | 0.8427 (0.8412) | 0.8504 (0.8452) | 0.7423 (0.7321) | 0.7410 (0.6875) |

Derivation (`python -m analysis.heldout_prereg --derive-weights`, `derive_weights()`): the 126 original headline
cells (7 models, 21 pairs, 6 datasets; answerer = the more accurate model on all items); per bin, w on the grid
0, 0.05, ..., 1 maximising the mean full-sample AUROC of s_w over the cells in the bin; ties -> w closest to 0.5.
The numbers are hard-coded as `FROZEN_W` in `analysis/heldout_prereg.py` and will not be refit on held-out data.

Self-only comparison scores for A, all on A's VN answer (method confidence c if the method's answer equals A's VN
answer, else 1 - c; missing -> dropped pairwise): VN, TL, SJ and (TL+VN)/2 (where TL exists).

## 4. Answerer, peer zone and cross-fitting (no leakage)

The answerer, the gap and the peer-zone membership are **not** taken from accuracy on the items being scored.
Procedure, per cell (unordered model pair x held-out dataset; 21 x 3 = 63 cells; items = the n=1000 sample where
both models have a VN confidence):

1. 20 random 2-fold item splits (`numpy.random.default_rng(seed).permutation(n)`, seeds 0-19; first floor(n/2)
   items = half 1). Each half serves once as the **calibration half C** and the other as the **evaluation half E**
   (40 records per cell).
2. On C only: A = the model with the higher VN accuracy on C (exact tie: the model listed first in the order
   GPT-4.1, Sonnet, Opus, Q235, Q30, Llama8, DeepSeek); gap = 100 (acc_A(C) - acc_B(C)); the record's gap bin and
   frozen w follow from this gap; A's **best self** = the highest-AUROC score on C among {VN, TL, SJ, (TL+VN)/2}
   available for A (ties: that order).
3. On E only: AUROC of s, s_w, A's VN and A's best self; record gains = differences on E.
4. **Peer zone** = records with C-gap < 2 points; **near parity** = C-gap < 1 point. Pooled estimates are the mean
   over the qualifying records (each record weighted equally; each cell contributes up to 40), pooled over the
   three datasets.

## 5. Hypotheses, metrics and decision rules

Primary metric: AUROC of the score against correctness of A's VN answer (rank formula, ties half credit).
Secondary metric: AURC (stepwise area under the risk-coverage curve, lower is better), reported as point
estimates for the same comparisons.

Uncertainty: item bootstrap, **2,000 draws**; for dataset t (index 0 paws, 1 strategyqa, 2 fever) the multinomial
item counts are drawn with `numpy.random.default_rng(0 + index)` over that dataset's item pool and shared by every
cell of the dataset (all records resampled jointly); a draw's pooled estimate is recomputed from its weighted
AUROCs; 95% CIs are percentile intervals; one-sided p = (#draws on the wrong side of 0 + 1) / (2,000 + 1).

- **H1 (primary).** In the peer zone, s improves on A's VN: pooled gain AUROC(s) - AUROC(A VN) > 0.
  *Confirmed* iff the estimate is > 0, the 95% CI lower bound is > 0, and the Benjamini-Hochberg-adjusted one-sided
  p (BH over the two primary p-values, H1 and H2) is < 0.05. If fewer than 3 distinct cells have any peer-zone
  record, H1 is *inconclusive* (reported as such, not as a failure or success).
- **H2 (primary).** The gain declines with the gap: OLS slope of the record gain (s vs A VN) on C-gap (points),
  over all records, is < 0. *Confirmed* iff the slope is < 0, the 95% CI upper bound is < 0, and the BH-adjusted
  one-sided p < 0.05.
- **H3 (secondary).** Near parity (C-gap < 1), s >= A's best self: pooled AUROC(s) - AUROC(A best self), estimate
  and 95% CI. *Supported* if CI > 0; *not detectably different* if the CI contains 0; *contradicted* if CI < 0.
- **Secondary, reported with CIs, no decision:** s_w (frozen w) vs A VN in the peer zone; s_w vs best self near
  parity; s vs best self in the peer zone; gain of s vs A VN per gap bin; AURC deltas; per-cell tests (split seed 0,
  fold 0 only: answerer/bin on C, paired item bootstrap 2,000 with seed 0 of AUROC(s) - AUROC(A VN) on E, two-sided
  p, BH over all 63 cells at FDR 5%; counts significantly better / worse).

**Replication verdict.** "Peer Check replicates on held-out task families" iff H1 and H2 are both confirmed.
H1 confirmed and H2 not: "near-parity gain replicates, gap dependence not shown". H1 not confirmed (and not
inconclusive): "the near-parity gain did not replicate", which will be stated in the paper as a limitation of the
original claim. H3 is reported in every case and never upgrades or downgrades the verdict.

## 6. Data handling

- Items with an unparsable VN confidence for either model are dropped from that cell only. Parse-failure counts per
  (model, dataset) are reported. A model's runs are used if complete (all 1,000 items cached); an incomplete run is
  completed (resumed) before analysis, never replaced.
- No item, model, dataset or cell is excluded after seeing results. No re-prompting or prompt changes after the first
  held-out call; a code bug that changes a stored answer or confidence is fixed, rerun for the affected cells, and
  disclosed.
- The six original datasets' numbers are not changed by this test; held-out results are reported separately and
  never pooled into the original-six tables.

## 7. Code

- Analysis: `analysis/heldout_prereg.py` (`python -m analysis.heldout_prereg` -> `reports/heldout_results.md`,
  `reports/tables/heldout_records.csv`, `reports/tables/heldout_cells_bh.csv`); builds on `analysis/review_checks.py`
  (peer_p, on_answer, crossfit_splits, AUROC/AURC, bootstrap helpers, BH) and `analysis/paper_tables.py` (run
  selection, weighted AUROC). Tests: `tests/test_heldout_prereg.py`.
- Tasks: `tasks/paws.py`, `tasks/strategyqa.py`, `tasks/fever.py` (registered in `tasks/__init__.py`); tests:
  `tests/test_heldout_tasks.py` (also pins the VN request hashes of the six original tasks).
- Runs: `harness/batch.py` (OpenAI, Anthropic), `harness/run.py` (DeepInfra); commands in `preregistration/heldout_plan.md`.
