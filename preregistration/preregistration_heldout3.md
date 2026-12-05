# Pre-registration 3: does a peer's verbalized confidence improve the answerer's task-fitted self-signal stack?

Registered by the git commit that adds this file together with `analysis/heldout3_prereg.py`,
`tests/test_heldout3_prereg.py`, `preregistration/heldout3_datasets.md`, the twelve task files and their tests, the power and
cost code and `preregistration/heldout3_plan.md`, **before any model call on the twelve new datasets**. Any later change to these
definitions is a deviation and will be reported as such next to the results. Results will be reported **whatever the
outcome**, including null or negative results, in the paper (main text or appendix) and in
`reports/heldout3_results.md`.

Registered by commit: **`fabf0f414a0cc8622431280f151efd6b4700c754`** (2026-12-01 18:41 -08:00; this line was added after the commit, so it is the only difference between this file and its registered version)

## 0. History: why a third test

- **Test 2** (`preregistration/preregistration_heldout2.md`, registered in commit `c7a0a5191c9917928de60a5473e5faa5a4dc55c9`)
  had a primary hypothesis H1 on version (b), the stack with weights frozen from the 9 existing datasets, and H2 on
  version (a), the stack cross-fitted on a labelled half of each new dataset, tested only if H1 was confirmed (fixed
  sequence).
- **Test 2's outcome** (`reports/heldout2_results.md`): H1 was **not confirmed**, +0.019 [-0.014, +0.053], one-sided
  p 0.14 (53 peer-zone records, 27 cells, 12 datasets). H2 was therefore **not tested**; its estimate, reported
  descriptively, was +0.031 [+0.012, +0.058], p 0.0005. Test 2 is reported as registered: the version-(a) result is
  descriptive there and is never relabelled as confirmed.
- **Why test 3.** Test 2's H1 failed while its sequentially gated version-(a) estimate was positive. Making version
  (a) the primary was decided **after seeing test 2's results**, so test 2 cannot confirm it. This test therefore
  evaluates version (a) as the single primary hypothesis on **twelve entirely new datasets** that no model has seen
  in this project, with everything else unchanged.
- Version (b) with test 2's frozen weights is reported here descriptively only; it was test 2's primary and did not
  confirm there.

## 1. Data

| dataset (`--task`) | family | n used | pool (after filters) | license |
|---|---|---|---|---|
| `proofwriter` | ProofWriter closed-world deduction, proof depth 3-5 | 1,000 | 6,706 | CC BY per AI2 (unconfirmed for this version) |
| `logicbench` | LogicBench BQA: propositional / first-order / non-monotonic inference patterns | 1,000 | 1,520 | MIT |
| `privacy_qa` | LegalBench privacy_policy_qa: is a policy clause relevant to a user question | 1,000 | 10,923 | MIT |
| `medec` | MEDEC-MS: does a clinical note contain a medical error (test + validation) | 1,000 | 1,171 | CC-BY-4.0 |
| `bigtom` | BigToM theory of mind, 6 conditions per story (A/B) | 1,000 | 1,200 | MIT |
| `xcopa` | XCOPA causal commonsense, 11 languages pooled | 1,000 | 5,500 | CC-BY-4.0 |
| `tabfact` | TabFact table fact verification (VN prompt <= 2,500 chars) | 1,000 | 10,951 | CC-BY-4.0 / MIT |
| `equibench` | EquiBench program equivalence, OJ_A / OJ_V / OJ_VA / DCE (VN prompt <= 2,500 chars) | 974 | 974 | MIT / Apache-2.0 |
| `selfaware` | SelfAware question answerability | 1,000 | 3,369 | CC-BY-SA-4.0 (research use) |
| `scitab` | SciTab scientific claim verification, "not enough info" dropped | 868 | 868 | MIT |
| `hc3` | HC3 human vs ChatGPT answer, one of each per question (VN prompt <= 2,500 chars) | 1,000 | 43,758 | CC-BY-SA-4.0 / source licenses |
| `supply_chain` | LegalBench supply_chain_disclosure_* (10 pooled; VN prompt <= 4,000 chars) | 1,000 | 2,087 | CC-BY-4.0 |

Total 11,842 items per model and method. Sample: `Task.load_items(1000, seed=0)` (pools under 1,000 used whole).
Length filters are applied to the rendered `verbalized_numeric` prompt of every pool row, deterministically, before
the seed-0 sample. Sources, pinned revisions, conversions, filters, licenses, caveats and the dropped candidates:
`preregistration/heldout3_datasets.md`. None of these families is among the 21 datasets already run (the existing nine and
test 2's twelve). No model has been called on the new datasets; nothing beyond label counts, prompt lengths, simple
text statistics and a few rendered prompts has been looked at.

## 2. Models and methods run

As in test 2. Models (6; **no Opus**): `gpt-4.1`, `claude-sonnet-5-5`, `deepinfra/Qwen/Qwen3-235B-A22B-Instruct-2507`,
`deepinfra/Qwen/Qwen3-30B-A3B`, `deepinfra/meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo`,
`deepinfra/deepseek-ai/DeepSeek-V3.2`.

| method | models | notes |
|---|---|---|
| `verbalized_numeric` (VN) | all 6 | answer + stated 0-100 confidence |
| `token_logprobs` (TL) | gpt-4.1, Q235, Q30, Llama8 | models exposing logprobs |
| `llm_judge` (SJ, self-judge) | all 6 | reuses the model's cached VN answer |

Settings as in test 2: `--n 1000 --seed 0`, temperature 0 (Claude: default sampling), max output tokens 1024; OpenAI
and Anthropic through the Batch APIs (`harness/batch.py`), DeepInfra through `harness.run` (sync). Run selection:
run_id ending `__n1000_seed0`, latest timestamp per (task, method, model) (`analysis.paper_tables.load`). No other
method is part of this test.

## 3. Scores (exact definitions; code `analysis/heldout2_prereg.py`, imported unchanged by `analysis/heldout3_prereg.py`)

For answerer A, peer B (ordered pairs of the 6 models, A != B, 30 per dataset), dataset t:

- Items: A's VN items with a confidence. A's **self signals** VN, TL (if run for A), SJ, each as confidence in A's VN
  answer (c if the method's answer equals A's VN answer, else 1 - c). A self signal missing on > 15% of A's items is
  dropped for that unit; otherwise items missing any kept signal are dropped.
- **Peer signal** p_B = c_B if B's VN answer == A's VN answer, else 1 - c_B (c_B = B's VN confidence). Items where B
  has no VN answer or no correctness are dropped.
- All signals enter as logits: logit(clip(x, 1e-4, 1 - 1e-4)). Correctness label = A's VN answer correct.
- **SELF** stack = logistic regression of correctness on A's kept self signals; **SELF+P** = the same plus p_B.
- **Version (a), cross-fitted (primary)**: per half (section 4), both stacks fit on the calibration half C (L2 penalty
  1 on standardised columns, unpenalised intercept, Newton-Raphson), scored on the evaluation half E.
- **Version (b), frozen (descriptive only)**: score = sum_k beta_k logit(x_k) with **test 2's frozen coefficients**,
  unchanged and never refit (`FROZEN` in `analysis/heldout2_prereg.py`; `analysis/heldout3_prereg.py` checks them
  against the values below before running):

  | answerers | keys | SELF [b0, b_VN, (b_TL), b_SJ] | SELF+P [b0, b_VN, (b_TL), b_SJ, b_pB] |
  |---|---|---|---|
  | GPT-4.1, Q235, Q30, Llama8 | VN, TL, SJ | [0.5303, -0.0153, 0.1428, 0.1360] | [0.5398, -0.0590, 0.1220, 0.1168, 0.1745] |
  | Sonnet, DeepSeek | VN, SJ | [1.5844, 0.1198, 0.2005] | [1.4298, -0.0171, 0.1630, 0.2195] |

- Peer Check PC = (c_A + p_B) / 2 (descriptive only).

## 4. Halves, zones and records (no leakage; unchanged from test 2)

1. Per unit (A, B, t): 20 random 2-fold item splits (`numpy.random.default_rng(seed).permutation(n)`, seeds 0-19;
   first floor(n/2) items = half 1); each half serves once as calibration half C and once as evaluation half E
   (40 halves). Halves where C or E has only one correctness class are skipped.
2. On C only: gap = 100 (acc_B(C) - acc_A(C)) with acc = VN accuracy; **peer zone** = |gap| < 2; **weaker zone** =
   -10 <= gap <= -2. Version (a) stacks are fit on C.
3. On E only: AUROC (and AURC) of every score; the half's contrast = metric(SELF+P) - metric(SELF).
4. **Record** = (A, B, t, zone): the mean of the half contrasts over the halves whose C-gap is in that zone; a record
   needs >= 10 of the 40 halves in the zone. A **cell** = unordered pair x dataset.

## 5. Hypothesis, inference and decision rule

Metric: AUROC of the score against correctness of A's VN answer (rank formula, ties half credit).

Inference for every pooled estimate (as in test 2): mean over the records; **two-way cluster bootstrap** over datasets
x answering models (2,000 draws, `numpy.random.default_rng(0)`; datasets and answerers resampled independently with
replacement, a record's weight = count(dataset) x count(answerer); draws with zero total weight dropped); 95%
percentile CI; one-sided p = (#draws with pooled mean <= 0 + 1) / (#valid draws + 1).

- **Primary hypothesis (the only test).** In the peer zone, adding peer B's converted VN confidence to A's
  cross-fitted self stack improves AUROC: pooled AUROC(SELF+P) - AUROC(SELF), version (a), > 0.
  - *Confirmed* iff the estimate is > 0 and the one-sided p < 0.05.
  - *Not confirmed* otherwise (when not inconclusive).
  - *Inconclusive* (reported as such, neither success nor failure) if the peer-zone records come from fewer than 3
    distinct cells or fewer than 2 datasets.
  - One primary test, so no multiplicity correction.
- **Descriptive only** (estimates with 95% CIs, no decision, no claim): version (b) with test 2's frozen weights in
  the peer zone; AURC delta of version (a) in the peer zone (negative = better); version (a) in the weaker zone; Peer
  Check - VN_A in the peer zone; the version-(a) contrast per dataset and per answering model. Nothing else is
  pre-registered. Any further analysis (e.g. how many labels the cross-fitted stack needs) is post hoc and will be
  labelled exploratory.

**Verdict wording.**
- Confirmed: "On twelve new task families, adding a peer's verbalized confidence to the answerer's own signal stack,
  with stack weights fit on a labelled half of each dataset, improves AUROC in the peer zone (estimate [95% CI])." The
  paper states that this primary was chosen after test 2 and that version (b), the label-free stack, did not confirm
  in test 2.
- Not confirmed: "The cross-fitted peer gain seen in test 2 was not shown on twelve new task families (estimate
  [95% CI], one-sided p)", reported as a limitation of the claim, with the power analysis (section 7) next to it and
  read as "not shown at this power", not as evidence of no effect.
- Inconclusive: "Too few peer-zone cells / datasets to test the claim", with the record and cell counts.

## 6. Data handling

- Items with an unparsable VN confidence (including provider refusals) are not in A's items (or are dropped as B's)
  for that unit only; parse-failure counts per (model, dataset, method) are reported. A model's runs are used if
  complete; an incomplete run is resumed before analysis, never replaced.
- No item, model, dataset, pair or record is excluded after seeing results. No prompt change after the first call on
  a new dataset; a code bug that changes a stored answer or confidence is fixed, the affected cells rerun, and the fix
  disclosed.
- Test 2's frozen coefficients are never refit. Results of the earlier 21 datasets are not changed by this test; new
  results are reported separately and never pooled into earlier tables.
- Opus is not run (author decision). Adding it would require an amendment committed **before** any call on the new
  datasets.

## 7. Power (from `reports/heldout3_power.md`, before any call)

No model has been run on the new datasets, so their accuracies (and hence the number of peer-zone pairs) are unknown;
they are simulated from accuracy templates of the 21 datasets already run. Effect heterogeneity from REML on test 2's
peer-zone version-(a) records (sd answerer 0.024, residual 0.029, dataset and cell ~0); the 6 answerers' effects held
at their test-2 estimates unless stated; 1,000 studies per row; the registered rule (version a):

| scenario for the new datasets | E[peer-zone cells] | true +0.02 | true +0.03 | +0.031 (test 2 estimate) | false-positive rate |
|---|---|---|---|---|---|
| like test 2's twelve (base case) | 30 | 0.73 | **0.99** | 0.99 | 0.000 |
| as hard as anli / winogrande / strategyqa | 22 | 0.53 | 0.95 | 0.96 | 0.000 |
| hard, model spread 1.5x wider | 13 | 0.46 | 0.88 | 0.90 | 0.004 |
| like the existing nine | 45 | 0.82 | 1.00 | 1.00 | 0.000 |
| like test 2, answerer effects redrawn (pessimistic) | 29 | 0.57 | 0.84 | 0.86 | 0.050 |
| hard, answerer effects redrawn (pessimistic) | 21 | 0.50 | 0.78 | 0.80 | 0.050 |
| like test 2, existing-nine variance components | 29 | 0.48 | 0.93 | 0.94 | 0.005 |

The design is well powered (>= 0.84 in all but one scenario) for a true effect of +0.03, about test 2's estimate; it
is **below 80% for +0.02 in every scenario but the most favourable** (0.46-0.73), and below 80% at +0.03 when the
datasets are hard and the answerer effects do not carry over (0.78). Because the version-(a) primary was chosen after
seeing test 2's +0.031, the true effect may well be smaller than +0.031 (selection on a positive estimate), so the
+0.02 column is the more cautious reading. A non-confirmation will be reported as "not shown at this power", with the
estimate and CI.

## 8. Code

- Analysis: `analysis/heldout3_prereg.py` (`python -m analysis.heldout3_prereg` -> `reports/heldout3_results.md`,
  `reports/tables/heldout3_records.csv`); dataset list `HELDOUT3`; signals, stacks, halves, records, bootstrap and the
  inconclusive rule are imported from `analysis/heldout2_prereg.py` (test 2, registered) without change. Tests:
  `tests/test_heldout3_prereg.py`.
- Tasks: `tasks/{proofwriter,logicbench,privacy_qa,medec,bigtom,xcopa,tabfact,equibench,selfaware,scitab,hc3,
  supply_chain}.py` with shared code `tasks/heldout3_base.py` (registered in `tasks/__init__.py`); tests:
  `tests/test_heldout3_tasks.py`.
- Power and costs: `analysis/heldout3_power.py` (`tests/test_heldout3_power.py`), `analysis/heldout3_costs.py`.
- Runs: `harness/batch.py` (OpenAI, Anthropic), `scripts/run_heldout3_open_models.ps1` (DeepInfra); commands and
  costs in `preregistration/heldout3_plan.md`.
