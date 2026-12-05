# Pre-registration 2: does a peer's verbalized confidence improve the answerer's own self-signal stack?

Registered by the git commit that adds this file together with `analysis/heldout2_prereg.py` (frozen weights
included), `tests/test_heldout2_prereg.py`, `preregistration/heldout2_datasets.md`, the twelve task files and their tests,
**before any model call on the twelve new datasets**; that commit's hash is the registration (it is recorded in
`preregistration/heldout2_plan.md`). Any later change to these definitions is a deviation and will be reported as such next to
the results. Results will be reported **whatever the outcome**, including null or negative results, in the paper
(main text or appendix) and in `reports/heldout2_results.md`.

Origin of the claim: exploratory analysis `analysis/explore_round2.py` / `reports/explore_round2.md` (lr:SELF+b.VN vs
the self-only stack, peer zone, about +0.03 AUROC on discovery and on the first held-out set). The power check for
this design is `analysis/heldout2_power.py` / `reports/heldout2_power.md`.

## 1. Data

| dataset (`--task`) | family | n used | pool | license |
|---|---|---|---|---|
| `csqa2` | commonsense assertions (CommonsenseQA 2.0 dev) | 1,000 | 2,541 | CC-BY-4.0 |
| `bbh_binary` | BIG-Bench Hard: causal_judgement, formal_fallacies, navigate, web_of_lies, sports_understanding pooled | 1,000 | 1,187 | MIT |
| `ethics_cm` | ETHICS commonsense morality, hard test, short scenarios | 1,000 | 1,704 | MIT |
| `citizenship` | LegalBench international_citizenship_questions (closed-book law) | 1,000 | 9,306 | CC-BY-4.0 |
| `truthfulqa_bin` | TruthfulQA binary choice (best true vs best false answer) | 790 | 790 | Apache-2.0 |
| `pubmedqa` | PubMedQA PQA-L yes/no, abstract without conclusion | 890 | 890 | MIT |
| `legal_diversity` | LegalBench diversity_1..6 pooled (legal rule application) | 1,000 | 1,800 | CC-BY-4.0 |
| `halueval_dialog` | HaluEval dialogue: is the response hallucinated? | 1,000 | 10,000 | MIT |
| `processbench` | ProcessBench GSM8K + MATH: is every solution step correct? | 1,000 | 1,400 | Apache-2.0 |
| `cladder` | CLadder formal causal inference | 1,000 | 10,112 | MIT |
| `implicature` | LUDWIG conversational implicature (indirect yes/no answers) | 716 | 716 | MIT |
| `dynahate` | Dynamically Generated Hate Speech, test split | 1,000 | 4,120 | CC-BY-4.0 |

Total 11,396 items per model and method. Sample: `Task.load_items(1000, seed=0)` (pools under 1,000 used whole).
Sources, pinned revisions, binarization, licenses, prompts and prompt lengths: `preregistration/heldout2_datasets.md`. None of
these families is among the 9 datasets already run (sst2, dynasent_r2, mnli, anli, boolq, winogrande, paws,
strategyqa, fever); `pubmedqa` is the closest (passage yes/no QA, like boolq) and is kept with a pre-specified
sensitivity analysis (section 5). No model has been called on the new datasets; nothing beyond label counts, prompt
lengths and a few rendered prompts has been looked at.

## 2. Models and methods run

Models (6; **no Opus**, author decision): `gpt-4.1`, `claude-sonnet-5-5`,
`deepinfra/Qwen/Qwen3-235B-A22B-Instruct-2507`, `deepinfra/Qwen/Qwen3-30B-A3B`,
`deepinfra/meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo`, `deepinfra/deepseek-ai/DeepSeek-V3.2`.

| method | models | notes |
|---|---|---|
| `verbalized_numeric` (VN) | all 6 | answer + stated 0-100 confidence; prompt_version as on the existing datasets |
| `token_logprobs` (TL) | gpt-4.1, Q235, Q30, Llama8 | models exposing logprobs (as on the existing datasets) |
| `llm_judge` (SJ, self-judge) | all 6 | reuses the model's cached VN answer |

Settings as on the existing datasets: `--n 1000 --seed 0`, temperature 0 (Claude: default sampling), max output
tokens 1024; OpenAI and Anthropic through the Batch APIs (`harness/batch.py`), DeepInfra through `harness.run`
(sync). Run selection: run_id ending `__n1000_seed0`, latest timestamp per (task, method, model)
(`analysis.paper_tables.load`). No other method is part of this test.

## 3. Scores (exact definitions; code `analysis/heldout2_prereg.py`)

For answerer A, peer B (ordered pairs of the 6 models, A != B, 30 per dataset), dataset t:

- Items: A's VN items with a confidence. A's **self signals** VN, TL (if run for A), SJ, each as confidence in A's VN
  answer (c if the method's answer equals A's VN answer, else 1 - c). A self signal missing on > 15% of A's items is
  dropped for that unit; otherwise items missing any kept signal are dropped.
- **Peer signal** p_B = c_B if B's VN answer == A's VN answer, else 1 - c_B (c_B = B's VN confidence). Items where B
  has no VN answer or no correctness are dropped.
- All signals enter as logits: logit(clip(x, 1e-4, 1 - 1e-4)). Correctness label = A's VN answer correct.
- **SELF** stack = logistic regression of correctness on A's kept self signals; **SELF+P** = the same plus p_B.
- **Version (a), cross-fitted**: per half (section 4), both stacks fit on the calibration half C (L2 penalty 1 on
  standardised columns, unpenalised intercept, Newton-Raphson), scored on the evaluation half E.
- **Version (b), frozen (label-free)**: score = sum_k beta_k logit(x_k) with the coefficients below, fit on the 9
  existing datasets only, never refit. The intercept does not affect AUROC/AURC. If a frozen key's signal was
  dropped for a unit (> 15% missing), its term is omitted and this is reported.

  Fitting rule (`derive_frozen()`, check with `python -m analysis.heldout2_prereg --derive-frozen`): units = ordered
  pairs of the 6 models on the 9 existing datasets with full-sample |gap| < 2 points; one fit per self-signal set,
  pooled over the answerers that share it, each unit weighted 1 (items 1/n_unit); same L2 logistic as version (a).
  Choice of rule: of four candidate rules (per answerer vs pooled by signal set; |gap| < 2 vs < 5), pooled-by-set
  transferred best leave-one-dataset-out on the existing data (`reports/heldout2_power.md` section 1; |gap| < 5 was
  within 0.001 and the |gap| < 2 window was kept because it matches the peer-zone definition).

  **Frozen weights (written in; identical to `FROZEN` in `analysis/heldout2_prereg.py`):**

  | answerers | keys | SELF [b0, b_VN, (b_TL), b_SJ] | SELF+P [b0, b_VN, (b_TL), b_SJ, b_pB] | training data |
  |---|---|---|---|---|
  | GPT-4.1, Q235, Q30, Llama8 | VN, TL, SJ | [0.5303, -0.0153, 0.1428, 0.1360] | [0.5398, -0.0590, 0.1220, 0.1168, **0.1745**] | 33 units, 8 datasets, 30,235 items |
  | Sonnet, DeepSeek | VN, SJ | [1.5844, 0.1198, 0.2005] | [1.4298, -0.0171, 0.1630, **0.2195**] | 20 units, 6 datasets, 18,379 items |

- Secondary fixed scores: **Peer Check** PC = (c_A + p_B) / 2; **Double Check** DC = (SJ_A + p_B) / 2.

## 4. Halves, zones and records (no leakage)

1. Per unit (A, B, t): 20 random 2-fold item splits (`numpy.random.default_rng(seed).permutation(n)`, seeds 0-19;
   first floor(n/2) items = half 1); each half serves once as calibration half C and once as evaluation half E
   (40 halves). Halves where C or E has only one correctness class are skipped.
2. On C only: gap = 100 (acc_B(C) - acc_A(C)) with acc = VN accuracy; **peer zone** = |gap| < 2; **weaker zone** =
   -10 <= gap <= -2 (B weaker by 2-10 points). Version (a) stacks are fit on C.
3. On E only: AUROC (and AURC) of every score; the half's contrast = metric(SELF+P) - metric(SELF), per version.
4. **Record** = (A, B, t, zone): the mean of the half contrasts over the halves whose C-gap is in that zone;
   a record needs >= 10 of the 40 halves in the zone. A **cell** = unordered pair x dataset.

## 5. Hypotheses, inference and decision rules

Primary metric: AUROC of the score against correctness of A's VN answer (rank formula, ties half credit).
Secondary metric: AURC (stepwise risk-coverage area, lower is better), estimates with CIs, no decision.

Inference for every pooled estimate: mean over the records; **two-way cluster bootstrap** over datasets x answering
models (2,000 draws, `numpy.random.default_rng(0)`; datasets and answerers resampled independently with replacement,
a record's weight = count(dataset) x count(answerer); draws with zero total weight dropped); 95% percentile CI;
one-sided p = (#draws with pooled mean <= 0 + 1) / (#valid draws + 1).

- **H1 (primary; version b, frozen weights).** In the peer zone, adding the peer improves A's frozen self stack:
  pooled AUROC(SELF+P) - AUROC(SELF) > 0. *Confirmed* iff the estimate is > 0 and the one-sided p < 0.05.
  *Inconclusive* (reported as such, neither success nor failure) if the peer-zone records come from fewer than 3
  distinct cells or fewer than 2 datasets.
- **H2 (version a, cross-fitted), fixed-sequence after H1.** Same contrast with cross-fitted stacks. Tested at
  one-sided 0.05 only if H1 is confirmed (fixed-sequence procedure; familywise alpha 0.05 over H1, H2); otherwise
  reported descriptively as "not tested". Same inconclusive rule.
- **Why (b) is primary.** The label-free version is the practically meaningful claim (no labelled data from the new
  task is needed to build the score). On the existing data both versions have about the same effect and power
  (`reports/heldout2_power.md`), so ordering (b) first costs little.
- **Secondary (95% CIs, no multiplicity correction, no decision on the main claim):**
  - S1: peer zone, DC - SJ_A (Double Check vs A's self-judge). *Supported* if CI > 0, *contradicted* if CI < 0.
  - S2: peer zone, PC - SJ_A (Peer Check vs A's self-judge). Same labels.
  - S3: weaker zone (B weaker by 2-10), SELF+P - SELF for versions (a) and (b): "a weaker peer gives no gain" is
    *supported* if the 95% CI upper bound is < +0.02, *contradicted* if the CI lower bound is > 0, else "not shown".
  - Sensitivity (descriptive): the H1 contrast re-pooled without `pubmedqa` (the dataset closest to an existing
    family), same bootstrap. It does not change the H1 verdict; if its CI excludes 0 while H1's does not (or vice
    versa) this is stated next to the verdict.
  - AURC deltas for H1/H2; PC - VN_A in the peer zone; H1 contrast per dataset; per-answerer means.

**Verdict wording.** H1 confirmed: "the peer-augmented frozen stack replicates on twelve new task families". H1 and H2
confirmed: "... with frozen and with task-fitted weights". H1 not confirmed (not inconclusive): "the gain did not
replicate on new task families", stated in the paper as a limitation of the exploratory claim, together with the
estimate and CI. The power analysis (section 7) is reported next to the verdict so that a null is read correctly.

## 6. Data handling

- Items with an unparsable VN confidence (including provider refusals, e.g. on `dynahate`) are not in A's items (or
  are dropped as B's) for that unit only; parse-failure counts per (model, dataset, method) are reported. A model's
  runs are used if complete; an incomplete run is resumed before analysis, never replaced.
- No item, model, dataset, pair or record is excluded after seeing results. No prompt change after the first call on
  a new dataset; a code bug that changes a stored answer or confidence is fixed, the affected cells rerun, and the fix
  disclosed.
- The frozen coefficients are never refit on the new data. The existing 9 datasets' numbers are not changed by this
  test; new results are reported separately and never pooled into existing tables.
- Opus is not run (author decision). Adding it would require an amendment committed **before** any call on the new
  datasets.

## 7. Power (from `reports/heldout2_power.md` section 4, before any call)

Simulated with the record machinery of this file, effect heterogeneity from REML on the existing 9 datasets
(answerer sd ~0.025, residual sd ~0.04), the 12 datasets with their planned n, the 6 answerers' effects held at their
existing estimates unless stated, 1,000 studies per row; P(confirm H1) = power of the primary test (version b), with
version (a) after the slash:

| scenario for the new datasets | E[peer-zone cells] | true +0.02 | true +0.03 | +0.040 / +0.044 (existing effect) | false-positive rate |
|---|---|---|---|---|---|
| as hard as anli / winogrande / strategyqa (base case) | 22 | 0.43 / 0.47 | **0.83 / 0.85** | 0.97 / 0.99 | 0.005 / 0.005 |
| model spread 1.5x wider | 14 | 0.36 / 0.35 | 0.71 / 0.68 | 0.91 / 0.95 | 0.014 / 0.010 |
| like the existing nine | 46 | 0.67 / 0.77 | 0.97 / 0.99 | 1.00 / 1.00 | 0.009 / 0.004 |
| base case, answerer effects redrawn (pessimistic) | 22 | 0.36 / 0.38 | 0.63 / 0.64 | 0.85 / 0.92 | 0.048 / 0.039 |

The design is powered at ~80% for +0.03 in the base case only (0.83), below 80% for +0.03 under a wider model spread
(0.71) or non-transferring answerer effects (0.63), not powered for +0.02 (0.36-0.47 outside the easiest scenario),
and well powered for the effect seen on the existing data (0.85-1.00). The two-way cluster bootstrap is conservative
here (false-positive rate 0.4-4.8% at nominal 5%). A non-confirmation must be read with this in mind and will be
reported as "not shown at this power", with the estimate and CI, not as evidence of no effect.

## 8. Code

- Analysis: `analysis/heldout2_prereg.py` (`python -m analysis.heldout2_prereg` -> `reports/heldout2_results.md`,
  `reports/tables/heldout2_records.csv`); dataset list `HELDOUT2` (the 12 tasks above); self-contained except for run
  selection (`analysis/paper_tables.py`) and AUROC / AURC / split / on_answer helpers (`analysis/review_checks.py`).
  Tests: `tests/test_heldout2_prereg.py`.
- Tasks: `tasks/{csqa2,bbh_binary,ethics_cm,citizenship,truthfulqa_bin,pubmedqa,legal_diversity,halueval_dialog,
  processbench,cladder,implicature,dynahate}.py` (registered in `tasks/__init__.py`); tests:
  `tests/test_heldout2_tasks.py`.
- Power and costs: `analysis/heldout2_power.py` (`tests/test_heldout2_power.py`), `analysis/heldout2_costs.py`.
- Runs: `harness/batch.py` (OpenAI, Anthropic), `scripts/run_heldout2_open_models.ps1` (DeepInfra); commands and
  costs in `preregistration/heldout2_plan.md`.
