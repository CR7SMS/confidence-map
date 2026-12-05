# Held-out test 3 (cross-fitted peer-augmented self stack): plan, power, costs, commands

Status (2026-12-01): **prepared, not registered, nothing spent.** The registration commit (made by the author) contains
the pre-registration `preregistration/preregistration_heldout3.md`, the analysis code, the 12 tasks and their tests, the power
and cost code, this file and the run script. No model has been called on any of the 12 datasets.

Registration commit: **`fabf0f414a0cc8622431280f151efd6b4700c754`** (2026-12-01 18:41 -08:00; this line was added after the commit, so it is the only difference between this file and its registered version)

Claim under test: in the peer zone (peer B within +-2 accuracy points of answerer A on a calibration half), a logistic
stack of A's own signals (VN, SJ, TL where available) **plus** B's converted verbalized confidence beats the same stack
**without** B, with both stacks **fit on a labelled half of the new dataset** (version a, cross-fitted). Single
primary test, one-sided alpha 0.05. Test 2's frozen-weight version (b), test 2's primary, which did not confirm there,
is reported descriptively only. Why a third test: test 2's H1 (version b) failed while its gated version-(a) estimate
was positive (+0.031 [+0.012, +0.058]); choosing version (a) as primary was decided after seeing that, hence 12 new
datasets (pre-registration section 0). 6 models, **no Opus**.

## 1. Datasets (details: `preregistration/heldout3_datasets.md`)

| task | family | n | filter | license |
|---|---|---|---|---|
| proofwriter | ProofWriter CWA, proof depth 3-5 (true/false) | 1,000 of 6,706 | QDep 3-5 | CC BY per AI2 (unconfirmed) |
| logicbench | LogicBench BQA, 25 inference patterns (yes/no, 65/35) | 1,000 of 1,520 | - | MIT |
| privacy_qa | LegalBench privacy_policy_qa (relevant / irrelevant) | 1,000 of 10,923 | - | MIT |
| medec | MEDEC-MS error flag, test + validation, note text only | 1,000 of 1,171 | - | CC-BY-4.0 |
| bigtom | BigToM, 6 conditions per story, A/B | 1,000 of 1,200 | - | MIT |
| xcopa | XCOPA, 11 languages pooled (1/2) | 1,000 of 5,500 | - | CC-BY-4.0 |
| tabfact | TabFact test (entailed / refuted) | 1,000 of 10,951 | conflicting duplicates dropped; VN <= 2,500 | CC-BY-4.0 / MIT |
| equibench | EquiBench OJ_A / OJ_V / OJ_VA / DCE (DCE drops out) | 974 (all) | VN <= 2,500 | MIT (HF) / Apache-2.0 (GitHub) |
| selfaware | SelfAware answerability (70/30) | 1,000 of 3,369 | - | CC-BY-SA-4.0, research use |
| scitab | SciTab, NEI dropped (supported / refuted) | 868 (all) | NEI dropped | MIT |
| hc3 | HC3, one human + one ChatGPT answer per question | 1,000 of 43,758 | VN <= 2,500 | CC-BY-SA-4.0 / source licenses |
| supply_chain | LegalBench supply_chain_disclosure_* x10 (yes/no, 72/28) | 1,000 of 2,087 | VN <= 4,000 | CC-BY-4.0 |

11,842 items per (model, method). Length filters are on the rendered VN prompt, applied to the whole pool before the
seed-0 sample.

## 2. Power (full tables: `reports/heldout3_power.md`, `reports/tables/heldout3_power.csv`; code `analysis/heldout3_power.py`)

No results exist on the new datasets, so peer-zone yield is simulated from accuracy templates (the record model
reproduces test 2's yield: 29.6 expected vs 27 observed cells). Effect heterogeneity from test 2's version-(a)
peer-zone records. Power of the registered rule (1,000 simulated studies per row):

| scenario | E[peer cells] | +0.02 | +0.03 | +0.031 (test 2) | false-positive rate |
|---|---|---|---|---|---|
| like test 2's twelve (base case) | 30 | 0.73 | **0.99** | 0.99 | 0.000 |
| hard (anli / winogrande / strategyqa) | 22 | 0.53 | 0.95 | 0.96 | 0.000 |
| hard, wide model spread | 13 | 0.46 | 0.88 | 0.90 | 0.004 |
| like the existing nine | 45 | 0.82 | 1.00 | 1.00 | 0.000 |
| test 2-like, answerer effects redrawn | 29 | 0.57 | 0.84 | 0.86 | 0.050 |
| hard, answerer effects redrawn | 21 | 0.50 | 0.78 | 0.80 | 0.050 |

Well powered for +0.03 (0.78-1.00); **below 80% for +0.02** in every scenario but the easiest (0.46-0.73). Since the
primary was picked after seeing +0.031, the true effect may be smaller. Stated in pre-registration section 7.

## 3. Costs

### Batch-tool dry-runs (2026-12-01, `--dry-run`: no client is created, nothing submitted; `cache/` and `batch_state/` verified unchanged)

| job | round 1 (answer calls) | held back for round 2 (SJ, needs VN cached) | batch-tool estimate round 1 | round 2 (same formula, SJ prompts ~1.3x VN) |
|---|---|---|---|---|
| gpt-4.1: VN + TL + SJ, 12 tasks | 23,678 (VN 11,842 + TL 11,842, 6 identical requests deduplicated) | 11,842 | $14.80 | ~$9.6 |
| claude-sonnet-5-5: VN + SJ, 12 tasks | 11,839 (3 deduplicated) | 11,842 | $8.47 | ~$11.0 |

The batch tool's estimate is chars/3.5 input tokens + 60 output tokens per request at Batch price; `--max-usd` is
checked per round, so it is set to ~1.3x the larger round, as in test 2 (gpt-4.1 **20**, Sonnet **15**).

### Estimate from measured tokens (`python -m analysis.heldout3_costs`)

Per (model, method): mean input/output tokens of the model's records on the 21 datasets already run (19,876 records
each; test 2's method used only the existing nine, and underestimated test 2's actual billed spend, $41.47 estimated
vs $50.48 measured, mostly because Sonnet's outputs on test 2 were longer), input scaled per new dataset by its mean
rendered VN prompt length (proofwriter 1,469, logicbench 1,022, privacy_qa 884, medec 1,431, bigtom 1,267, xcopa 793,
tabfact 1,525, equibench 1,407, selfaware 842, scitab 1,549, hc3 1,554, supply_chain 2,935 characters); 11,842 items
per (model, method). OpenAI/Anthropic at Batch price (50%), DeepInfra at list.

| provider | model: VN / TL / SJ (USD) | total |
|---|---|---|
| OpenAI (batch) | gpt-4.1: 4.56 / 3.13 / 7.72 | **$15.41** |
| Anthropic (batch) | Sonnet: 12.37 / - / 20.74 | **$33.11** |
| DeepInfra (sync, list) | Q235 0.47 / 0.30 / 0.93; Q30 0.60 / 0.40 / 1.05; Llama8 0.09 / 0.06 / 0.13; DeepSeek 1.09 / - / 1.54 | **$6.65** |
| **total (no Opus)** | | **$55.17** |

Caveats: xcopa's non-Latin scripts tokenise to more tokens per character than the basis datasets (small effect: the
non-template part of an xcopa prompt is short); supply_chain is the most expensive dataset (~2x the mean prompt).
Cached spend so far (all runs, list price): $344.39.

### Balances and top-ups

Balances given as of 2026-11-30: Anthropic ~$13, OpenAI ~$21, DeepInfra ~$4. Test 2 has since been run; its measured
billed spend was Anthropic $32.61, OpenAI $12.51, DeepInfra $5.35, so check the current balances first. Need = the
estimate above + 20% margin (test 2 ran 22% over its estimate):

| provider | need (estimate + 20%) | top-up if the 2026-11-30 balance is still there | top-up if test 2's spend came out of it |
|---|---|---|---|
| Anthropic | ~$40 | ~$27 | ~$40 (balance exhausted by test 2) |
| OpenAI | ~$18.5 | none (but only ~$2.5 headroom) | ~$10 (21 - 12.51 = ~$8.5 left) |
| DeepInfra | ~$8 | ~$4 | ~$8 |

## 4. Commands, in run order (only after the registration commit)

Run from `C:\Users\melvi\Documents\GitHub\confidence-map`. Windows A-C are independent and run at the same time.
Within one batch command the tool runs the stages itself (round 1 = VN (+TL), round 2 = SJ once VN is cached); if a
command returns while batches are still running (after `--max-wait-s`), rerun the **same** command to resume.

**Window A: OpenAI batch (gpt-4.1: VN, TL, SJ)**

```powershell
.\.venv\Scripts\python.exe -m harness.batch run --model gpt-4.1 --tasks proofwriter logicbench privacy_qa medec bigtom xcopa tabfact equibench selfaware scitab hc3 supply_chain --methods verbalized_numeric token_logprobs llm_judge --n 1000 --max-usd 20 --max-wait-s 86400
```

**Window B: Anthropic batch (claude-sonnet-5-5: VN, SJ)**

```powershell
.\.venv\Scripts\python.exe -m harness.batch run --model claude-sonnet-5-5 --tasks proofwriter logicbench privacy_qa medec bigtom xcopa tabfact equibench selfaware scitab hc3 supply_chain --methods verbalized_numeric llm_judge --n 1000 --max-usd 15 --max-wait-s 86400
```

**Window C: DeepInfra (sync; 132 steps with a step counter `[k/132]`, `--workers 8`; VN for all 4, TL for Q235 /
Q30 / Llama8, SJ for all 4; cumulative budget = cached spend at start + $6.65 + $60 slack for the parallel batch
jobs, i.e. about $412 if started now)**

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_heldout3_open_models.ps1
```

**After A and B report "all cells complete"**, write the result rows from the cache (zero API calls):

```powershell
$py = ".\.venv\Scripts\python.exe"
foreach ($t in "proofwriter","logicbench","privacy_qa","medec","bigtom","xcopa","tabfact","equibench","selfaware","scitab","hc3","supply_chain") {
  foreach ($c in @(@("gpt-4.1","verbalized_numeric"),@("gpt-4.1","token_logprobs"),@("gpt-4.1","llm_judge"),
                   @("claude-sonnet-5-5","verbalized_numeric"),@("claude-sonnet-5-5","llm_judge"))) {
    & $py -m harness.run --task $t --model $c[0] --method $c[1] --n 1000 --seed 0 --report-only
  }
}
```

**Then the pre-registered analysis** (no API calls):

```powershell
.\.venv\Scripts\python.exe -m analysis.heldout3_prereg
```

It writes `reports/heldout3_results.md` and `reports/tables/heldout3_records.csv` (and refuses to write anything while no
VN results exist on the 12 datasets). Report the result whatever it is.
