# Held-out test 2 (peer-augmented self stack): plan, power, costs, commands

Status (2026-11-30): **frozen, nothing spent.** Registration commit: see the line below (filled in right after the
commit; the commit contains the pre-registration `preregistration/preregistration_heldout2.md`, the analysis code, the 12 tasks
and their tests, this file and the run script). No model has been called on any of the 12 datasets.

Registration commit: **`c7a0a5191c9917928de60a5473e5faa5a4dc55c9`** (2026-11-30 19:41 -08:00; this line was added
after the commit, so it is the only difference between this file and its registered version).

Claim under test (exploratory, `reports/explore_round2.md`): in the peer zone (peer B within +-2 accuracy points of
answerer A on a calibration half), a logistic stack of A's own signals (VN, SJ, TL where available) **plus** B's
converted verbalized confidence beats the same stack **without** B. Primary test: version (b), stack weights frozen
from the 9 existing datasets (label-free on the new data); version (a), cross-fitted weights, tested next (fixed
sequence). 6 models, **no Opus** (author decision).

## 1. Datasets (details: `preregistration/heldout2_datasets.md`)

| task | family | n | license |
|---|---|---|---|
| csqa2 | commonsense assertions, adversarially collected | 1,000 of 2,541 | CC-BY-4.0 |
| bbh_binary | BBH causal_judgement + formal_fallacies + navigate + web_of_lies + sports_understanding | 1,000 of 1,187 | MIT |
| ethics_cm | ETHICS commonsense morality, hard test, short | 1,000 of 1,704 | MIT |
| citizenship | LegalBench international_citizenship_questions (closed-book law) | 1,000 of 9,306 | CC-BY-4.0 (confirmed: task README + GLOBALCIT on Cadmus) |
| truthfulqa_bin | TruthfulQA binary choice (2025) | 790 | Apache-2.0 |
| pubmedqa | PubMedQA PQA-L yes/no, no conclusion shown (kept; sensitivity analysis without it) | 890 | MIT |
| legal_diversity | LegalBench diversity_1..6 (rule application) | 1,000 of 1,800 | CC-BY-4.0 |
| halueval_dialog | HaluEval dialogue hallucination detection | 1,000 of 10,000 | MIT |
| processbench | ProcessBench GSM8K + MATH step verification | 1,000 of 1,400 | Apache-2.0 |
| cladder | CLadder formal causal inference | 1,000 of 10,112 | MIT |
| implicature | LUDWIG conversational implicature | 716 | MIT |
| dynahate | DynaHate adversarial hate speech, test split | 1,000 of 4,120 | CC-BY-4.0 |

11,396 items per (model, method).

## 2. Power (full tables: `reports/heldout2_power.md`, `reports/tables/heldout2_power.csv`; code `analysis/heldout2_power.py`)

Existing evidence (6 models, 9 datasets, same record machinery): peer-zone contrast version (a) +0.044
[+0.025, +0.068]; version (b) with leave-one-dataset-out frozen weights +0.040 [+0.020, +0.067].

Final design, 12 datasets, 6 models (1,000 simulated studies per row; power of version b / version a):

| scenario | E[peer cells] | +0.02 | +0.03 | observed (+0.040 / +0.044) | false-positive rate |
|---|---|---|---|---|---|
| hard (base case) | 22 | 0.43 / 0.47 | **0.83 / 0.85** | 0.97 / 0.99 | 0.005 / 0.005 |
| wide model spread | 14 | 0.36 / 0.35 | 0.71 / 0.68 | 0.91 / 0.95 | 0.014 / 0.010 |
| like the existing nine | 46 | 0.67 / 0.77 | 0.97 / 0.99 | 1.00 / 1.00 | 0.009 / 0.004 |
| hard, answerer effects redrawn | 22 | 0.36 / 0.38 | 0.63 / 0.64 | 0.85 / 0.92 | 0.048 / 0.039 |

~80% at +0.03 in the base case only; below 80% at +0.03 under a wider spread or non-transferring answerer effects;
not powered for +0.02. Stated as such in pre-registration section 7. No datasets beyond the 12 (author decision).

## 3. Costs

### Batch-tool dry-runs (2026-11-30, `--dry-run`, nothing submitted, nothing written)

| job | round 1 (answer calls) | held back for round 2 (SJ, needs VN cached) | batch-tool estimate round 1 | round 2 (same formula, SJ prompts ~1.3x VN) |
|---|---|---|---|---|
| gpt-4.1: VN + TL + SJ, 12 tasks | 22,722 (VN 11,396 + TL 11,396, 70 identical requests deduplicated) | 11,396 | $12.23 | ~$8 |
| claude-sonnet-5-5: VN + SJ, 12 tasks | 11,361 (35 deduplicated) | 11,396 | $7.15 | ~$9.3 |

The batch tool's estimate is chars/3.5 input tokens + 60 output tokens per request at Batch price; `--max-usd` is
checked per round, so it is set to ~1.3x the larger round (gpt-4.1 16, Sonnet 12).

### Estimate from measured tokens (`python -m analysis.heldout2_costs`)

Per (model, method): mean input/output tokens of the model's existing records on the 9 existing datasets (8,480
records each), input scaled per new dataset by its mean rendered VN prompt length (csqa2 694, bbh_binary 867,
ethics_cm 698, citizenship 792, truthfulqa_bin 782, pubmedqa 2,150, legal_diversity 950, halueval_dialog 1,235,
processbench 2,210, cladder 1,148, implicature 666, dynahate 781 characters); 11,396 items per (model, method).
OpenAI/Anthropic at Batch price (50%), DeepInfra at list.

| provider | model: VN / TL / SJ (USD) | total |
|---|---|---|
| OpenAI (batch) | gpt-4.1: 3.53 / 2.20 / 6.31 | **$12.04** |
| Anthropic (batch) | Sonnet: 8.40 / - / 15.77 | **$24.17** |
| DeepInfra (sync, list) | Q235 0.37 / 0.21 / 0.78; Q30 0.47 / 0.28 / 0.89; Llama8 0.07 / 0.05 / 0.11; DeepSeek 0.83 / - / 1.22 | **$5.26** |
| **total (no Opus)** | | **$41.47** |

Claude outputs are longer than the batch tool assumes (Sonnet VN ~68, SJ ~174 output tokens), so the measured
estimate is above the tool's for Anthropic. Cached spend so far (all runs, list price): $248.78.

## 4. Commands, in run order (only after the registration commit)

Run from `C:\Users\melvi\Documents\GitHub\confidence-map`. Windows A-C are independent and run at the same time.
Within one batch command the tool runs the stages itself (round 1 = VN (+TL), round 2 = SJ once VN is cached); if a
command returns while batches are still running (after `--max-wait-s`), rerun the **same** command to resume.

**Window A: OpenAI batch (gpt-4.1: VN, TL, SJ)**

```powershell
.\.venv\Scripts\python.exe -m harness.batch run --model gpt-4.1 --tasks csqa2 bbh_binary ethics_cm citizenship truthfulqa_bin pubmedqa legal_diversity halueval_dialog processbench cladder implicature dynahate --methods verbalized_numeric token_logprobs llm_judge --n 1000 --max-usd 16 --max-wait-s 86400
```

**Window B: Anthropic batch (claude-sonnet-5-5: VN, SJ)**

```powershell
.\.venv\Scripts\python.exe -m harness.batch run --model claude-sonnet-5-5 --tasks csqa2 bbh_binary ethics_cm citizenship truthfulqa_bin pubmedqa legal_diversity halueval_dialog processbench cladder implicature dynahate --methods verbalized_numeric llm_judge --n 1000 --max-usd 12 --max-wait-s 86400
```

**Window C: DeepInfra (sync; 132 steps with a step counter `[k/132]`, `--workers 8`; VN for all 4, TL for Q235 /
Q30 / Llama8, SJ for all 4; cumulative budget = cached spend at start + $5.26 + $60 slack for the parallel batch
jobs, i.e. about $315 if started now)**

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_heldout2_open_models.ps1
```

**After A and B report "all cells complete"**, write the result rows from the cache (zero API calls):

```powershell
$py = ".\.venv\Scripts\python.exe"
foreach ($t in "csqa2","bbh_binary","ethics_cm","citizenship","truthfulqa_bin","pubmedqa","legal_diversity","halueval_dialog","processbench","cladder","implicature","dynahate") {
  foreach ($c in @(@("gpt-4.1","verbalized_numeric"),@("gpt-4.1","token_logprobs"),@("gpt-4.1","llm_judge"),
                   @("claude-sonnet-5-5","verbalized_numeric"),@("claude-sonnet-5-5","llm_judge"))) {
    & $py -m harness.run --task $t --model $c[0] --method $c[1] --n 1000 --seed 0 --report-only
  }
}
```

**Then the pre-registered analysis** (no API calls):

```powershell
.\.venv\Scripts\python.exe -m analysis.heldout2_prereg
```

It writes `reports/heldout2_results.md` and `reports/tables/heldout2_records.csv`. Report the result whatever it is.
