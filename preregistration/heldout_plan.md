# Held-out Peer Check test: run plan

Pre-registration commit: **`2bc3ca85aa1ece6f65c4ce394f534affe717d940`** (`2bc3ca8`, "Pre-register held-out Peer
Check test; add held-out tasks"). It contains `preregistration/preregistration_heldout.md` (hypotheses, frozen w, procedure),
`preregistration/heldout_datasets.md`, `tasks/{paws,strategyqa,fever}.py` + registry, `analysis/heldout_prereg.py` and tests.
No held-out call had been made at commit time. Scope: VN / TL / SJ only (vn_multi and option_swap were dropped).

Held-out tasks: `paws`, `strategyqa`, `fever`, n=1000 each, seed 0. Methods: VN all 7 models; TL gpt-4.1 + Q235,
Q30, Llama8; SJ all 7 (incl. Opus).

## Dry-runs (2026-11-30, `--dry-run`, nothing submitted)

| job | round 1 (answer calls) | held back for round 2 (SJ, needs VN cached) | batch-tool estimate round 1 | batch-tool estimate round 2 |
|---|---|---|---|---|
| gpt-4.1: VN + TL + SJ, 3 tasks | 6,000 (VN 3,000 + TL 3,000) | 3,000 | $2.52 | $1.58 |
| claude-sonnet-5-5: VN + SJ, 3 tasks | 3,000 | 3,000 | $1.53 | $1.76 |
| claude-opus-5-5: VN + SJ, 3 tasks | 3,000 | 3,000 | $3.07 | $3.51 |

The batch tool's estimate is chars/3.5 input tokens + 60 output tokens per request at batch price (round 2 computed
with the same formula from the rendered SJ prompts). `--max-usd` is checked against that estimate **per round**, so
it is set to ~1.3x the larger round of each command.

## Cost estimate from measured tokens

Per (model, method): mean input/output tokens of the model's existing records on the six original datasets
(5,480 records each), input scaled by the held-out tasks' rendered prompt length (mean VN prompt: paws 828,
strategyqa 630, fever 586 characters vs 863 on the six, via the model's measured tokens/char); OpenAI/Anthropic at
Batch price (50%), DeepInfra at list price (`harness/pricing.py`). Opus SJ has no records on the six, so Sonnet's
SJ token counts are used for it.

| provider | model: VN / TL / SJ (USD) | total |
|---|---|---|
| OpenAI (batch) | gpt-4.1: 0.64 / 0.35 / 1.30 | **$2.28** |
| Anthropic (batch) | Sonnet: 1.53 / - / 3.19; Opus: 3.23 / - / 6.38 | **$14.33** |
| DeepInfra (sync) | Q235 0.07 / 0.03 / 0.17; Q30 0.09 / 0.05 / 0.19; Llama8 0.01 / 0.01 / 0.02; DeepSeek 0.14 / - / 0.23 | **$1.01** |
| **all** | | **$17.62** |

Claude SJ answers are long (~146 output tokens vs the tool's 60), so the measured estimate is above the batch tool's.

## Commands, in run order

Run each window's commands from `C:\Users\melvi\Documents\GitHub\confidence-map`. The windows are independent and
can run at the same time. Within one command, the batch tool runs the stages itself: round 1 = VN (+TL), round 2 =
SJ once VN is cached. A command that returns while batches are still running (after `--max-wait-s`, default 2 h)
is resumed by rerunning the **same** command.

**Window A: OpenAI batch**

```powershell
.\.venv\Scripts\python.exe -m harness.batch run --model gpt-4.1 --tasks paws strategyqa fever --methods verbalized_numeric token_logprobs llm_judge --n 1000 --max-usd 3.3
```

**Window B: Anthropic batch** (Sonnet, then Opus; or two windows)

```powershell
.\.venv\Scripts\python.exe -m harness.batch run --model claude-sonnet-5-5 --tasks paws strategyqa fever --methods verbalized_numeric llm_judge --n 1000 --max-usd 2.3
.\.venv\Scripts\python.exe -m harness.batch run --model claude-opus-5-5 --tasks paws strategyqa fever --methods verbalized_numeric llm_judge --n 1000 --max-usd 4.6
```

**Window C: DeepInfra (sync, 33 steps, `--workers 8`, cumulative budget = current cached spend + $1.01 + $2)**

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_heldout_open_models.ps1
```

**After A and B report "all cells complete"**, write the result rows from the cache (zero API calls):

```powershell
$py = ".\.venv\Scripts\python.exe"
foreach ($t in "paws","strategyqa","fever") {
  foreach ($c in @(@("gpt-4.1","verbalized_numeric"),@("gpt-4.1","token_logprobs"),@("gpt-4.1","llm_judge"),
                   @("claude-sonnet-5-5","verbalized_numeric"),@("claude-sonnet-5-5","llm_judge"),
                   @("claude-opus-5-5","verbalized_numeric"),@("claude-opus-5-5","llm_judge"))) {
    & $py -m harness.run --task $t --model $c[0] --method $c[1] --n 1000 --seed 0 --report-only
  }
}
```

**Then the pre-registered analysis** (no API calls):

```powershell
.\.venv\Scripts\python.exe -m analysis.heldout_prereg
```

It writes `reports/heldout_results.md`, `reports/tables/heldout_records.csv` and `reports/tables/heldout_cells_bh.csv`.
Report the results whatever the outcome (pre-registration section 5).
