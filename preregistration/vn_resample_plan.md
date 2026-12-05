# vn_resample: compute-matched self-consistency control for the peer second opinion

## Method

Paper's peer score for answering model A with partner B: `p_B = conf_B` if B's verbalized_numeric (VN) answer equals A's VN answer, else `1 - conf_B`; averaged score = `(conf_A + p_B) / 2`.

`vn_resample` (methods/vn_resample.py, prompt_version `v1_t1`) replaces B by A itself, sampled once more:

- Answer = A's cached VN answer (`reuses_answers_from = "verbalized_numeric"`; never a fresh answer call, an item without a cached VN answer raises). Accuracy is therefore identical to VN.
- ONE extra call with the byte-identical VN prompt (`VerbalizedNumeric().build_prompt`), JSON mode, temperature 1.0, parsed with the VN parser.
- `p_self = conf_resample` if resample answer == cached answer, else `1 - conf_resample`; confidence = `(conf_VN + p_self) / 2`. If the resample reply is unparsable the confidence is None (parse error recorded).
- Record `extra` = `resample_answer, resample_confidence, agree, p_self, vn_confidence, answer_source`; usage = the one new call.
- Claude 5 models take no sampling params, so Claude resamples use default sampling (as every other Claude run); OpenAI/DeepInfra use temperature 1.0.

## Why the request-hash fix

harness/batch.py keys its response store by the hash of the request kwargs. `AnthropicClient.build_request` drops temperature, so a Claude resample would be byte-identical to the cached VN request and the store would return the SAME reply (a fake "resample" that always agrees). Fix without touching the prompt: new optional `request_tag` threaded `ModelClient.generate -> _generate_once -> build_request` (all clients incl. both Batch clients, default None). For Anthropic it becomes the Messages `metadata={"user_id": "vn_resample_1"}` (verified: `anthropic` 1.13.0 `Messages.create` has a `metadata` parameter; it is not a sampling parameter and does not change the prompt). OpenAI / OpenAI-compatible ignore the tag: temperature 1.0 vs the VN run's 0.0 already changes the request. With no tag every existing request and hash is unchanged (tests/test_vn_resample.py asserts this for gpt-4.1 and claude-sonnet-5-5).

Caveat: if Anthropic ever returned identical replies for identical prompts regardless of metadata, this would not matter (sampling is stochastic); the tag only prevents the local store from deduplicating.

## Cost estimates (no money spent)

Measured from cache/ verbalized_numeric records (mean tokens per call, one resample call ~ one VN call), priced with harness/pricing.py. 6 datasets = 5,480 calls (sst2, dynasent_r2 480, mnli, anli, boolq, winogrande); DeepSeek-V3.2 on 4 datasets = 3,480 calls.

| Model | calls | in tok/call | out tok/call | sync USD | batch USD (50%) |
|---|---|---|---|---|---|
| gpt-4.1 | 5,480 | 204 | 13.0 | 2.80 | 1.40 |
| claude-sonnet-5-5 | 5,480 | 313 | 52.5 | 6.30 | 3.15 |
| claude-opus-5-5 | 5,480 | 313 | 58.4 | 13.25 | 6.63 |
| deepinfra Qwen3-235B-A22B-Instruct-2507 | 5,480 | 213 | 15.2 | 0.15 | no batch |
| deepinfra Qwen3-30B-A3B | 5,480 | 217 | 15.5 | 0.19 | no batch |
| deepinfra Llama-3.1-8B-Turbo | 5,480 | 208 | 15.4 | 0.03 | no batch |
| deepinfra DeepSeek-V3.2 (4 datasets) | 3,480 | 197 | 14.9 | 0.20 | no batch |

Total: about $22.4 sync-priced for the three paid-batch models ($11.2 at batch price) plus about $0.56 for the open models.

Dry-runs (`harness.batch run ... --methods vn_resample --dry-run`, 6 datasets, n 1000) planned correctly: 5,480 requests, 0 held back, for both gpt-4.1 and claude-sonnet-5-5. Their own estimates ($2.76 and $3.09 at batch price) are higher than the measured ones because the dry-run assumes 60 output tokens and chars/3.5 for input.

## Commands

Prerequisite: each model's verbalized_numeric records for all six datasets are cached (they are). Run from the repo root with `.\.venv\Scripts\python.exe`.

`--max-usd` is checked against the dry-run estimator (60 output tokens assumed), so it is set ~25% above THAT estimate (which already exceeds the measured cost). Re-run a `--dry-run` first to see the number for the model.

```powershell
$d = "sst2 dynasent_r2 mnli anli boolq winogrande"

# gpt-4.1 (OpenAI Batch; dry-run estimate $2.76)
.\.venv\Scripts\python.exe -m harness.batch run --model gpt-4.1 --tasks sst2 dynasent_r2 mnli anli boolq winogrande --methods vn_resample --n 1000 --max-usd 3.5

# claude-sonnet-5-5 (Anthropic Message Batches; dry-run estimate $3.09)
.\.venv\Scripts\python.exe -m harness.batch run --model claude-sonnet-5-5 --tasks sst2 dynasent_r2 mnli anli boolq winogrande --methods vn_resample --n 1000 --max-usd 4.0

# claude-opus-5-5 (dry-run estimate ~ $6.2, twice Sonnet's prices)
.\.venv\Scripts\python.exe -m harness.batch run --model claude-opus-5-5 --tasks sst2 dynasent_r2 mnli anli boolq winogrande --methods vn_resample --n 1000 --max-usd 8.0
```

Batches are resumable (`... status`, or rerun the same command). Afterwards write the results rows with a zero-call harness.run per cell (`--task <t> --method vn_resample --model <m> --n 1000`).

Open models (DeepInfra, no batch API; sync, temperature 1.0 is set by the method):

```powershell
foreach ($t in "sst2","dynasent_r2","mnli","anli","boolq","winogrande") {
  foreach ($m in "deepinfra/Qwen/Qwen3-235B-A22B-Instruct-2507","deepinfra/Qwen/Qwen3-30B-A3B","deepinfra/meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo") {
    .\.venv\Scripts\python.exe -m harness.run --task $t --method vn_resample --model $m --n 1000 --budget-usd 190
  }
}
# DeepSeek-V3.2: 4 datasets only
foreach ($t in "sst2","dynasent_r2","mnli","anli") {
  .\.venv\Scripts\python.exe -m harness.run --task $t --method vn_resample --model deepinfra/deepseek-ai/DeepSeek-V3.2 --n 1000 --budget-usd 190
}
```

Budget note: `--budget-usd` is CUMULATIVE over all cached spend. `harness.pricing.total_paid_spend` currently = $164.15 (list-priced, i.e. batch records count at full price). Open models alone need ~$0.56, so 164.15 + 0.56 + margin = 166 if run first. Batch-run records are also priced at list in the cache (+$2.80 gpt-4.1, +$6.30 Sonnet, +$13.25 Opus = $22.4), so if the batches are ingested first use 164.15 + 22.4 + 0.56 + margin = 190 (as written above). Recompute before running: `.\.venv\Scripts\python.exe -c "from pathlib import Path; from harness import pricing; print(pricing.total_paid_spend(Path('cache')))"`.
