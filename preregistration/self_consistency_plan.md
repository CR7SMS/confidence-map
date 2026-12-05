# Self-consistency baseline: plan (prepared 2026-11-28, nothing paid has been run)

Method: Wang et al. 2023. k label-only samples per item at temperature 1, majority vote, confidence = vote share
(`methods/self_consistency.py`, `prompt_version = v1_n{k}_t{T}`).

## What changed and why

The k samples of an item were byte-identical requests. In the Batch path (`harness/batch.py`) identical requests
share one `request_hash`, so all k "samples" would have been the SAME stored response (degenerate: confidence always 1).
Claude also takes no temperature, so nothing distinguished the requests there.

- `SelfConsistency.run` passes `request_tag=f"sc{i}"` for sample i. The prompt text is unchanged.
- Anthropic: the tag goes to `metadata.user_id` (already implemented) -> distinct hashes, no effect on the model.
- OpenAI (`models/openai_client.py`): tags of the form `sc<i>` set the documented chat-completions `seed` = i+1
  (present in openai 3.28.0's `chat.completions.create`). Untagged requests, and the `vn_resample_1` tag, are
  byte-identical to before (tested), so already-stored VN / token_logprobs / vn_resample batch responses keep their hash.
- OpenAI-compatible (DeepInfra): tag ignored, no seed (`sends_seed = False`); sync calls are not cached per request,
  and I could not confirm from code/docs that DeepInfra honours `seed`.
- Batch planning: a Batch client raises on the first missing response, so an item would have exposed one sample per
  round (k rounds). `SelfConsistency.run` now collects every missing sample and raises one `NeedResponse` carrying
  the others (`.more`); `plan_round` adds them all, so round 1 plans k requests per item.
- `harness.batch` gained `--samples` and `--sample-temperature` (default: unchanged, run.py defaults 5 / 1.0),
  forwarded to `run.parse_args` in `plan_round`.
- Tests: `tests/test_self_consistency_tags.py` (322 tests pass in total).

Caveat: Claude's default sampling temperature is 1.0, so Claude samples are at temperature 1 only implicitly.
OpenAI `seed` is best-effort determinism: it makes requests distinct and reproducible-ish, not independent by design;
different seeds still give different draws at temperature 1.

## Dry-run planned requests (`--dry-run`, n=1000; dynasent_r2 has 480 items)

| model | k | items | planned requests | harness dry-run estimate (batch) |
|---|---|---|---|---|
| gpt-4.1 | 5 | 5,480 | 27,400 | $12.60 (guess: 60 out tokens/call, chars/3.5) |
| claude-sonnet-5-5 | 3 | 5,480 | 16,440 | $8.54 |

## Cost estimates (measured)

Input = mean `usage.input_tokens` of the model's cached verbalized_numeric records (an upper bound for the shorter
label-only prompt), per task: gpt-4.1 144 / 134 / 210 / 261 / 265 / 173 (sst2, dynasent_r2, mnli, anli, boolq,
winogrande); Claude about 1.5x that; open models about 1.05x gpt. Output assumed 15 tokens (Claude 40).
Prices from `harness/pricing.py`; batch = 50%.

| model | k | mode | requests | est. USD |
|---|---|---|---|---|
| gpt-4.1 | 5 | batch | 27,400 | 7.2 (sync 14.5) |
| claude-sonnet-5-5 | 3 | batch | 16,440 | 8.4 (sync 16.9) |
| Qwen3-235B-A22B | 5 | DeepInfra sync | 27,400 | 0.75 |
| Qwen3-30B-A3B | 5 | DeepInfra sync | 27,400 | 0.92 |
| Llama-3.1-8B Turbo | 5 | DeepInfra sync | 27,400 | 0.13 |
| DeepSeek-V3.2 (4 tasks) | 5 | DeepInfra sync | 18,400 | 0.99 |
| DeepSeek-V3.2 (+ boolq, winogrande) | 5 | DeepInfra sync | 27,400 | about 1.65 |

Total: about $17.5 batch (gpt-4.1 + Claude) + about $3.5 open models. Cached paid spend when measured: $173.43.

## Commands

(a) gpt-4.1 (cap = 1.3 x harness dry-run estimate $12.6):

    .\.venv\Scripts\python.exe -m harness.batch run --model gpt-4.1 --tasks sst2 dynasent_r2 mnli anli boolq winogrande --methods self_consistency --samples 5 --sample-temperature 1.0 --n 1000 --max-usd 16.5 --max-wait-s 86400

(b) claude-sonnet-5-5 (cap = 1.3 x $8.54):

    .\.venv\Scripts\python.exe -m harness.batch run --model claude-sonnet-5-5 --tasks sst2 dynasent_r2 mnli anli boolq winogrande --methods self_consistency --samples 3 --sample-temperature 1.0 --n 1000 --max-usd 11.2 --max-wait-s 86400

Rerun the same command if it stops on `--max-wait-s` (batches keep running; it resumes). Add `--dry-run` first to
re-check counts.

(c) Open models: `powershell -ExecutionPolicy Bypass -File scripts\run_sc_open_models.ps1`. Start it only after
`scripts\run_open_models_fill.ps1` has finished. `harness.run --budget-usd` is cumulative over all cached spend, so
the script computes `harness.pricing.total_paid_spend(cache/)` at start and sets budget = that + $3.5 + $3.
Drop boolq/winogrande from its DeepSeek loop if DeepSeek VN for them is not wanted.

(d) After the batches finish, write the results rows with a zero-call `harness.run` per cell (same flags):

    foreach ($t in "sst2","dynasent_r2","mnli","anli","boolq","winogrande") {
      .\.venv\Scripts\python.exe -m harness.run --task $t --method self_consistency --model gpt-4.1 --samples 5 --sample-temperature 1.0 --n 1000
      .\.venv\Scripts\python.exe -m harness.run --task $t --method self_consistency --model claude-sonnet-5-5 --samples 3 --sample-temperature 1.0 --n 1000
    }
