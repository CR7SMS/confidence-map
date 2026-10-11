# confidence-map

**Which confidence score works for which kind of LLM agent?**

LLM agents often attach a confidence score to their output, and that score
drives real decisions: what gets auto-approved, what goes to a human, what gets
escalated. Many ways to produce that score exist, but few people check whether
the one they use works for *their* kind of agent. This repo builds a
**matrix of confidence method × agent type (× model)**. For every cell it
measures how well the score ranks right vs. wrong answers, how well it is
calibrated, how much can be safely automated, and what it costs.

Only public datasets and public models are used.

## The matrix

| | verbalized numeric | verbalized categorical | token logprobs | self-consistency | P(True) | LLM-as-judge | adversarial loop |
|---|---|---|---|---|---|---|---|
| **Classifier** (Banking77) | ✅ pilot | | | | | | |
| Extraction / structured output | | | | | | | |
| RAG / open QA | | | | | | | |
| Tool-using agent | | | | | | | |
| Code agent | | | | | | | |
| LLM-as-judge | | | | | | | |

Second axis: model family (Gemini / GPT / Claude / one open-weight model).

### What "works" means (all in `metrics.py`)

- **Ranking:** AUROC of confidence for correct vs. incorrect answers.
- **Bucket test:** mean confidence vs. accuracy per bucket (equal-width bins
  and ~deciles), and whether accuracy rises monotonically with confidence.
- **Calibration:** ECE (10 equal-width bins), Brier score, reliability diagram.
- **Operational (the headline):** the largest share of items that can be
  auto-approved (confidence ≥ threshold) while keeping precision ≥ 95% (and
  ≥ 90%), plus the threshold that achieves it. Items with no parseable
  confidence count in the denominator and are never auto-approved.
- **Cost:** calls, input/output tokens and latency per item.

Edge cases return `null` with a reason instead of NaN. For example, AUROC is
undefined if every answer is correct or the confidence never changes.

## Quick start (Windows PowerShell; on macOS/Linux use `.venv/bin/python`)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
# put the API key(s) you need in .env (gitignored):
#   GOOGLE_API_KEY=...   OPENAI_API_KEY=...   ANTHROPIC_API_KEY=...
.\.venv\Scripts\python.exe -m pytest -q          # metric unit tests
.\.venv\Scripts\python.exe run.py --task banking77 --method verbalized_numeric --model gemini-flash-lite-latest --n 20 --seed 0
.\.venv\Scripts\python.exe run.py --task banking77 --method verbalized_numeric --model gemini-flash-lite-latest --n 200 --seed 0
.\.venv\Scripts\python.exe compare.py            # results/comparison.md + .csv
```

Useful flags for `run.py`: `--model gpt-5.1` or `--model claude-...` to swap
models, `--temperature` (default 0; ignored for gpt-5.x), `--rpm` (client-side
rate cap; defaults to 14/min for Gemini free tier), and `--report-only` to
rebuild a report from cache without making API calls.

### Caching, resume, quotas

Every finished item is appended to `cache/<task>__<method>__<model>.jsonl`,
keyed by `(task, method, model, item_id, prompt_version)`. Rerunning the same
command skips finished items. If the provider returns a daily-quota 429, or
retries on per-minute 429s and overloads run out, the run stops cleanly,
writes a partial report and prints the exact resume command (exit code 2).

Sampling is nested: with the same seed, the first 20 items of `--n 200` are
exactly the `--n 20` sample, so the smoke test's calls are reused.

Cached records store the model's **raw** answer. Reports re-normalize and
re-grade from it, so a fix to `normalize_answer()`/`grade()` only needs
`--report-only`, not new API calls. If you change a **prompt** or how it is
parsed, bump the method's `prompt_version`.

### Outputs

`results/<run_id>/` with `run_id = <task>__<method>__<model>__<prompt_version>__n<N>_seed<S>`:

- `predictions.jsonl`: one record per item (input, gold, raw answer,
  normalized answer, confidence, correct, parse errors, raw model text,
  tokens, latency).
- `metrics.json`: everything in `metrics.compute_all()`, plus run metadata.
- `report.md`: the metrics table and bucket tables.
- `reliability.png`, `risk_coverage.png`.

`compare.py` adds one row per run directory to `results/comparison.md`/`.csv`.

## Layout

```
run.py              CLI: one matrix cell (task × method × model) end to end
compare.py          cross-run comparison table
metrics.py          pure metric functions (unit-tested in tests/)
report.py           report.md + matplotlib plots for a run
tasks/              base.Task + one module per agent type / dataset
  base.py           Item, Task (load_items, build_prompt, normalize_answer, grade)
  banking77.py      classifier agent: Banking77 intent (77 labels), test split
methods/            base.ConfidenceMethod + one module per confidence method
  base.py           MethodResult, JSON extraction, usage aggregation
  verbalized_numeric.py
models/             thin clients with a common generate() -> Generation(text, tokens, latency)
  base.py           retries, rate limit, QuotaExhausted / TransientError
  gemini.py  openai_client.py  anthropic_client.py
cache/              append-only JSONL of raw model results (committed; small)
results/            per-run reports (committed)
data/               downloaded public datasets (gitignored, auto-downloaded)
```

## Extending

**Add a confidence method:** create `methods/<name>.py` with a subclass of
`ConfidenceMethod`. Set `name` and `prompt_version`, and implement
`run(item, task, client) -> MethodResult` (answer normalized via
`task.normalize_answer`, confidence in [0, 1] or `None`, raw texts, and
`sum_usage(generations)`). Register it in `methods/__init__.py`, then run
`run.py --method <name>`. Multi-call methods just call `client.generate()`
several times; `sum_usage` tracks the cost.

**Add a task (agent type):** create `tasks/<name>.py` with a subclass of
`Task`. Implement `all_items()` (stable ids), `build_prompt(item)` (task
instructions and input only; methods add the confidence/format instructions),
`answer_field`, `answer_description()`, `normalize_answer()` and
`grade(prediction, item) -> bool`. Register it in `tasks/__init__.py`. For
tasks with partial credit (e.g. extraction per field), keep `grade()`
boolean for the main metrics and store extra scores in the record.

**Add a model:** if it's a new family, add a client in `models/` that
implements `_generate_once()` and returns a `Generation`. Map the name prefix
in `models/get_client()` and set `supports_logprobs` honestly.

## Roadmap (methods to add, in rough priority order)

- [ ] **verbalized categorical**: High / Medium / Low, mapped to fixed
      probabilities (or kept ordinal for AUROC).
- [ ] **token logprobs**: probability of the chosen label's tokens. Needs a
      model that exposes logprobs (OpenAI non-reasoning models such as
      gpt-4.1, some Gemini models, open-weight models). Claude does not expose
      them, and that limit is itself a finding.
- [ ] **self-consistency**: N samples at temperature > 0, agreement rate of
      the majority answer (semantic entropy for free-text tasks). Costs N×.
- [ ] **P(True) self-check**: a second call, "Is this answer correct?",
      read as a rating or a logprob.
- [ ] **LLM-as-judge**: a separate model rates the output's correctness.
- [ ] **adversarial loop**: argue the strongest alternative answer, then
      re-rate confidence.
- [ ] **post-hoc calibration**: Platt/isotonic fitted on a held-out split on
      top of any method (separates "ranks well" from "is calibrated"). Also
      test whether it transfers across tasks.

Next tasks: extraction (per-field JSON), RAG/open QA, a tool-use agent
(τ-bench-style), code (unit tests), and LLM-as-judge (RewardBench).

## Current results

See `results/comparison.md` for the live table. Pilot (Banking77, 200 test
items, seed 0, `gemini-flash-lite-latest`, verbalized numeric):

| metric | value |
|---|---|
| accuracy | 72.0% |
| AUROC | 0.720 |
| ECE / Brier | 0.252 / 0.251 |
| mean stated confidence | 97.2% (98% of items ≥ 90; only 7 distinct values) |
| coverage @ precision ≥ 95% / ≥ 90% | 0% / 0% (best precision at any threshold is 85.8%, at t ≥ 0.98 with 56.5% coverage) |
| bucket test | conf 1.00 → 85% acc (n=109); 0.98 → 4/4; 0.95 → 61% (n=75); 0.90 → 1/8; < 0.90 → 0/4. Roughly monotonic, but very coarse |
| parse failures | 0 / 200 |
| cost | 1 call, ~736 input + ~19 output tokens, ~1.9 s per item (free tier) |

Takeaway: the verbalized score carries some ranking signal (AUROC 0.72), but
it is heavily overconfident. It cannot support any auto-approval at 90% or
95% precision on this task with this model. The most common error
(`get_physical_card` → `passcode_forgotten`) reflects known label ambiguity
in Banking77. Details:
`results/banking77__verbalized_numeric__gemini-flash-lite-latest__v1__n200_seed0/report.md`.
