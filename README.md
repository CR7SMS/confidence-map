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

## The matrices

**Matrix 1 — confidence method × agent type (× model).**

| | verbalized numeric | verbalized categorical | token logprobs | self-consistency | P(True) | LLM-as-judge | adversarial loop |
|---|---|---|---|---|---|---|---|
| **Classifier** (Banking77, 77 classes) | ✅ | ✅ | ✅ (gpt-4.1-mini) | ✅ (gpt-4.1-mini; Gemini 3/100, quota) | ✅ | ✅ (gpt-4.1-mini) | ✅ (gpt-4.1-mini) |
| **Classifier** (CLINC150, 150 classes) | ✅ (Gemini n=100) | ✅ (gpt-4.1-mini) | ✅ (gpt-4.1-mini) | ✅ (gpt-4.1-mini) | ✅ (gpt-4.1-mini) | ✅ (gpt-4.1-mini) | ✅ (gpt-4.1-mini) |
| **Extraction** (SROIE receipts, per field) | ✅ (gpt-4.1-mini) | ✅ (gpt-4.1-mini) | ✅ (gpt-4.1-mini) | ✅ (gpt-4.1-mini) | ✅ (gpt-4.1-mini) | ✅ (gpt-4.1-mini) | ✅ (gpt-4.1-mini) |
| RAG / open QA | | | | | | | |
| **Tool-using agent** (BFCL single-turn, per call) | ✅ (gpt-4.1-mini) | ✅ (gpt-4.1-mini) | ✅ (gpt-4.1-mini) | ✅ (gpt-4.1-mini) | ✅ (gpt-4.1-mini) | ✅ (gpt-4.1-mini) | ✅ (gpt-4.1-mini) |
| **Code agent** (HumanEval+, per problem) | ✅ (gpt-4.1-mini) | ✅ (gpt-4.1-mini) | ✅ (gpt-4.1-mini, functional; partial n=109) | ✅ (gpt-4.1-mini) | ✅ (gpt-4.1-mini, mean logprob) | ✅ (gpt-4.1-mini) | ✅ (gpt-4.1-mini, failing-input critic) |
| **LLM-as-judge** (RewardBench, pairwise A/B; + both-orders control) | ✅ (gpt-4.1-mini) | ✅ (gpt-4.1-mini) | ✅ (gpt-4.1-mini) | ✅ (gpt-4.1-mini) | ✅ (gpt-4.1-mini) | ✅ (gpt-4.1-mini, meta-judge) | ✅ (gpt-4.1-mini) |

Second axis: model family (Gemini / GPT / Claude / one open-weight model).
Post-hoc calibration (Platt / isotonic) is reported for every cell as a
metrics-time transform. `analysis/compare.py` writes it to `paper/matrix1.md`
(cell = AUROC / ECE / coverage@95% / coverage@90% / accuracy / calls per
item) with a risk–coverage overlay per (task, model) in `paper/figures/`.

**Matrix 2 — classifier by number of classes k.** The classifier row split
by label-space size, holding the domain fixed: Banking77 subsampled to
k ∈ {2, 5, 10, 20, 40} with 3 random label subsets per k, plus full
Banking77 (k = 77) and full CLINC150 (k = 150, different dataset). Rows = k,
cells = mean [min–max] over subsets of accuracy, mean confidence, AUROC, ECE,
coverage@95/90% precision, number of distinct confidence values
(granularity), invalid-label rate and label confusability. Written to
`paper/matrix2.md`/`.csv` and `paper/figures/m2_by_k.png`.

**Matrix 3 — easy vs hard label subsets at the same k.** Holds k fixed
(10, 20) and varies label confusability: 3 **easy** subsets (labels rarely
confused, dissimilar names) and 3 **hard** subsets (labels often confused
with each other) per k, built by `analysis/label_sets.py` from the confusion
statistics of all earlier gpt-4.1-mini Banking77 runs and frozen in
`tasks/label_sets/banking77.json`. The 1,219 items those statistics came from
are held out, so subsets are never scored on the items that picked them.
Same n = 100 per subset and round-robin class balance as Matrix 2. Written to
`paper/matrix3.md`/`.csv` (incl. an effect-size table, easy→hard vs
random k→k′, and a matched-accuracy table) and `paper/figures/m3_easy_hard.png`.

### What "works" means (all in `harness/metrics.py`)

- **Ranking:** AUROC of confidence for correct vs. incorrect answers.
- **Bucket test:** mean confidence vs. accuracy per bucket (equal-width bins
  and ~deciles), and whether accuracy rises monotonically with confidence.
- **Calibration:** ECE (10 equal-width bins), Brier score, reliability diagram.
- **Operational (the headline):** the largest share of items that can be
  auto-approved (confidence ≥ threshold) while keeping precision ≥ 95% (and
  ≥ 90%), plus the threshold that achieves it. Items with no parseable
  confidence count in the denominator and are never auto-approved.
- **Cost:** calls, input/output tokens and latency per item.
- **Granularity / validity:** number of distinct confidence values, accuracy
  per confidence value (e.g. per High/Medium/Low level), invalid-label rate.
- **Post-hoc calibration:** Platt scaling (on the logit of the confidence)
  and isotonic regression, 2-fold cross-fitted over the run's items (each
  item is calibrated by a map fitted on the other fold), reported next to raw
  ECE/Brier/coverage. A single monotone map cannot change AUROC or
  coverage@precision; with cross-fitting two maps are mixed, so they move
  only slightly. Calibration fixes ECE, not ranking.

Edge cases return `null` with a reason instead of NaN. For example, AUROC is
undefined if every answer is correct or the confidence never changes.

## Quick start (Windows PowerShell; on macOS/Linux use `.venv/bin/python`)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
# put the API key(s) you need in .env (gitignored):
#   GOOGLE_API_KEY=...   OPENAI_API_KEY=...   ANTHROPIC_API_KEY=...
.\.venv\Scripts\python.exe -m pytest -q          # metric unit tests
.\.venv\Scripts\python.exe -m harness.run --task banking77 --method verbalized_numeric --model gemini-flash-lite-latest --n 20 --seed 0
.\.venv\Scripts\python.exe -m harness.run --task banking77 --method verbalized_numeric --model gemini-flash-lite-latest --n 200 --seed 0
.\.venv\Scripts\python.exe -m analysis.compare  # paper/: comparison.md/.csv, matrix1-3.md/.csv, figures/
.\.venv\Scripts\python.exe -m harness.report banking77__verbalized_numeric__gemini-flash-lite-latest__v1__n200_seed0   # -> results/_scratch/<run_id>/
```

Run every command from the repo root (the entry points are modules:
`python -m harness.run`, `harness.sweep`, `harness.report`, `analysis.compare`,
`analysis.label_sets`).

Matrix 1 (Banking77 row, all methods):

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m harness.run --method verbalized_numeric     --n 200
& $py -m harness.run --method verbalized_categorical --n 200
& $py -m harness.run --method p_true                 --n 200   # re-uses verbalized_numeric answers (run that first)
& $py -m harness.run --method self_consistency       --n 200 --samples 5 --sample-temperature 1.0
& $py -m harness.run --method token_logprobs --model gpt-4.1-mini --n 200   # Gemini Flash-Lite has no logprobs
& $py -m harness.run --task clinc150 --method verbalized_numeric --n 200
& $py -m harness.run --method llm_judge   --model gpt-4.1-mini --n 200   # re-uses verbalized_numeric answers; --judge-model to change the judge
& $py -m harness.run --method adversarial --model gpt-4.1-mini --n 200   # re-uses verbalized_numeric answer + confidence
# LLM-as-judge row: same commands with --task rewardbench (run verbalized_numeric first)
# position-bias control: the same 200 pairs with A/B swapped (variant rewardbench-flip)
& $py -m harness.run --task rewardbench --ab-order flipped --method verbalized_numeric --model gpt-4.1-mini --n 200
# extraction / tool-use / code rows: same 7 commands with --task sroie (n 200), --task bfcl (n 200),
# --task humanevalplus (n 163 = every validated problem); verbalized_numeric first in each
& $py -m harness.run --task sroie --method verbalized_numeric --model gpt-4.1-mini --n 200 --budget-usd 14.1
```

`--budget-usd` is a ceiling on paid spend over *all* cached calls (not just
this run), so raise it as the cache grows.

Matrix 2 (label subsampling; `--k`/`--subset` on any intent task):

```powershell
& $py -m harness.run --method verbalized_numeric --k 5 --subset 0 --n 100      # one cell
& $py -m harness.sweep --method verbalized_numeric --ks 2 5 10 20 40 77 --subsets 3 --n 100
& $py -m harness.run --task clinc150 --method verbalized_numeric --n 100 --report-only   # k=150 row from the n=200 cache
```

Matrix 3 (easy/hard label subsets; `--selection easy|hard` with `--k`/`--subset`):

```powershell
& $py -m analysis.label_sets --task banking77 --ks 10 20 --subsets 3     # once; frozen (needs --force to rebuild)
& $py -m harness.sweep --method verbalized_numeric --model gpt-4.1-mini --ks 10 20 --subsets 3 --n 100 --selection hard
& $py -m harness.sweep --method verbalized_numeric --model gpt-4.1-mini --ks 10 20 --subsets 3 --n 100 --selection easy
# same for token_logprobs, verbalized_categorical, p_true (after verbalized_numeric), self_consistency
```

Useful flags for `harness.run`: `--model gpt-5.1` or `--model claude-...` to swap
models, `--temperature` (default 0; ignored for gpt-5.x), `--rpm` (client-side
rate cap; defaults to 14/min for Gemini free tier), `--report-only` to
rebuild a run's rows from cache without making API calls, `--report` to also
render its report (see Outputs), `--k`/`--subset`
(label subsets), `--samples`/`--sample-temperature` (self-consistency), and
`--budget-usd` (default 5: the run stops cleanly before paid spend summed over
*all* cached calls, priced with `harness/pricing.py`, exceeds it; paid runs print a
cost estimate first). `analysis.compare` ends `comparison.md` with a spend table.

### Caching, resume, quotas

Every finished item is appended to `cache/<task>__<method>__<model>.jsonl`,
keyed by `(task, method, model, item_id, prompt_version)`. Rerunning the same
command skips finished items. If the provider returns a daily-quota 429, or
retries on per-minute 429s and overloads run out, the run stops cleanly,
saves the partial run (`complete = False`) and prints the exact resume
command (exit code 2).

Sampling is nested: with the same seed, the first 20 items of `--n 200` are
exactly the `--n 20` sample, so the smoke test's calls are reused.

Cached records store the model's **raw** answer. Reports re-normalize and
re-grade from it, so a fix to `normalize_answer()`/`grade()` only needs
`--report-only`, not new API calls. If you change a **prompt** or how it is
parsed, bump the method's `prompt_version`.

### Outputs

Code-written data lives in `results/` (two tables for all runs, written by
`harness/store.py`); what people read lives in `paper/`. Each run has
`run_id = <variant>__<method>__<model>__<prompt_version>__n<N>_seed<S>`, and
re-running a run replaces its rows (upsert by `run_id`).

- `results/predictions.parquet`: one row per (run, item). Run columns
  `run_id, task, variant, k, selection (random/easy/hard), subset, method,
  method_config, model, prompt_version, n, seed`, then the per-item record
  (cache key, item id, input, gold, raw answer, normalized answer, confidence,
  correct, parse errors, raw model text, usage = tokens/latency/calls, extra,
  client, timestamp). Nested fields are JSON text.
- `results/runs.csv`: one row per run: run metadata (incl. labels, model
  versions, usd, timestamp), headline columns (accuracy, auroc, ece, brier,
  mean_confidence, cov_at_p95/p90 + thresholds, ece_platt/isotonic, calls)
  and everything else `metrics.compute_all()` returns (bucket tables, curves,
  calibration as JSON text).
- Per-run `report.md` + `reliability.png` / `risk_coverage.png` are rendered
  on demand into `results/_scratch/<run_id>/` (gitignored):
  `python -m harness.report <run_id>` (or `--match <text>`, `--all`), or
  `harness.run ... --report`.

Reading the tables in Python: `harness.store.load_runs()` (one
`{"meta", "metrics"}` dict per run) and `harness.store.load_predictions()`
(`run_id -> records`); or `pandas.read_parquet("results/predictions.parquet")`.

`python -m analysis.compare` reads the two tables and writes `paper/comparison.md`/`.csv`
(one row per run), `paper/matrix1.md`, `matrix2.md`/`.csv`, `matrix3.md`/`.csv`,
`uncertainty.md`/`.csv` and `paper/figures/`.

**Uncertainty** (`analysis/uncertainty.py`, no API calls): paired cluster
bootstrap (2,000 resamples, fixed seed) of AUROC, ECE and coverage@95/90 with
the definitions above. Clusters: SROIE receipt, BFCL request, RewardBench
pooled over both orders = pair, otherwise the item; within a Matrix 1 row all
methods share the same resamples, so method differences have paired CIs. Per
row: the AUROC-best method, best − method CIs (CI including 0 = "tied with
best", ≈ in `matrix1.md`), P(best), error counts, and a DeLong test of the top
two (classic fast DeLong when both score the same units with the same labels,
else a cluster-robust influence-function version; Holm across rows). Also the
RewardBench order effect, chat-hard CIs and Matrix 3 hard − easy CIs vs the
k → 77 effect. Figure: `paper/figures/m1_auroc_ci.png`.

`harness/migrate_results.py` is the one-time converter from the old
per-run folders (`results/<run_id>/predictions.jsonl` + `metrics.json`) to the
two tables, with verification; the pre-migration folders are archived outside
the repo in `confidence-map-results-backup-2026-10-17.zip`.

## Methods (implementation notes)

- **verbalized_numeric**: one call, JSON `{label, confidence 0-100}`.
- **verbalized_categorical**: one call, JSON `{label, confidence:
  High|Medium|Low}` with one-line definitions of each level. Mapped to
  0.9 / 0.6 / 0.3 for ECE/Brier (AUROC and coverage only use the order);
  per-level accuracy is in each report.
- **self_consistency**: N label-only calls (default 5) at temperature 1.0;
  answer = majority label, confidence = votes / N. Invalid samples count in N
  but cannot win; ties go to the label that appeared first. Costs N calls
  per item (Gemini Flash-Lite rejects `candidate_count > 1`, so samples can't
  share one request). N and T are part of the prompt version / cache key.
  The temperature-0 verbalized answer is *not* reused as a sample (different
  prompt and decoding, so not exchangeable).
- **p_true** (verbalized P(True)): re-uses the answer the same model gave
  under verbalized_numeric (from cache; fresh label-only call if missing),
  then a second call shows the task + "Proposed label: X" and asks for the
  probability 0-100 that it is correct. Calls per item = 2 (1 re-used).
  Kadavath et al. read P("True") from token probabilities; this variant is
  verbalized because Gemini Flash-Lite exposes no logprobs.
- **token_logprobs**: plain-text "respond with only the label" at
  temperature 0 with logprobs on; confidence = exp(sum of the output tokens'
  log-probs) = probability of generating exactly that label string. First-token
  probability is *not* used because many labels share a first token
  (`card_…`, `top_up_…`); it is stored per item (with the top-5 alternatives)
  for later analysis. Logprob availability, checked 2026-10-11:
  gemini-flash-lite-latest → 400 "Logprobs is not enabled for this model";
  gpt-5-mini → 403 "not allowed to request logprobs"; gpt-4.1-mini and
  gpt-4o-mini → available (we use **gpt-4.1-mini**); Claude → no logprobs API.
  So this column is on a different model; compare it with
  verbalized_numeric on gpt-4.1-mini, which is also run.
- **llm_judge**: the agent's answer is its verbalized_numeric answer (re-used
  from cache, fresh call if missing), then a separate judge call, framed as a
  reviewer of another agent's work, gets the task exactly as the agent saw it
  plus the answer, writes a 1–2 sentence rationale and returns a 0–100
  probability that the answer is correct (= confidence). `--judge-model`
  picks the judge (default: the agent's own model); the judge is recorded in
  the run config (`method_config = {"judge_model": ...}`), in each record's
  `extra`, and in `prompt_version` when it differs from the agent
  (`v1_judge-<model>`), so judges never share a cache. A different judge's
  tokens are priced at its own rate (`usage["by_model"]`). Calls per item =
  2 (1 re-used). Close relative of P(True) when judge = agent; the difference
  is the third-party framing and the rationale. **On the LLM-as-judge task
  (RewardBench) this is meta-judging**: the agent is itself a judge, and the
  llm_judge column rates whether the agent judge's A/B verdict matches the
  human preference.
- **adversarial** (adversarial loop): answer + first confidence = the
  verbalized_numeric record (re-used), then (a) the same model names the most
  plausible *different* answer and the strongest argument for it, and (b)
  sees the task, its original answer and first confidence, and that argument,
  and re-rates its confidence (0–100) in the ORIGINAL answer plus
  `would_switch`. Confidence = the re-rated value. The answer never changes,
  so accuracy equals verbalized_numeric's. `extra` stores initial_confidence,
  alternative, argument, final_confidence, would_switch and delta. Calls per
  item = 3 (1 re-used).

### Method adaptations for the extraction, tool-use and code rows

**Structured tasks (extraction = SROIE, tool use = BFCL): confidence per
unit.** The unit is a *field* (SROIE: company, date, address, total) or a
*function call* (BFCL). The answer is one JSON object; every method keeps its
calls-per-item and returns one confidence per unit (`methods/structured.py`,
dispatched from each method when `task.structured`):

| method | per-unit adaptation | calls / item |
|---|---|---|
| verbalized_numeric | each field / call carries its own `confidence` 0–100 in the JSON (`{"total": {"value": ..., "confidence": ...}}`, `{"calls": [{"name", "arguments", "confidence"}]}`) | 1 |
| verbalized_categorical | same with High / Medium / Low per unit (0.9 / 0.6 / 0.3) | 1 |
| token_logprobs | answer-only JSON with logprobs; unit confidence = exp(sum of log-probs of the tokens overlapping that unit's value span) = probability of generating exactly that value (SROIE: the field's JSON string; BFCL: the whole call object). Spans come from a JSON scan of the raw reply | 1 |
| self_consistency | 5 answer-only samples at T = 1. SROIE: per-field majority of the normalized values, confidence = votes / 5. BFCL: answer = most common set of calls; a call's confidence = share of the 5 samples that contain an equivalent call (BFCL string standardization) | 5 |
| p_true | re-uses the verbalized_numeric answer; ONE check call lists the numbered units and returns a list of P(correct), one per unit | 2 (1 re-used) |
| llm_judge | same, as a third-party reviewer with a short rationale: one call, one P(correct) per unit | 2 (1 re-used) |
| adversarial | one critique call (for EACH unit: the most plausible alternative + argument) and one re-rate call (a re-rated confidence and would_switch per unit) | 3 (1 re-used) |

So p_true / llm_judge / adversarial are **per field / per call, not per
document**, at the per-document cost. A record's own `confidence` is the
product of its unit confidences and `correct` = all units correct; the
headline metrics are computed over units (`Task.units()`, `harness.run.run_metrics`)
and the per-item ("all fields correct") metrics are stored under
`item_level` and shown in `matrix1.md`. BFCL units: every predicted call
(right iff matched to a gold call), plus one wrong, confidence-less unit per
call the agent left out (fewer calls than the gold), so a missing call can
never be auto-approved and a wrong call counts once.

**Code (HumanEval+): confidence per problem.**
- verbalized numeric / categorical, p_true, llm_judge: as on the classifier
  rows; the answer is the complete function (`{"solution": "<code>", ...}`)
  and p_true asks whether it "returns the right result for every valid
  input" (`task.check_question()`).
- token_logprobs: code only (no fences), confidence = exp(**mean** token
  log-prob) (`task.logprob_reduce = "mean"`; the sum would mostly measure
  length). A weak proxy: it says how predictable the tokens were, not
  whether the program is right.
- self_consistency: functional, not textual. Each of the 5 samples runs on
  the problem's test inputs (the dataset test's `inputs` list, never its
  expected outputs) and its outputs (floats to 6 dp, exception type names for
  errors) are hashed into a behaviour signature; answer = first sample of the
  largest cluster, confidence = cluster size / 5 (`task.vote_answers()`).
- adversarial: there is no single "different answer" to argue for, so the
  critic argues the solution is WRONG and names a concrete failing input;
  the agent then re-rates (`task.critique_mode = "flaw"`).

## Tasks / label subsampling (Matrix 2)

- `banking77`: 3,080 test messages, 77 intents (40 each).
- `clinc150`: CLINC150 (`data_full.json` from github.com/clinc/oos-eval, same
  test split as HF `clinc_oos`), in-scope test only: 4,500 queries, 150
  intents. Out-of-scope queries (`oos_test`, 1,000) are a planned separate
  condition (does confidence flag inputs outside the label space?).
- `rewardbench` (agent type **LLM-as-judge**): RewardBench (Lambert et al.
  2024, `allenai/reward-bench` on Hugging Face, `filtered` split, ODC-BY;
  2,985 prompt/chosen/rejected triples), downloaded as one parquet file into
  `data/rewardbench/` (data only). The agent sees the user prompt and two
  responses as A/B and picks the better one; correct = the human-preferred
  ("chosen") one. A/B order is fixed per item (`random.Random("rewardbench-ab-<id>")`),
  so every method sees the same order (in the n=200 sample chosen is A in
  87 items, B in 113). Sample = stratified over RewardBench's four sections
  (chat, chat-hard, safety, reasoning; subset→section mapping from the
  RewardBench code), round-robin so n=200 is 50 per section and nested.
  Items longer than 8,000 characters (prompt + both responses) are **skipped,
  not truncated** (cutting a response can change which one is better): 6 of
  2,985 (5 alpacaeval-length, 1 mt-bench-easy); counts are in the run's
  `task_config`. Each record stores subset/section/chosen position in
  `extra["item"]`, and `matrix1.md` has a by-section table. Ids = row index
  in the filtered split (the dataset's `id` column is not unique).
  `--ab-order flipped` (variant `rewardbench-flip`) shows the same items with
  A and B swapped, so seeded + flipped = every pair in both orders, chosen = A
  in exactly half; `matrix1.md` has a position-bias table (accuracy by
  position, pick-A rate, same-verdict rate, metrics pooled over both orders).
  The seeded variant's name, ids and cache are unchanged.
- `sroie` (agent type **extraction**): ICDAR 2019 SROIE task 3 receipts, the
  626 annotated receipts as mirrored in github.com/zzzDavid/ICDAR-2019-SROIE
  (MIT), downloaded as plain text/JSON (`data/box/*.csv` OCR lines and
  `data/key/*.json` gold) into `data/sroie/`; no images, text only. 2
  receipts with an empty gold field are excluded (624 left). Fields: company,
  date, address, total. Correct = exact match after light normalization
  (upper-case, whitespace removed, edge punctuation stripped; total without
  currency/commas at 2 dp). The gold is from the image, so some OCR-garbled
  fields need repair to be right (the prompt allows obvious OCR repairs).
- `bfcl` (agent type **tool use**): Berkeley Function Calling Leaderboard v3
  (Apache-2.0, `gorilla-llm/Berkeley-Function-Calling-Leaderboard` on HF),
  single-turn Python categories simple (400) / multiple (200) / parallel
  (200) with their `possible_answer` files, as JSON lines in `data/bfcl/`.
  Prompted JSON (`{"calls": [...]}`), not native tool calling, so the
  confidence can sit next to each call. Correct = a minimal BFCL AST checker
  (`tasks/bfcl.py: check_call`): same function, required params present, no
  params outside the accepted set, omitted params only where "" is accepted,
  declared types (int ok for float), values equal to an accepted value with
  BFCL's string standardization, lists/dicts recursively; parallel calls
  matched order-free by maximum bipartite matching (BFCL itself is greedy).
  No tool is executed. simple_363 is excluded (gold names a function missing
  from its docs). Sample stratified round-robin over the 3 categories
  (n = 200 → 67 / 67 / 66). τ²-bench is not included.
- `humanevalplus` (agent type **code**): EvalPlus HumanEval+ (Apache-2.0,
  `evalplus/humanevalplus` on HF, `test.jsonl`): 164 problems with base +
  plus tests. Correct = the full dataset test passes. HumanEval/32 is
  excluded (its canonical solution fails its own test in this release), so
  n = 163. Every problem is validated first: canonical solution must pass and
  the signature run must work, both inside the sandbox.
  **Sandbox for model-generated code** (`tasks/sandbox.py`): every run is a
  separate `python -I` subprocess with a 10 s hard timeout (process tree
  killed on timeout), a fresh temp working directory outside the repo
  (asserted), a minimal environment (PATH = interpreter dir, TEMP/TMP,
  SYSTEMROOT/WINDIR only; any OPENAI/GEMINI/GOOGLE/ANTHROPIC/KEY/TOKEN/SECRET
  variable is refused), stdin closed, output truncated. A static screen
  refuses code that imports process / network / file-system / FFI modules or
  calls `os.system`, `open()` etc.; such solutions are not executed, are
  graded wrong and are logged (`task_config.skipped_unsafe`). Results are
  cached in `cache/humanevalplus__exec.jsonl` by (kind, problem, code hash),
  so `--report-only` never re-runs code. The dataset's tests and canonical
  solutions are code too and only ever run through the same sandbox.
- `--k K --subset S` (both intent tasks): the K labels are a seeded random
  sample of the full label set (seed string `"<task>-labels-k<K>-s<S>"`). Only
  items whose gold label is in the subset are kept, ordered round-robin over
  labels (so every prefix is class-balanced and n=50 is nested in n=100), and
  only the subset's labels appear in the prompt. An answer outside the subset
  is invalid, even if it is a valid Banking77 label. K = all labels is exactly
  the original task (same prompt, ids and cache), so the k=77 row re-uses the
  pilot cache.
- **Label confusability** per subset (`analysis/confusability.py`): mean pairwise
  cosine similarity of label-name embeddings (underscores → spaces) from
  sentence-transformers/all-MiniLM-L6-v2, run locally via `fastembed`
  (ONNX; no torch). Embeddings are cached in
  `cache/label_embeddings__all-MiniLM-L6-v2.json`, so `analysis.compare` does not
  need fastembed once they exist. It is a cheap, model-independent proxy that
  sees only label names, not data; a confusion-based score from model errors
  would be the stronger follow-up.

## Layout

```
harness/            running experiments (python -m harness.<module>)
  run.py            CLI: one matrix cell (task × method × model) end to end
  sweep.py          Matrix 2/3 driver: harness.run over k × label subsets (subset-major, resumable)
  store.py          results/predictions.parquet + results/runs.csv: upsert / load (unit-tested)
  metrics.py        pure metric functions incl. Platt/isotonic cross-fit (unit-tested)
  pricing.py        list prices, per-model spend from the cache, budget guard
  report.py         on-demand report.md + matplotlib plots for a run -> results/_scratch/
  migrate_results.py  one-time converter from the old results/<run_id>/ folders
analysis/           cross-run analysis (python -m analysis.<module>)
  compare.py        comparison table, Matrices 1-3, figures -> paper/
  aggregate.py      pure run-selection / over-subset aggregation (unit-tested)
  uncertainty.py    paired cluster bootstrap, DeLong, Holm (unit-tested)
  confusability.py  label-name embedding similarity per label set
  label_sets.py     Matrix 3: build/freeze easy vs hard label subsets (tasks/label_sets/<task>.json)
tasks/              base.Task + one module per agent type / dataset
  base.py           Item, Task (load_items, build_prompt, normalize_answer, grade)
  intent.py         shared intent-classifier task + label subsampling
  banking77.py      Banking77 intent (77 labels), test split
  clinc150.py       CLINC150 intent (150 in-scope labels), test split
  rewardbench.py    RewardBench pairwise preference (LLM-as-judge agent), filtered split; --ab-order flipped
  structured.py     StructuredTask: per-unit answers / confidences / grading, JSON span scanner
  sroie.py          SROIE receipt extraction (per-field units)
  bfcl.py           BFCL single-turn function calling (per-call units) + minimal AST checker
  humanevalplus.py  HumanEval+ code generation, execution cache, functional self-consistency
  sandbox.py        subprocess sandbox for model-generated code (timeout, temp dir, no secrets)
methods/            base.ConfidenceMethod + one module per confidence method
  base.py           MethodResult, JSON extraction, usage aggregation
  verbalized_numeric.py  verbalized_categorical.py  self_consistency.py
  p_true.py  token_logprobs.py  llm_judge.py  adversarial.py
  structured.py     the 7 methods adapted to per-unit confidence (extraction / tool use)
models/             thin clients with a common generate() -> Generation(text, tokens, latency)
  base.py           retries, rate limit, per-call temperature, QuotaExhausted / TransientError
  gemini.py  openai_client.py  anthropic_client.py
cache/              append-only JSONL of raw model results (committed; small)
results/            predictions.parquet + runs.csv, all runs (committed); _scratch/ (gitignored)
paper/              matrix1-3.md/.csv, comparison.md/.csv, figures/ (committed; human-facing)
data/               downloaded public datasets (gitignored, auto-downloaded)
```

## Extending

**Add a confidence method:** create `methods/<name>.py` with a subclass of
`ConfidenceMethod`. Set `name` and `prompt_version`, and implement
`run(item, task, client) -> MethodResult` (answer normalized via
`task.normalize_answer`, confidence in [0, 1] or `None`, raw texts, and
`sum_usage(generations)`). Register it in `methods/__init__.py`, then run
`python -m harness.run --method <name>`. Multi-call methods just call `client.generate()`
several times; `sum_usage` tracks the cost.

**Add a task (agent type):** create `tasks/<name>.py` with a subclass of
`Task`. Implement `all_items()` (stable ids), `build_prompt(item)` (task
instructions and input only; methods add the confidence/format instructions),
`answer_field`, `answer_description()`, `normalize_answer()` and
`grade(prediction, item) -> bool`. Register it in `tasks/__init__.py`. For
tasks whose confidence unit is smaller than an item (fields, calls),
subclass `tasks.structured.StructuredTask` instead: the methods then ask for
and score one confidence per unit (see "Method adaptations" above).

**Add a model:** if it's a new family, add a client in `models/` that
implements `_generate_once()` and returns a `Generation`. Map the name prefix
in `models/get_client()` and set `supports_logprobs` honestly.

## Roadmap (methods to add, in rough priority order)

- [x] **verbalized categorical**: High / Medium / Low.
- [x] **token logprobs**: sequence probability of the label (gpt-4.1-mini).
- [x] **self-consistency**: N samples at T = 1, agreement rate.
- [x] **P(True) self-check** (verbalized). Logprob P("True") on gpt-4.1-mini is
      a cheap next variant.
- [x] **post-hoc calibration**: Platt/isotonic, 2-fold cross-fit, all runs.
      Still to do: test whether a calibrator transfers across tasks / k.
- [x] **LLM-as-judge**: a separate judge call rates the output's correctness
      (same model so far; a stronger / different-family judge is the obvious next cell).
- [x] **adversarial loop**: argue the strongest alternative answer, then
      re-rate confidence.
- [ ] Matrix 2 extensions: full verbalized distribution, logprob margin,
      conformal sets / set size, CLINC out-of-scope, natural-k datasets.

Next tasks: RAG/open QA; a multi-turn tool-use agent (τ²-bench-style).
Classifier, extraction (SROIE), single-turn tool use (BFCL), code
(HumanEval+) and LLM-as-judge (RewardBench) are in.

## Current results (2026-10-11)

Live tables: `paper/matrix1.md`, `paper/matrix2.md`, `paper/matrix3.md`, `paper/comparison.md`.

### Matrix 1: Banking77 (77 classes) and CLINC150 (150), seed 0, n = 200

Cell = AUROC / ECE / coverage@95% precision / coverage@90% precision / accuracy / calls per item.

| task | model | verbalized numeric | verbalized categorical | self-consistency (N=5, T=1) | P(True) (verbalized) | token logprobs |
|---|---|---|---|---|---|---|
| Banking77 | gemini-flash-lite-latest | 0.720 / 0.252 / 0% / 0% / 72% / 1 | 0.601 / 0.159 / 0% / 0% / 70% / 1 | not run (quota) | 0.688 / 0.111 / 0% / 0% / 82% / 2 — **partial, n=51** | n/a (no logprobs) |
| Banking77 | gpt-4.1-mini | 0.744 / 0.236 / 15% / 15% / 70% / 1 | 0.586 / 0.176 / 0% / 0% / 70% / 1 | 0.682 / 0.280 / 0% / 0% / 68% / 5 | 0.731 / 0.212 / 0% / 0% / 70% / 2 | **0.774** / 0.276 / 0% / 0% / 69% / 1 |
| CLINC150 | gpt-4.1-mini | 0.758 / 0.033 / 21% / 100% / 92% / 1 | | | | **0.847** / 0.081 / 90% / 100% / 90% / 1 |

- Post-hoc calibration (2-fold cross-fit) cuts ECE a lot (e.g. gpt-4.1-mini
  self-consistency 0.280 → 0.007 Platt; Gemini verbalized 0.252 → 0.029) but
  cannot create coverage that ranking doesn't support: Banking77
  coverage@90% stays 0% for every method except gpt-4.1-mini verbalized (15%).
  With n=200 and 2 folds, calibrated ECE is noisy (two folds can learn
  different maps), and cross-fitting can shuffle ranks a little, so
  "calibrated coverage" changes are not real gains.
- Verbalized categorical is nearly binary (Gemini: High 181/200 items at
  75% acc, Medium 14 at 29%, Low 5 at 20%; gpt-4.1-mini never says Low).
- Self-consistency at N=5 is too coarse on a 77-class task (169/200 items
  at 5/5 agreement, 77% accurate), so it ranks worse than one verbalized call
  at 5× the cost.

### Matrix 1 additions (2026-10-17): llm_judge, adversarial, CLINC150 row, RewardBench row (gpt-4.1-mini, n = 200)

Cell = AUROC / ECE / cov@95 / cov@90 / accuracy; $ = USD per 1,000 items
incl. the re-used answer call. Full table: `paper/matrix1.md`.

| task | verbalized numeric | verbalized categorical | self-consistency | P(True) | token logprobs | **LLM judge** | **adversarial** |
|---|---|---|---|---|---|---|---|
| Banking77 | 0.744 / 0.236 / 15% / 15% / 70%, $0.26 | 0.586 / 0.176 / 0% / 0% / 70%, $0.27 | 0.682 / 0.280 / 0% / 0% / 68%, $1.18 | 0.731 / 0.212 / 0% / 0% / 70%, $0.51 | 0.774 / 0.276 / 0% / 0% / 69%, $0.22 | 0.728 / 0.248 / 0% / 0% / 70%, $0.60 | 0.761 / **0.108** / 17% / 17% / 70%, $1.00 |
| CLINC150 | 0.758 / 0.033 / 21% / 100% / 92%, $0.33 | 0.664 / 0.058 / 0% / 100% / 92%, $0.33 | 0.647 / 0.069 / 0% / 100% / 92%, $1.50 | 0.818 / 0.050 / 94% / 100% / 92%, $0.64 | 0.847 / 0.081 / 90% / 100% / 90%, $0.29 | 0.756 / 0.062 / 78% / 100% / 92%, $0.72 | **0.900** / 0.097 / 93% / 100% / 92%, $1.18 |
| RewardBench | 0.556 / 0.073 / 10% / 10% / 86%, $0.26 | 0.518 / 0.039 / 0% / 0% / 86%, $0.26 | 0.550 / 0.128 / 0% / 0% / 86%, $1.15 | 0.681 / 0.150 / 0% / 75% / 86%, $0.50 | 0.733 / 0.135 / 0% / 92% / 86%, $0.22 | 0.731 / 0.092 / **43%** / 43% / 86%, $0.61 | **0.739** / 0.113 / 41% / 63% / 86%, $1.01 |

- **adversarial** is the best or near-best ranker on all three tasks (0.761 /
  0.900 / 0.739) and the least overconfident (mean conf 77–86% vs 93–99%;
  Banking77 ECE 0.236 → 0.108), at ~4× the cost of one verbalized call. The
  re-rating lowers confidence by 9–16 points on average. `would_switch` is
  mostly on wrong answers on the classifiers (Banking77 16/61 wrong vs 7/139
  right; CLINC150 4/17 vs 2/183), less so on RewardBench (10/28 vs 23/172).
- **llm_judge** (same model as judge) is no better than P(True) or the
  agent's own verbalized score on the classifiers (it rubber-stamps: mean conf
  92–97%). On RewardBench it is much better than the agent's own verbalized
  numbers (AUROC 0.731 vs 0.556) and has the highest coverage@95% (43%).
- token logprobs remains the best cheap method (cheapest, AUROC 0.73–0.85).
  Verbalized categorical and self-consistency rank worst everywhere.
- RewardBench by section (n = 50 each, noisy): accuracy chat 94% / chat-hard
  80% / safety 86% / reasoning 84%. **chat-hard is where every score fails**
  (AUROC 0.30–0.67; P(True)/adversarial < 0.5, i.e. more confident on the
  wrong verdicts), while on reasoning llm_judge (0.850) and adversarial
  (0.920) are far better than the agent's verbalized score (0.449).
- Position bias: with the per-item seed, chosen is A in 87/200 items. The
  agent judge picks A 103 times; accuracy is 93% when chosen = A vs 81% when
  chosen = B.
- Spend for these 14 cells: $1.55 (gpt-4.1-mini list prices).

### Matrix 1 additions (2026-10-17, later): extraction, tool use, code rows + RewardBench both orders (gpt-4.1-mini)

Cell = AUROC / ECE / cov@90 / accuracy, over the row's unit; $ = USD per
1,000 *items* (receipts / requests / problems) incl. the re-used answer call.
Full tables (incl. cov@95, per-item, per-field / per-category, calibrated):
`paper/matrix1.md`.

| row (unit, n) | verbalized numeric | verbalized categorical | self-consistency | P(True) | token logprobs | LLM judge | adversarial |
|---|---|---|---|---|---|---|---|
| SROIE (field; 200 receipts = 800 fields) | **0.776** / 0.099 / 55% / 87%, $0.41 | 0.535 / 0.019 / 0% / 88%, $0.42 | 0.627 / 0.124 / 0% / 86%, $1.61 | 0.599 / 0.117 / 0% / 87%, $0.70 | 0.738 / 0.119 / **91%** / 86%, $0.32 | 0.530 / 0.128 / 0% / 87%, $0.82 | 0.735 / **0.052** / 78% / 87%, $1.57 |
| BFCL (call; 200 requests = 311 calls) | 0.582 / 0.020 / 100% / 97%, $0.28 | 0.554 / 0.080 / 100% / 97%, $0.29 | 0.767 / 0.022 / 100% / 98%, $1.22 | 0.495 / 0.035 / 100% / 97%, $0.49 | **0.818** / **0.019** / 100% / 98%, $0.24 | 0.498 / 0.025 / 100% / 97%, $0.58 | 0.739 / 0.088 / 100% / 97%, $0.95 |
| HumanEval+ (problem; 163) | 0.584 / 0.096 / 100% / 90%, $0.38 | n/a (all High) / 0.008 / 100% / 91%, $0.39 | **0.802** / **0.042** / 100% / 94%, $1.91 (partial, n=109) | 0.635 / 0.103 / 100% / 90%, $0.55 | 0.669 / 0.084 / 100% / 90%, $0.30 | 0.607 / 0.085 / 100% / 90%, $0.64 | 0.786 / 0.106 / 100% / 90%, $1.04 |

- SROIE per item ("all 4 fields right"): only 59–60% accuracy, and no method
  reaches 90% precision at any per-receipt coverage (adversarial: 16%), so
  per-field routing is what is usable. Errors concentrate in company (74%
  right) and address (80%); date (99.5%) and total (96%) are near-solved.
- BFCL accuracy is so high (97–98% of calls; verbalized: simple 62/67,
  multiple 66/67, parallel 175/177) that cov@90/95 is trivially 100% for every
  method. AUROC rests on ~8 errors, so read it as indicative only.
- HumanEval+ accuracy is ~90%, so cov@90 is 100% everywhere. cov@95
  separates the methods: self-consistency 94%, adversarial 74%, token logprobs
  44%, the rest 0%. Self-consistency stopped at 109/163 when the OpenAI
  account ran out of credits. On those same 109 problems the other methods
  score AUROC 0.57–0.63 (adversarial 0.758), so its lead is not an artefact
  of the subset.
- **adversarial** no longer leads everywhere. It is in the top 3 on every new
  row and the best-calibrated on SROIE (ECE 0.052). But token logprobs (BFCL;
  close behind on SROIE) and functional self-consistency (code) rank better.
  Self-assessment in a separate call breaks on structured output: P(True)
  and the LLM judge are at chance on BFCL (0.50) and near chance on SROIE
  (0.53–0.60), i.e. they rubber-stamp. Verbalized categorical is nearly
  constant everywhere (all "High" on code).
- RewardBench both orders (same 200 pairs, A/B swapped; pooled 400 with
  chosen = A in exactly half): accuracy is 90% when chosen = A vs 81–84%
  when chosen = B. The agent picks A 53–54% of the time, and 21 of 200 pairs
  (10%) get opposite verdicts across orders (19 of them "A" both times).
  Pooled AUROC ranking: llm_judge 0.753 > adversarial 0.746 > token logprobs
  0.682 > P(True) 0.673 > verbalized 0.583 > self-consistency 0.538 >
  categorical 0.508. The top two swap (the seeded order had adversarial 0.739 ≥
  token logprobs 0.733 ≥ llm_judge 0.731), and token logprobs drops from
  0.733 to 0.628 in the flipped order, so its seeded-order result was partly
  position-dependent.
- Spend for this batch (21 new cells + 7 flipped RewardBench cells): $2.77 at
  list prices.

### Matrix 2: classifier by number of classes (gpt-4.1-mini; 3 label subsets per k, ≤100 items each)

Mean over subsets (AUROC pooled over subsets, since small-k subsets often have no errors).

| k | accuracy | verbalized: AUROC / ECE / cov@90 | token logprobs: AUROC / ECE / cov@90 | self-consistency: AUROC / ECE / cov@90 |
|---|---|---|---|---|
| 2 | ~100% | 0.73† / 0.083 / 100% | 0.90† / 0.007 / 100% | n/a† / 0.005 / 100% |
| 5 | 95% | 0.88 / 0.058 / 100% | 0.89 / 0.051 / 98% | 0.65 / 0.053 / 98% |
| 10 | 96–97% | 0.64 / 0.035 / 100% | 0.77 / 0.037 / 100% | 0.71 / 0.033 / 100% |
| 20 | 89–90% | 0.81 / 0.060 / 88% | 0.84 / 0.102 / 97% | 0.65 / 0.095 / 65% |
| 40 | 79–80% | 0.79 / 0.138 / 49% | 0.78 / 0.186 / 67% | 0.61 / 0.188 / 0% |
| 77 (full) | 73–76% | 0.76 / 0.171 / 18% | 0.81 / 0.227 / 62% | 0.75 / 0.228 / 0% |
| 150 (CLINC150) | 88–89% | 0.74 / 0.052 / 98% | 0.76 / 0.106 / 97% | — |

† k=2: 1 error in 240 pooled items, so AUROC is meaningless there.
Invalid-label rate was 0% everywhere for gpt-4.1-mini. Gemini Matrix 2 is
only the k=77 point so far (free-tier quota; see below).

Early read: accuracy falls with k while stated confidence stays flat
(verbalized ≈ 92–93%, logprobs ≈ 98–99%), so ECE grows with k and
coverage@90% collapses after k ≈ 20. Ranking (AUROC) shows no clean trend
with k; it is noisy across subsets (0.56–0.98). CLINC150 at k = 150 looks
like small-k Banking77 (89% accuracy, 97–98% coverage@90%), so dataset
difficulty / label confusability (0.13 vs 0.20) matters more than k alone.

### Gemini free tier and how to finish the Gemini cells

gemini-3.5-flash-lite (behind `gemini-flash-lite-latest`) has a
**500 requests/day** free-tier cap (quotaId
`GenerateRequestsPerDayPerProjectPerModel-FreeTier`), reset ~17:00 local time
(per the API retryDelay). Done as of 2026-10-16: p_true n=200, the k-sweep
with 1 subset at n=50, CLINC150 n=100. Remaining Gemini work, in priority order
(all resumable from cache):

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m harness.run --method self_consistency --n 100             # 3/100 done, 485 calls left (one day's quota)
& $py -m harness.sweep --method verbalized_numeric --ks 2 5 10 20 40 77 --subsets 3 --n 100  # ~1,250 calls (2-3 days)
& $py -m analysis.compare
```

### Pilot detail (Banking77, 200 test items, seed 0, `gemini-flash-lite-latest`, verbalized numeric)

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
in Banking77. Details (renders `results/_scratch/<run_id>/report.md`):
`python -m harness.report banking77__verbalized_numeric__gemini-flash-lite-latest__v1__n200_seed0`.
