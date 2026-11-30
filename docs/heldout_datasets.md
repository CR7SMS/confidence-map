# Held-out datasets for the Peer Check replication

Three binary classification tasks, each from a task family **not** among the six original datasets (sentiment: sst2,
dynasent_r2; NLI: mnli, anli; passage yes/no QA: boolq; Winogrande-style coreference: winogrande). All three are
public Hugging Face datasets, downloaded once (no login, not gated) to `data/<task>/` (git-ignored), and the
download URL is **pinned to a repository commit hash**, so the item pool cannot change under us.

Common conventions (as for the six originals, `tasks/intent.py`): items are `Item(id=<0-based row index in the
pooled/filtered list>, input=<text>, gold=<label>)`; labels are listed sorted in the prompt; the answer goes in the
JSON field `label`; `normalize_answer` is case-insensitive and maps spaces/hyphens to `_`; the run sample is
`Task.load_items(1000, seed=0)` (seeded shuffle of the whole pool, nested prefixes). Seed-0 n=1000 class balance is
given below (measured 2026-11-30).

| task (`--task`) | family | HF dataset id | revision (commit) | split / files used | pool | labels (binarization) | seed-0 n=1000 balance | license |
|---|---|---|---|---|---|---|---|---|
| `paws` | paraphrase identification | `google-research-datasets/paws`, config `labeled_final` | `161ece9501cf0a11f3e48bd356eaa82de46d6a09` | `labeled_final/test-00000-of-00001.parquet` (test) | 8,000 pairs | `paraphrase` (label 1) / `not_paraphrase` (label 0); already binary | 583 not_paraphrase / 417 paraphrase | "other" on HF; Google: free for any purpose, attribution appreciated |
| `strategyqa` | yes/no multi-step (implicit) reasoning, closed-book | `ChilleD/StrategyQA` | `705562638fe1d8ca6bb98c66fc8f94d45fda8c83` | `data/test-...bae602f3ee37f4ca.parquet` (687) then `data/train-...506370352f622815.parquet` (1,603), pooled; disjoint qids | 2,290 questions (= the original labeled StrategyQA train set; the official test set has no public answers) | `yes` (answer True) / `no` (False); already binary | 557 no / 443 yes | MIT |
| `fever` | fact verification, closed-book | `copenlu/fever_gold_evidence` | `a6b8d891d393e97a4efac791afffb2d7de5e57c6` | `valid.jsonl` (labeled FEVER 1.0 dev claims, one row per claim x gold-evidence set; 15,935 rows) | 6,505 claims | SUPPORTS -> `true`, REFUTES -> `false`; NOT ENOUGH INFO dropped (6,410 rows); deduplicated by claim text (first kept), 1 claim text with both labels dropped | 494 false / 506 true | CC-BY-SA-3.0 / GPL-3.0 (as listed on HF) |

## Inputs and prompts

- **paws** (`tasks/paws.py`): input `Sentence 1: ...\nSentence 2: ...`, text exactly as released (PAWS-Wiki is
  tokenized, e.g. ` ,`). Prompt: "You are a paraphrase-identification classifier. Decide whether the two sentences
  are paraphrases, i.e. have exactly the same meaning. ..." Mean rendered VN prompt 828 characters.
- **strategyqa** (`tasks/strategyqa.py`): the question only; the `facts`, `term` and `description` fields are
  **not** shown (closed-book; otherwise the task would collapse to passage QA, the BoolQ family). Prompt: "You are a
  question-answering classifier for yes/no questions that need multi-step reasoning. Using your own knowledge and
  reasoning, answer the yes/no question ..." A JSON boolean answer (`true`/`false`) is normalized to yes/no.
  Mean VN prompt 630 characters.
- **fever** (`tasks/fever.py`): the claim only; the gold evidence is **not** shown (with evidence, SUPPORTS vs
  REFUTES is NLI, a family already among the six). Prompt: "You are a fact-verification classifier. Using your own
  knowledge, decide whether the claim about the world is true or false. ..." A JSON boolean answer is normalized to
  true/false. Mean VN prompt 586 characters.

For comparison, mean rendered VN prompt length on the six originals (seed-0 samples): sst2 619, dynasent_r2 571,
mnli 879, anli 1,095, boolq 1,147, winogrande 717 characters.

## Why these three, and what was rejected

- PAWS is the preferred paraphrase set; MRPC (GLUE) would be the fallback. The PAWS test split is human-labeled.
- StrategyQA: `ChilleD/StrategyQA` is a plain-parquet MIT copy with answers; `wics/strategy-qa` is a loading-script
  dataset (no parquet files at the pinned head) and `tasksource/strategy-qa` has the train json only, so the ChilleD
  copy was used. Pooling its two files gives the full 2,290 labeled questions, enough for n=1000.
- FEVER: `fever/fever` is a loading-script dataset; `copenlu/fever_gold_evidence` has the labeled dev claims as plain
  jsonl. Closed-book claim verification was chosen over evidence-based verification to keep the task family distinct
  from NLI. SciFact (`allenai/scifact`, script dataset, CC-BY-NC) and Climate-FEVER (`tdiggelm/climate_fever`,
  license "unknown", ~1.5k claims, multi-way labels) were not used.

## Caveats

- Contamination: all three are older public benchmarks (2018-2021); closed-book FEVER and StrategyQA in particular
  test knowledge a model may have memorised. This affects accuracy levels, not the validity of the within-item
  confidence comparisons, and applies equally to the six originals.
- FEVER claims are short and sometimes ungrammatical crowd-written mutations ("Brad Wilk helped co-found Rage in
  1962."); labels refer to 2017 Wikipedia.
