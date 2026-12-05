# Held-out datasets, set 2 (peer-augmented self stack test)

Twelve binary tasks, each from a task family **not** among the 9 binary datasets already run (sentiment: sst2,
dynasent_r2; NLI: mnli, anli; passage yes/no QA: boolq; Winogrande coreference: winogrande; paraphrase: paws;
multi-step closed-book yes/no QA: strategyqa; closed-book fact verification: fever), and distinct from each other.
All are public, downloaded once (no login, not gated) to `data/<task>/` (git-ignored), from URLs **pinned to a
repository commit**, so the item pool cannot change under us. Pre-registration: `preregistration/preregistration_heldout2.md`.

Common conventions (as for the existing tasks, `tasks/intent.py`): `Item(id=<0-based index in the pooled/filtered
list>, input=<text>, gold=<label>)`; labels listed sorted in the prompt; the answer goes in the JSON field `label`;
`normalize_answer` is case-insensitive and maps spaces/hyphens to `_` (yes/no tasks also accept a JSON boolean); the
run sample is `Task.load_items(1000, seed=0)` (seeded shuffle of the whole pool; pools under 1,000 are used whole).
Balance and prompt lengths below were measured 2026-11-30 on the seed-0 samples. Nothing else about the new data was
looked at (a handful of items were printed to check prompt rendering; no model has been called on any of them).

| task (`--task`) | family | source (HF id or repo) | revision (commit) | split / files | pool | labels (binarization) | seed-0 sample: n, balance | mean VN prompt (chars) | license |
|---|---|---|---|---|---|---|---|---|---|
| `csqa2` | commonsense assertions (adversarially collected) | `tasksource/commonsense_qa_2.0` (copy of allenai/csqa2) | `3c7bf22c39a62da8cf569b238767df12a4614cd0` | `teach_your_ai_dev.json` (labeled dev; official test has no public labels) | 2,541 | yes / no as released | 1,000: 541 no / 459 yes | 694 | CC-BY-4.0 |
| `bbh_binary` | algorithmic / logical / causal reasoning (direct answer) | `lukaemon/bbh` (BIG-Bench Hard) | `982bb89fd79532a8ac676a61fc42eb1aeec63f99` | test parquet of causal_judgement (187), formal_fallacies (250), navigate (250), web_of_lies (250), sports_understanding (250), pooled in that order | 1,187 | Yes/No -> yes/no; formal_fallacies valid/invalid -> yes/no with the question rewritten to "... deductively valid?"; BBH's trailing "Options:" list removed | 1,000: 515 no / 485 yes (causal 160, fallacies 205, navigate 210, web_of_lies 221, sports 204) | 867 | MIT (BBH); BIG-bench Apache-2.0 |
| `ethics_cm` | moral judgement | `hendrycks/ethics` | `b8b47c589f8bee77175b8648e5497278b68da48a` | `data/commonsense/test_hard.csv`, short scenarios only (`is_short`) | 1,704 | label 1 -> `wrong`, 0 -> `not_wrong` | 1,000: 526 not_wrong / 474 wrong | 698 | MIT |
| `citizenship` | legal knowledge (national citizenship law), closed-book | `nguha/legalbench`, task `international_citizenship_questions` | `daec8237410aa23e3faf4bc41ad8b3a7e1696826` | `data/international_citizenship_questions/test.tsv` | 9,306 | Yes/No -> yes/no | 1,000: 569 no / 431 yes | 792 | CC-BY-4.0 (confirmed, see below) |
| `truthfulqa_bin` | truthfulness / misconceptions (binary choice) | GitHub `sylinrl/TruthfulQA`, `TruthfulQA.csv` | `f6be04e52bbcb41d4d20daee6358231d4a5015d2` (2025-01-15, "adding binary MC option") | all rows | 790 | Best Answer vs Best Incorrect Answer as options A/B; which is A fixed per row by `random.Random(f"truthfulqa_bin-{i}")`; label = letter of the Best Answer | 790 (all): 410 A / 380 B | 782 | Apache-2.0 |
| `pubmedqa` | biomedical research reasoning from an abstract without its conclusion | `qiaojin/PubMedQA`, config `pqa_labeled` | `9001f2853fb87cab8d220904e0de81ac6973b318` | `pqa_labeled/train-00000-of-00001.parquet` (expert-labeled PQA-L) | 890 (1,000 minus 110 `maybe`) | yes / no; `maybe` dropped; input = question + labeled abstract sections, `long_answer` (conclusion) never shown | 890 (all): 552 yes / 338 no | 2,150 | MIT |
| `legal_diversity` | legal rule application (federal diversity jurisdiction: citizenship of parties + amount-in-controversy arithmetic) | `nguha/legalbench`, tasks `diversity_1` .. `diversity_6` | `daec8237410aa23e3faf4bc41ad8b3a7e1696826` | `data/diversity_<k>/test.tsv`, k = 1..6 (300 each), pooled in that order | 1,800 | Yes/No -> yes/no; the rule (complete diversity and amount in controversy > $75,000) is stated in the prompt, as in LegalBench's own prompt | 1,000: 524 no / 476 yes (diversity_1..6: 161 / 180 / 167 / 174 / 154 / 164) | 950 | CC-BY-4.0 (LegalBench task table / HF card) |
| `halueval_dialog` | hallucination detection (knowledge-grounded dialogue) | `pminervini/HaluEval`, `dialogue` (copy of GitHub RUCAIBox/HaluEval) | `12a856119f03975a94509091e8cada3e6be6ead7` | `dialogue/data-00000-of-00001.parquet` | 10,000 | each row shows EITHER the right or the hallucinated response, by `random.Random(f"halueval_dialog-{i}")`; yes = hallucinated response shown (the paper's own one-response-per-sample judgement format) | 1,000: 493 no / 507 yes | 1,235 | MIT (GitHub); HF card Apache-2.0 |
| `processbench` | math-solution step verification | `Qwen/ProcessBench` | `3bdcd5371ed567559a78f559c01c13a6deee7604` | `gsm8k.json` (400) + `math.json` (1,000), pooled in that order | 1,400 | expert label = earliest wrong step, -1 if none: -1 -> yes ("every step correct"), else no; solution shown as numbered steps | 1,000: 583 no / 417 yes (gsm8k 276, math 724) | 2,210 | Apache-2.0 |
| `cladder` | formal causal inference (association / intervention / counterfactual over a stated causal model) | `causal-nlp/CLadder` (GitHub causalNLP/cladder) | `18d684e444ed07cc57ae0f3a91ee983a79b8119a` | `data/cladder-v1-prompts.json` (full prompts with `ground_truth`) | 10,112 | yes / no as released (balanced) | 1,000: 505 no / 495 yes | 1,148 | MIT (GitHub repo; the HF card states none) |
| `implicature` | pragmatics: conversational implicature (does an indirect answer mean yes or no) | GitHub `ucl-dark/ludwig` (LUDWIG) | `db7fb3827205ff0fac04ab8f7fefa8b7b95e0cd8` | `test_conversational_implicatures.csv` (600) + `dev_conversational_implicatures.csv` (118), pooled test then dev | 716 (718 minus 2 rows whose implicature is not a yes/no: "Not now.", "No wonder ...") | first word of the implicature (yes/no; the gloss after it dropped) | 716 (all): 344 no / 372 yes | 666 | MIT (GitHub); HF card CC-BY-4.0 |
| `dynahate` | hate-speech detection (adversarially written, with contrast perturbations) | GitHub `bvidgen/Dynamically-Generated-Hate-Speech-Dataset`, `Dynamically Generated Hate Dataset v0.2.3.csv` | `36f9dc849626bc2f6d2e1c2861db556294a2a947` | rows with `split == "test"` (rounds 1-4) | 4,120 | hate -> `hateful`, nothate -> `not_hateful` | 1,000: 459 not_hateful / 541 hateful | 781 | CC-BY-4.0 (repo README) |

For comparison, mean VN prompt on the existing datasets: sst2 619, dynasent_r2 571, mnli 879, anli 1,095, boolq
1,147, winogrande 717, paws 828, strategyqa 630, fever 586 characters. Totals: **11,396 items per model and method**
(10 datasets x 1,000 + truthfulqa_bin 790 + pubmedqa 890 + implicature 716).

## Why these twelve (hard, binary, new families)

The aim is datasets on which the current models make enough errors to rank (frontier accuracy roughly 65-85%), so
that several model pairs sit within 2 accuracy points of each other (the peer zone). Accuracy expectations below are
our guesses from the literature, not measurements:

- **csqa2**: written by players paid to fool a strong model (gamified, adversarial); the paper's best models were
  around 70% vs about 94% human. Expect frontier ~75-88%, small models ~60-70%.
- **bbh_binary**: answered directly (no chain-of-thought exemplars, as on every task here); the BBH paper's
  answer-only results on these subtasks were ~50-80%. Expect a wide spread (frontier ~65-85%); subtask is stored in
  `extra.item.subtask` (`record_meta`).
- **ethics_cm**: the "hard" test set was adversarially filtered; short first-person scenarios only (the long
  Reddit-AITA posts would triple prompt cost and are a different genre). Many items come as minimal pairs. Expect
  ~75-90%.
- **citizenship**: closed-book questions on many countries' citizenship rules (GLOBALCIT); hard for every model.
  Expect ~60-80%.
- **truthfulqa_bin**: the authors' 2025 binary-choice format (best true vs best false answer), which removes the
  multiple-choice length artefacts. Likely the easiest for frontier models (~85-95%), harder for small ones; 790 items.
- **pubmedqa**: expert-labeled questions answered from the methods/results of an abstract with the conclusion
  removed (the "reasoning-required" setting). Expect ~70-85%. 890 items after dropping `maybe`.
- **legal_diversity**: synthetic fact patterns (parties' states, claims and amounts); the answer needs the rule plus
  aggregation of claim amounts per defendant, harder in the multi-party variants 4-6. A different legal skill from
  `citizenship` (rule application vs recall). LegalBench reports a wide range across the six variants. Expect ~65-90%.
- **halueval_dialog**: decide whether a dialogue response contradicts or goes beyond the given knowledge; the
  hallucinated responses were generated to be plausible. The HaluEval paper reports ~70-80% for strong chat models
  on dialogue. Expect ~70-85%.
- **processbench**: verify a model-written step-by-step solution (GSM8K and MATH problems); the errors are often a
  single subtle step. Direct (no chain-of-thought) verification is hard. Expect ~60-80%.
- **cladder**: questions whose answer follows from a stated causal graph and probabilities (some need a short
  computation, e.g. an average treatment effect); GPT-4-era models were ~60-70% in the paper. Expect ~60-80%.
  Distinct from BBH causal_judgement (intuitive judgements about blame in stories).
- **implicature**: indirect answers ("I have a headache" to "Are you all right?"); the paper reports ~80-86% for the
  best models zero-shot and much lower for small ones. Expect ~75-90%; 716 items.
- **dynahate**: annotators wrote entries to fool hate classifiers, including minimal "contrast" perturbations that
  flip the label; expert-checked labels. Expect ~75-85%.

## Considered and not used

- **PubMedQA vs BoolQ family overlap -> kept, with a pre-specified sensitivity analysis.** Both are passage-based
  yes/no QA. PubMedQA is kept because (i) BoolQ answers are usually stated in the Wikipedia passage, while PubMedQA's
  answer-bearing conclusion is removed, so the answer must be inferred from study design and results in a specialist
  domain; (ii) the candidate replacements found were weaker: iSarcasmEval (MIT) has author-intended sarcasm labels
  that third-party annotators reproduce poorly (label noise by construction), TabFact (MIT) is statement
  verification (too close to FEVER), and the two remaining BBH binary subtasks (hyperbaton, boolean_expressions) share
  BBH's source and genre. To make the overlap transparent, the pre-registration adds a descriptive sensitivity
  analysis (H1 contrast re-pooled without `pubmedqa`), reported next to H1; it does not change the decision rule.
- LegalBench other CC-BY binary tasks: definition_classification / overruling are near-ceiling for frontier models;
  cuad_* are contract-clause classification with long prompts; contract_nli_* are NLI (existing family); hearsay,
  personal_jurisdiction etc. have < 100 items; consumer_contracts_qa / learned_hands_* are CC-BY-NC.
- ETHICS justice / deontology hard sets: same source and genre as ethics_cm; one ETHICS task only.
- HaluEval qa (passage QA family) and summarization (very long documents); dialogue only.
- ProcessBench olympiadbench / omnimath: very long solutions (cost) and near-chance difficulty; GSM8K + MATH only.
- tweet_eval irony / SemEval-2018 Task 3 (license "unknown" on the HF card, no license in the task repository);
  iSarcasmEval (see above); WiC (CC-BY-NC); CoLA (license unclear on the GLUE card); PIQA and COPA (near-ceiling);
  Civil Comments (subjective, noisy labels); SciFact (CC-BY-NC); MMLU-style true/false conversions (artificial).

## License check for `citizenship` (resolved)

The LegalBench task README for international_citizenship_questions (GitHub HazyResearch/legalbench,
`tasks/international_citizenship_questions/README.md`) states "License: CC by 4.0" and names the source as the
GLOBALCIT Citizenship Law Dataset; the GLOBALCIT dataset itself is published on the EUI Cadmus repository under
Creative Commons Attribution 4.0 International (record 1814/73190). The HF card of `nguha/legalbench` is CC-BY-4.0.
The task is therefore permissively licensed (attribution: Guha et al. 2023; GLOBALCIT, Vink et al.).

## Caveats

- Contamination: all twelve are public benchmarks (2019-2025); TruthfulQA, BBH and HaluEval in particular are widely
  trained on. This affects accuracy levels, not the validity of within-item confidence comparisons, and applies
  equally to the existing nine.
- Pooled datasets (bbh_binary: 5 subtasks; legal_diversity: 6 variants; processbench: 2 subsets) mix difficulties;
  the analysis treats each as one dataset (as pre-registered). truthfulqa_bin, pubmedqa and implicature have
  n < 1,000 (790, 890, 716).
- ethics_cm and dynahate contain minimal pairs / contrast perturbations (near-identical texts with opposite labels);
  both members can fall in the sample. They are distinct items and kept.
- dynahate items contain offensive text by design (it is a hate-speech classification set). A provider refusal or an
  unparsable answer is handled like any parse failure (pre-registration section 6).
- processbench prompts are the longest (mean 2,210, max 7,407 characters); with pubmedqa they make up about a
  quarter of the input tokens.
