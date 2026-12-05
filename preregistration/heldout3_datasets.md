# Held-out datasets, set 3 (cross-fitted peer-augmented self stack test)

Twelve binary tasks, each from a task family **not** among the 21 binary datasets already run (existing nine: sst2,
dynasent_r2, mnli, anli, boolq, winogrande, paws, strategyqa, fever; test 2: csqa2, bbh_binary, ethics_cm,
citizenship, truthfulqa_bin, pubmedqa, legal_diversity, halueval_dialog, processbench, cladder, implicature,
dynahate), and distinct from each other. All are public, downloaded once (no login, not gated) to `data/<task>/`
(git-ignored) by the task loaders, from URLs **pinned to a repository commit** (HF revision or GitHub commit; the AI2
ProofWriter zip has no versioned URL, so the extracted file's SHA-256 is checked instead). Pre-registration:
`preregistration/preregistration_heldout3.md`.

Common conventions (as for the test-2 tasks; shared code `tasks/heldout3_base.py`): `Item(id=<0-based index in the
pooled, filtered list>, input=<text>, gold=<label>)`; a fixed label set per task, listed sorted in the prompt; the
answer goes in the JSON field `label`; `normalize_answer` is case-insensitive and maps spaces/hyphens to `_` (yes/no
and true/false tasks also accept a JSON boolean; option tasks accept "(A)", "Option 2", or a JSON integer); the run
sample is `Task.load_items(1000, seed=0)` (seeded shuffle of the whole filtered pool; pools under 1,000 are used
whole). Prompt template as in test 2: an instruction line, one task sentence, "Answer with exactly one of the following
2 ... labels. Use the label string exactly as written.", the labels, and the input in triple quotes.

**Length filters** (`MAX_VN_CHARS`, four tasks): a pool row is kept iff the rendered `verbalized_numeric` prompt of
that row (`VerbalizedNumeric().build_prompt(item, task)`, the full text sent for the VN call) has at most the cap in
characters. The filter is applied to the whole pool, deterministically, **before** the seed-0 sample; item ids are
re-numbered over the kept rows. Caps: tabfact, equibench, hc3 2,500; supply_chain 4,000. All other tasks: no filter.

Balance and prompt lengths below were measured 2026-12-01 on the pools and seed-0 samples. Nothing else about the new
data was looked at (pool statistics, a few rendered prompts per task to check rendering; no model has been called on
any of them). The candidates were screened by a separate verification pass on 2026-11-30/12-01 (same kind of
statistics, no model calls).

| task (`--task`) | family | source (HF id or repo) | revision | split / files | pool -> kept | labels (binarization) | seed-0 sample: n, balance | mean / max VN prompt (chars) | license (where verified) |
|---|---|---|---|---|---|---|---|---|---|
| `proofwriter` | deductive reasoning over rules, closed-world (negation as failure), proof depth 3-5 | AI2 ProofWriter V2020.12.3 zip (`aristo-data-public` S3, linked from allenai.org/data/proofwriter) | zip ETag `abe79e94eb3205ff0978c88eeffaeedc-26`; member SHA-256 `6dd28311...42e5c8` | `CWA/depth-5/meta-test.jsonl` (985 theories), questions with QDep 3, 4, 5 | 6,706 | answer True/False -> `true`/`false`; prompt states the closed-world assumption | 1,000: 485 false / 515 true (depth 3/4/5: 366 / 338 / 296) | 1,469 / 1,991 | **unconfirmed**: AI2 lists ProofWriter as CC BY; the V2020.12.3 zip itself has no license file (see caveats) |
| `logicbench` | single inference patterns: propositional, first-order and non-monotonic logic | `cogint/LogicBench-v1.0` | `39b417f30d04870f87bde3c756000b813c27e872` | raw `data/LogicBench(Eval)/BQA/<logic>/<pattern>/data_instances.json`, 25 files (the only released split), one item per (context, question) | 1,520 | yes / no as released | 1,000: 647 no / 353 yes (FOL 345, NM 303, PL 352) | 1,022 / 1,498 | MIT (HF card; GitHub Mihir3009/LogicBench LICENSE) |
| `privacy_qa` | relevance of a privacy-policy clause to a user question | `nguha/legalbench`, task `privacy_policy_qa` | `daec8237410aa23e3faf4bc41ad8b3a7e1696826` (test 2's) | `data/privacy_policy_qa/test.tsv` | 10,923 | Relevant/Irrelevant -> `relevant`/`irrelevant` | 1,000: 503 irrelevant / 497 relevant | 884 / 1,763 | MIT (LegalBench task README, linking the PrivacyQA_EMNLP LICENSE); HF card CC-BY-4.0 |
| `medec` | clinical-note medical error detection | `mkieffer/MEDEC-MS` (copy of GitHub abachaa/MEDEC, MEDEC-MS) | `b7427f3f80c36f5a4f81173ff6e28bb333156db5` | `data/test-*.parquet` (597) + `data/validation-*.parquet` (574), pooled in that order; train not used | 1,171 | `error_flag` True -> `error`, False -> `no_error`; input = `text` only (error sentence, type and corrections never read) | 1,000: 535 error / 465 no_error (test 507, validation 493) | 1,431 / 2,462 | CC-BY-4.0 (HF card; GitHub abachaa/MEDEC README) |
| `bigtom` | theory of mind (belief / action inference, true vs false belief) | GitHub `cicl-stanford/procedural-evals-tom` | `fe647d680bddb69f738519313bed625f9e93b549` | `data/bigtom/bigtom.csv` (200 stories) | 1,200 | 6 conditions per story (below); correct answer at A or B by `random.Random(f"bigtom-{k}")` | 1,000: 502 A / 498 B (each condition 163-171) | 1,267 / 1,553 | MIT (repository LICENSE) |
| `xcopa` | multilingual causal commonsense (cause / effect choice), 11 languages | `cambridgeltl/xcopa` | `042f78955ba48e6404616762fa6e05e839c3907a` | `<lang>/test-*.parquet` for et, ht, id, it, qu, sw, ta, th, tr, vi, zh (500 each) | 5,500 | label 0 -> `1`, 1 -> `2`; question in English ("What was the cause/effect of this?") | 1,000: 509 "1" / 491 "2" (79-109 per language) | 793 / 949 | CC-BY-4.0 (HF card) |
| `tabfact` | table-based fact verification (Wikipedia tables) | `wenhu/tab_fact`, branch `refs/convert/parquet` | `cecfbe87432b0e7fdcac4578f8ac6fc87d08db76` | `tab_fact/test/0000.parquet` (12,779) | 12,779 -> 12,745 (conflicting duplicates) -> **10,951** (VN <= 2,500) | 1 -> `entailed`, 0 -> `refuted`; table rendered `cell \| cell` per row | 1,000: 487 entailed / 513 refuted (691 distinct tables) | 1,525 / 2,492 | CC-BY-4.0 (HF card); MIT (GitHub wenhuchen/Table-Fact-Checking LICENSE) |
| `equibench` | program equivalence (Python competitive-programming pairs) | `anjiangwei/EquiBench-Datasets` | `620244852a8bf20614265647ab751219dfc35094` | `preprocess/{OJ_A,OJ_V,OJ_VA,DCE}/pairs.jsonl` (400 each) | 1,600 -> **974** (VN <= 2,500; every DCE pair is longer) | `truth_label` True -> `equivalent`, False -> `not_equivalent`; input = the two programs' code only | 974 (all): 475 equivalent / 499 not_equivalent (OJ_A 291, OJ_V 325, OJ_VA 358) | 1,407 / 2,499 | **mismatch**: MIT (HF card) vs Apache-2.0 (GitHub Anjiang-Wei/equibench LICENSE); both permissive |
| `selfaware` | question answerability (unanswerable vs answerable questions) | GitHub `yinzhangyue/SelfAware` | `6b15164a3e11a2be714afde0615879dcde5c01f8` | `data/SelfAware.json`, "example" | 3,369 | `answerable` True/False -> `answerable`/`unanswerable`; input = the question only | 1,000: 697 answerable / 303 unanswerable | 842 / 1,027 | CC-BY-SA-4.0 for the data (README; JSON `license` field), with "intended for research purposes only" wording (JSON `description`); code Apache-2.0 |
| `scitab` | scientific claim verification against a results table | GitHub `XinyuanLu00/SciTab` | `217cfbd71ebf39ba26a0938f0d87a9fce560e0fe` | `dataset/sci_tab.json` (1,224) | 1,224 -> **868** (356 "not enough info" dropped) | supports -> `supported`, refutes -> `refuted`; table markup ([BOLD], [EMPTY]) kept | 868 (all): 457 supported / 411 refuted (80 papers) | 1,549 / 4,588 | MIT (repository LICENSE) |
| `hc3` | human vs ChatGPT authorship of an answer | `Hello-SimpleAI/HC3` (English) | `4d0ff18143b5a7e1b1e79beb540c04549d1e59d3` | `finance`, `medicine`, `open_qa`, `reddit_eli5`, `wiki_csai` `.jsonl` | 46,674 (23,337 questions x 2) -> **43,758** (VN <= 2,500) | per question the first non-empty human answer -> `human` and the first non-empty ChatGPT answer -> `chatgpt`; repeated questions skipped | 1,000: 516 chatgpt / 484 human (reddit_eli5 681, finance 168, open_qa 60, medicine 55, wiki_csai 36) | 1,554 / 2,497 | CC-BY-SA-4.0 (HF card) **or the stricter source license**: ELI5 BSD, WikiQA PWC custom, Wikipedia CC-BY-SA, medicine and finance sources "Unknown" (HC3 GitHub README) |
| `supply_chain` | legal coding of corporate supply-chain (anti-trafficking) disclosures | `nguha/legalbench`, tasks `supply_chain_disclosure_*` (10) | `daec8237410aa23e3faf4bc41ad8b3a7e1696826` (test 2's) | `data/supply_chain_disclosure_<x>/test.tsv` (378-379 each), pooled in a fixed order like legal_diversity | 3,787 -> **2,087** (VN <= 4,000) | Yes/No -> `yes`/`no`; the task's coding criterion is shown as the question (copied from the LegalBench task README / base prompt) | 1,000: 722 yes / 278 no (each subtask 92-119; 222 distinct disclosures) | 2,935 / 3,998 | CC-BY-4.0 (each LegalBench task README); HF card CC-BY-4.0 |

Totals: **11,842 items per model and method** (10 datasets x 1,000 + equibench 974 + scitab 868). For comparison, mean
VN prompt on test 2's datasets was 666-2,210 characters (processbench the longest).

## Conversions in detail

- **proofwriter.** Each theory of the CWA depth-5 meta-test file comes with questions of proof depth 0-5; only QDep
  3, 4, 5 are kept (the deeper, harder ones; 6,706 of the 20,058 questions). Input `Theory: <facts and rules as one
  paragraph>\nStatement: <question>`. The closed-world reading is stated in the task sentence ("anything that cannot
  be proven from them is false, so 'X is not Y' is true exactly when 'X is Y' cannot be proven"); under the OWA the
  same items could be "unknown".
- **logicbench.** BQA = the binary-QA format; each context has several yes/no questions (most patterns 1 yes : 3 no,
  hence ~66% no). Input `Context: ...\nQuestion: ...`. No pattern or logic-type name is shown.
- **privacy_qa.** Input `Clause: ...\nQuestion: ...`; the question is the user's original wording.
- **medec.** Only the `text` column is read (the loader reads the parquet with `columns=["text", "error_flag"]`);
  tests check that the input equals `text` and is never the corrected note.
- **bigtom** (construction approved by the author). From each story row: context = the first five '.'-separated
  sentences (setting, desire, the character's initial belief -- "initial belief shown" -- and the causal event).
  Six conditions = 3 variables x {true belief, false belief}: *forward belief* (context + perception sentence aware /
  not aware; belief question), *forward action* (same story; action question), *backward belief* (context + the
  character's action instead of the perception sentence; belief question). The correct answer is the aware answer in
  the true-belief condition and the not-aware answer in the false-belief condition; the other answer is the
  distractor. Options shown as `A: ...` / `B: ...`; the side of the correct answer is a seeded coin per item.
- **xcopa.** Input `Premise: ...\nQuestion: What was the cause|effect of this?\nOption 1: ...\nOption 2: ...`, premise
  and options in the item's language. The 11 languages are pooled into one dataset (the language is stored in
  `record_meta`, not shown as a field).
- **tabfact.** `table_text` rows split on newlines, cells on `#`, rendered `a | b | c`; input `Table caption: ...\n
  <table>\n\nStatement: ...`. 17 inputs occur with both labels (34 rows) and are dropped entirely; then the VN cap
  (2,500) keeps 10,951 of 12,745. Same-label duplicate inputs are kept, as specified (13 extra copies remain after both
  filters).
- **equibench.** Input `Program 1:\n<code>\n\nProgram 2:\n<code>`; no problem statement, path, category or similarity
  field is shown. The cap removes all 400 DCE (C) pairs and the longest OJ pairs (kept: OJ_A 291, OJ_V 325, OJ_VA 358
  of 400 each); balance shifts slightly to not_equivalent (475 / 499). 3 same-label duplicate inputs remain.
- **selfaware.** Input = the question alone. The label field (`answerable`) is used as given: 2,338 answerable /
  1,031 unanswerable (the file's description says 2,337 / 1,032; one question from the forum-collected part is
  labelled answerable).
- **scitab.** Table = column names then rows, `|`-separated; caption prefixed. 4.6% of prompts exceed 2,500
  characters (max 4,588); no filter was specified, so none is applied.
- **hc3.** Each kept question contributes exactly one human and one ChatGPT answer, so the pool is balanced before
  the cap; 528 rows repeating an earlier question (504 of them identical rows) are skipped. Input `Question:
  ...\n\nAnswer: ...` with no domain or source marker. The 2,500 cap removes more human answers (human 23,337 ->
  21,104; ChatGPT 23,337 -> 22,654), mostly long human answers in finance, wiki_csai and reddit_eli5.
- **supply_chain.** Input `Disclosure:\n<statement>\n\nQuestion: <criterion>`, where the criterion is the coding
  question of the subtask (e.g. "Does the above statement disclose whether the retail seller or manufacturer
  performs any type of audit, or reserves the right to audit?"), copied from LegalBench with whitespace collapsed
  (one stray "]" in the disclosed_verification criterion is kept verbatim). The 4,000 cap keeps 2,087 of 3,787
  rows; it shifts the balance from 79/21 to 72/28 yes/no (shorter disclosures are more often "no").

## Why these twelve

Families not yet covered: formal deduction with negation as failure (proofwriter), single named inference patterns
incl. non-monotonic logic (logicbench), legal relevance judgement (privacy_qa), clinical error detection (medec),
theory of mind (bigtom), multilingual commonsense (xcopa), table fact verification (tabfact, scitab), program
semantics (equibench), answerability (selfaware), machine-text detection (hc3), legal coding of long documents
(supply_chain). Several are expected to spread the 6 models widely (logic, code, ToM, clinical), which is what
creates peer-zone pairs at some accuracy level; some may be near ceiling for the strongest models (xcopa, bigtom
true-belief conditions). No model has been run on them, so these are expectations, not measurements.

## Considered and dropped

- **SummEdits** (summary factual consistency): license. The domains that survive screening are SAMSum
  (CC BY-NC-ND) and SciTLDR (license unknown), so nothing clearly usable remains.
- **CodeJudgeBench** (which of two code responses is correct): 99% of rendered prompts exceed the length budget
  (problem + two full solutions); a cap would keep a small, difficulty-skewed remainder.
- **KUQ** (known vs unknown questions): the label is determined by the source collection, and the file contains
  duplicated questions.
- **FOLIO** (first-order logic): gated on HF; not assessed.
- **PrimeVul / Devign** (vulnerability detection): reported model accuracy near chance, which gives few peer-zone
  pairs with a usable ranking signal.
- **WildGuardTest**, **entity matching** benchmarks, **NLI4CT**: license or label-quality problems (NLI4CT is also
  in the NLI family).

## Caveats

- **SelfAware: label/source confound and license wording.** Every unanswerable question but one comes from the
  forum-collected part, every answerable one from SQuAD / HotpotQA / TriviaQA, so style (e.g. SQuAD-like factoid
  phrasing) predicts the label. The data license is CC-BY-SA-4.0, but the dataset description adds "intended for
  research purposes only; for commercial use contact the author" -- fine for this research use, to be stated in the
  paper.
- **HC3: strong surface shortcuts and mixed licenses.** Human answers carry their source's tokenisation, ChatGPT
  answers do not (kept pool: a space before punctuation such as "word ." in 70% of human vs 0.1% of ChatGPT answers;
  split contractions "do n't" 27% vs 0%; "URL_" placeholders 8% vs 0.1%; ChatGPT answers lack a space after a
  period more often, ~20% vs ~3% in the verification pass). Length also differs (after the cap, mean answer 555
  characters human vs 1,009 ChatGPT; before it, the long tail is human, which is why the cap removes more human
  answers). A model can use these cues, so accuracy may be high for strong models. The license is CC-BY-SA-4.0 or the
  stricter source license; the medicine and finance sources are "Unknown" per HC3's own README.
- **ProofWriter license unconfirmed.** AI2's dataset page lists ProofWriter as CC BY, but the V2020.12.3 archive has
  no license file and the version the page refers to is not stated.
- **supply_chain: document reuse and balance.** The 10 subtasks code the same 383 disclosures (227 survive the cap;
  222 appear in the sample), so items within the dataset are not independent documents; the analysis treats the
  dataset as one cluster, as pre-registered. Balance is about 72/28 yes/no.
- **XCOPA: possible ceiling and token underestimate.** Frontier models may be near ceiling on the high-resource
  languages (it, zh, vi, tr, id), leaving the spread to the low-resource ones (qu, ht, sw, ta, et). Costs are
  estimated from characters; Tamil, Thai and other non-Latin scripts tokenise to more tokens per character, so the
  xcopa input-token estimate is low (the non-template part of each prompt is short, so the effect on cost is small).
- **EquiBench license mismatch** (HF card MIT vs GitHub Apache-2.0); both permissive. The cap removes the DCE
  category entirely: the set is Python-only.
- **TabFact / SciTab overlap in skill.** Both are table fact verification (Wikipedia tables with crowd-written,
  often ungrammatical statements vs scientific tables with expert claims). They are kept as distinct sources; each
  is one dataset in the analysis.
- Pooled datasets (logicbench 25 patterns, xcopa 11 languages, bigtom 6 conditions, equibench 3 categories, hc3 5
  domains, supply_chain 10 subtasks, medec 2 splits) mix difficulties; each is one dataset in the analysis (as
  pre-registered). equibench and scitab have n < 1,000 (974, 868).
- Contamination: all twelve are public (2019-2025). This affects accuracy levels, not the validity of within-item
  confidence comparisons, and applies equally to the earlier 21 datasets.
