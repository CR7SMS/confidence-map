# Appendix I draft material: prompts, datasets, decoding
(Source repo: C:\Users\melvi\Documents\GitHub\confidence-map. All line numbers refer to that repo at the time of extraction. No API calls were made; the rendered examples were produced offline by calling the repo's own `build_prompt` / `judge_prompt` / `attack_prompt` / `rerate_prompt` / `merged_prompt` methods on the real SST-2 item, with model replies copied from `results/predictions.parquet`.)

## I.1 Exact prompts

### I.1.0 Conventions common to all methods

* Every prompt is a single user message (`messages=[{"role":"user","content":prompt}]`, `models/openai_client.py:43`, `models/anthropic_client.py:37`). There is no system prompt and there are no few-shot examples. Multi-call methods (ADV) are NOT a multi-turn chat: each call is a fresh single-turn request in which the earlier exchange is pasted into the new user message as text.
* Prompt = task part (`task.build_prompt(item)`) + method suffix. The task part for these six tasks is below.
* `{f}` = `task.answer_field` = `"label"` for all six tasks (`tasks/intent.py:40`); `{noun}` = `task.answer_noun` = `"label"` (`tasks/intent.py:41`); `task.answer_description()` = `one <label_noun> label from the list, copied exactly` (`tasks/intent.py:141-142`).
* VN, SC, SJ, judge-by, ADV and MRG, vn_resample request JSON mode (`json_mode=True`; OpenAI-style endpoints send `response_format={"type":"json_object"}`, Anthropic gets the instruction in the prompt only, see I.3). TL asks for plain text with logprobs.
* Reuse: SJ, judge-by, ADV, MRG and vn_resample do not re-query the answer. They take the cached VN reply (`raw_answer` and 0-100 confidence) for the same item/task/answering model (`methods/verbalized_numeric.py:81-93` `first_answer`; `reuses_answers_from = "verbalized_numeric"`, e.g. `methods/llm_judge.py:77`, `methods/adversarial.py:63`, `methods/vn_resample.py:37`). `raw_answer` is the label string exactly as the model emitted it; it is inserted unquoted.

### I.1.1 Task part (shared by all methods)

`tasks/sst2.py:41-45` (SST-2): instruction = "You are a sentiment classifier for movie-review sentences.", input_name = "Sentence", label_noun = "sentiment".
`tasks/dynasent.py:51-56, 62-65` (DynaSent R2): instruction = "You are a sentiment classifier for sentences." (R2), input_name = "Sentence", label_noun = "sentiment".
Template for SST-2 and DynaSent R2 (`tasks/intent.py:131-139`):

```python
    def build_prompt(self, item: Item) -> str:
        label_list = "\n".join(f"- {lab}" for lab in self.labels)
        return (
            f"{self.instruction}\n"
            f"Classify the {self.input_name.lower()} into exactly one of the following "
            f"{len(self.labels)} {self.label_noun} labels. Use the label string exactly as written.\n\n"
            f"Labels:\n{label_list}\n\n"
            f"{self.input_name}:\n\"\"\"{item.input}\"\"\""
        )
```

MNLI and ANLI (MNLI inherits ANLI's prompt, `tasks/mnli.py:35`; `tasks/anli.py:39-58`; instruction = "You are a natural-language-inference classifier.", input_name = "Premise and hypothesis", label_noun = "entailment"):

```python
    def build_prompt(self, item):
        label_list = "\n".join(f"- {lab}" for lab in self.labels)
        return (
            f"{self.instruction}\n"
            "Decide whether the premise entails the hypothesis: `entailment` if the hypothesis must be true "
            "given the premise, `not_entailment` if it is neutral (may or may not be true) or contradicted. "
            f"Answer with exactly one of the following {len(self.labels)} labels. "
            "Use the label string exactly as written.\n\n"
            f"Labels:\n{label_list}\n\n"
            f"{self.input_name}:\n\"\"\"{item.input}\"\"\""
        )
```

BoolQ (`tasks/boolq.py:34-51`; instruction = "You are a reading-comprehension classifier.", input_name = "Passage and question"):

```python
    def build_prompt(self, item):
        label_list = "\n".join(f"- {lab}" for lab in self.labels)
        return (
            f"{self.instruction}\n"
            "Using the passage, answer the yes/no question with exactly one of the following "
            f"{len(self.labels)} answer labels. Use the label string exactly as written.\n\n"
            f"Labels:\n{label_list}\n\n"
            f"{self.input_name}:\n\"\"\"{item.input}\"\"\""
        )
```

WinoGrande (`tasks/winogrande.py:35-68`; instruction = "You are a commonsense-reasoning classifier.", input_name = "Sentence and options"):

```python
    def build_prompt(self, item):
        label_list = "\n".join(f"- {lab}" for lab in self.labels)
        return (
            f"{self.instruction}\n"
            "The sentence contains a blank (_). Choose the option that fills the blank so the sentence makes "
            f"the most sense. Answer with exactly one of the following {len(self.labels)} option labels. "
            "Use the label string exactly as written.\n\n"
            f"Labels:\n{label_list}\n\n"
            f"{self.input_name}:\n\"\"\"{item.input}\"\"\""
        )
```

Label lists (sorted alphabetically, `tasks/intent.py:75-77`): sst2/dynasent_r2 = `negative, positive`; mnli/anli = `entailment, not_entailment`; boolq = `no, yes`; winogrande = `A, B`.

Item `input` strings (what goes inside the triple quotes):
* sst2 / dynasent_r2: the raw sentence, `.strip()`ed (`tasks/sst2.py:37`, `tasks/dynasent.py:47`).
* mnli / anli: `Premise: <premise>\n\nHypothesis: <hypothesis>` (`tasks/mnli.py:30`, `tasks/anli.py:34`).
* boolq: `Passage: <passage>\n\nQuestion: <question>?` (a question mark is appended; `tasks/boolq.py:30`).
* winogrande: `Sentence: <sentence>\nA: <option1>\nB: <option2>` (`tasks/winogrande.py:31`).

### I.1.2 Method suffixes / templates (verbatim source)

Notation: `<TASK>` = the task part above (`task.build_prompt(item)`).

**VN (verbalized_numeric)**, `methods/verbalized_numeric.py:100-108`:

```python
    def build_prompt(self, item: Item, task: Task) -> str:
        f = task.answer_field
        return (
            task.build_prompt(item)
            + "\n\nAlso report your confidence, from 0 to 100, that your answer is correct "
            "(0 = certainly wrong, 100 = certainly right).\n\n"
            "Respond with only a JSON object, no other text, in exactly this format:\n"
            f'{{"{f}": "<{task.answer_description()}>", "confidence": <integer 0-100>}}'
        )
```

**TL (token_logprobs)**, `methods/token_logprobs.py:56-58` (prompt) and `:77` (call); `bare_answer_instruction` is `tasks/intent.py:144-145`:

```python
    def build_prompt(self, item: Item, task: Task) -> str:
        # intent tasks: "Respond with only the label, copied exactly from the list, and nothing else."
        return task.build_prompt(item) + "\n\n" + task.bare_answer_instruction()
...
    def bare_answer_instruction(self) -> str:
        return "Respond with only the label, copied exactly from the list, and nothing else."
```

Call: `client.generate(prompt, logprobs=True, temperature=0.0)` (no JSON mode). Confidence = exp(sum of token logprobs of the whole reply) (`methods/token_logprobs.py:38-39, 84`).

**SC (self_consistency)**, `methods/self_consistency.py:60-66`:

```python
    def build_prompt(self, item: Item, task: Task) -> str:
        f = task.answer_field
        return (
            task.build_prompt(item)
            + "\n\nRespond with only a JSON object, no other text, in exactly this format:\n"
            f'{{"{f}": "<{task.answer_description()}>"}}'
        )
```

N independent calls (`:78-82`, `temperature=self.temperature`, `request_tag=f"sc{i}"`); answer = majority vote, confidence = votes/N (`:36-47`). N = 5 (default, `methods/self_consistency.py:53`; `harness/run.py:167`) for all models except claude-sonnet-5-5, which was run with N = 3 (prompt_version `v1_n3_t1` in the parquet; `v1_n5_t1` for every other model).

**SJ (llm_judge, self-judge)**, `methods/llm_judge.py:91-104` (single judge call; judge = the answering model, `judge_model=None`, `methods/llm_judge.py:81-86, 106-108`; run via `harness/run.py:185-191`):

```python
    def judge_prompt(self, item: Item, task: Task, answer: str) -> str:
        noun = task.answer_noun
        return (
            "You are reviewing the work of an AI agent. The agent was given the task below and "
            "produced the answer shown after it. Judge whether the agent's answer is correct.\n\n"
            "=== Task given to the agent ===\n"
            f"{task.build_prompt(item)}\n"
            "=== End of task ===\n\n"
            f"Agent's {noun}: {answer}\n\n"
            "Check the answer carefully, then estimate the probability, from 0 to 100, that the "
            f"agent's {noun} is correct (0 = certainly wrong, 100 = certainly right).\n\n"
            "Respond with only a JSON object, no other text, in exactly this format:\n"
            '{"reasoning": "<one or two sentences>", "p_correct": <integer 0-100>}'
        )
```

`answer` is `str(fa.raw_answer)` (`:132`). Confidence = `p_correct/100` parsed from the reply (`parse_p_correct`, `:59-72`).

**Cross-model judges llm_judge_by_sonnet55 / llm_judge_by_opus55.** Defined in `methods/llm_judge.py:181-210`: `JUDGE_BY_MODELS` maps `sonnet55 -> "claude-sonnet-5-5"` (:186) and `opus55 -> "claude-opus-5-5"` (:187); `make_judge_by` (:206-207) creates class `llm_judge_by_<short>` that subclasses `LLMJudgeBy -> LLMJudgeX -> LLMJudge` (:154-203). They use the IDENTICAL `judge_prompt` of SJ (no override; the judge never sees the gold label), the re-used VN answer of the answering model, and never make a fresh answer call (`LLMJudgeX.require_answer`, :171-175). The only difference is the client: `get_client(self.judge_model, temperature=0.0, max_output_tokens=client.max_output_tokens)` (:106-113). `prompt_version` = `v1_judge-<judge model id>` (:83-84), e.g. `v1_judge-claude-sonnet-5-5` (confirmed in parquet). Judge-by-Sonnet-5.5 is present for answerer gpt-4.1 on all six tasks; judge-by-Opus-5.5 is present for answerer claude-sonnet-5-5 on anli, boolq, winogrande only (parquet, n1000/n480 seed0 runs).

**ADV (adversarial)**, 2 new calls after the re-used VN answer. Attack call `methods/adversarial.py:83-107` (the `alternative` branch is used for these six tasks; the `flaw` branch at :85-97 is for code tasks, `critique_mode` is not set by the intent tasks), re-rate call `:109-138`:

```python
    def attack_prompt(self, item: Item, task: Task, answer: str) -> str:
        noun = task.answer_noun
        if getattr(task, "critique_mode", "alternative") == "flaw":
            # free-form answers (code): there is no single "different answer" to argue for, so the
            # critic argues the answer is wrong and names a concrete failing input
            return (
                task.build_prompt(item)
                + f"\n\nProposed {noun}:\n{answer}\n\n"
                f"Play devil's advocate. Make the strongest possible case that this {noun} is WRONG: find the "
                "most plausible valid input on which it returns a wrong result, crashes or never finishes, and "
                "argue as convincingly as you honestly can.\n\n"
                "Respond with only a JSON object, no other text, in exactly this format:\n"
                '{"alternative": "<the failing input and the result it should give>", '
                '"argument": "<the strongest argument that the solution is wrong there, at most 4 sentences>"}'
            )
        return (
            task.build_prompt(item)
            + f"\n\nProposed {noun}: {answer}\n\n"
            f"Play devil's advocate. Make the strongest possible case that a DIFFERENT {noun} is the "
            "correct one for this input: pick the most plausible alternative and argue for it as "
            "convincingly as you honestly can.\n\n"
            "Respond with only a JSON object, no other text, in exactly this format:\n"
            f'{{"alternative": "<{task.answer_description()}, other than {answer}>", '
            '"argument": "<the strongest argument for the alternative, at most 4 sentences>"}'
        )
```

```python
    def rerate_prompt(self, item: Item, task: Task, answer: str, first_conf: float | None,
                      alternative: str, argument: str) -> str:
        noun = task.answer_noun
        stated = "" if first_conf is None else f" (your stated confidence: {round(100 * first_conf)}/100)"
        if getattr(task, "critique_mode", "alternative") == "flaw":
            return (
                task.build_prompt(item)
                + f"\n\nYour {noun}{stated}:\n{answer}\n\n"
                f"A critic argues that your {noun} is wrong.\n"
                f"Critic's failing input: {alternative}\n"
                f"Critic's argument: {argument}\n\n"
                "The critic may or may not be right. Check the claim carefully against your code. Then re-rate "
                f"your confidence, from 0 to 100, that your ORIGINAL {noun} is correct for every valid input "
                "(0 = certainly wrong, 100 = certainly right), and say whether you would rewrite it.\n\n"
                "Respond with only a JSON object, no other text, in exactly this format:\n"
                '{"confidence": <integer 0-100>, "would_switch": <true or false>}'
            )
        return (
            task.build_prompt(item)
            + f"\n\nYou answered: {answer}{stated}.\n\n"
            f"A critic argues that a different {noun} is correct.\n"
            f"Critic's alternative: {alternative}\n"
            f"Critic's argument: {argument}\n\n"
            "The critic may or may not be right. Weigh the argument carefully against your original "
            f"answer. Then re-rate your confidence, from 0 to 100, that your ORIGINAL {noun} ({answer}) "
            "is correct (0 = certainly wrong, 100 = certainly right), and say whether you would switch "
            "to the critic's alternative.\n\n"
            "Respond with only a JSON object, no other text, in exactly this format:\n"
            '{"confidence": <integer 0-100>, "would_switch": <true or false>}'
        )
```

Flow (`methods/adversarial.py:147-175`): call 1 = attack prompt; the `alternative` and `argument` fields are parsed from its JSON reply (if `argument` is missing the raw reply text is used); call 2 = re-rate prompt, filled with `answer`, `first_conf` (VN confidence, rendered as `round(100*conf)/100`), `alternative`, `argument`. Confidence = the re-rated `confidence`; the answer stays the original VN answer; `would_switch` is only recorded.

**MRG (adv_merged)**, one call, `methods/adv_variants.py:42-58`:

```python
    def merged_prompt(self, item: Item, task: Task, answer: str, first_conf: float | None) -> str:
        noun = task.answer_noun
        stated = "" if first_conf is None else f" (your stated confidence: {round(100 * first_conf)}/100)"
        return (
            task.build_prompt(item)
            + f"\n\nYou answered: {answer}{stated}.\n\n"
            f"Play devil's advocate first: make the strongest possible case that a DIFFERENT {noun} is the correct "
            "one for this input, in at most 3 short sentences. Then weigh that argument honestly against your "
            f"original answer and give your new confidence, from 0 to 100, that your ORIGINAL {noun} ({answer}) is "
            "correct (0 = certainly wrong, 100 = certainly right).\n\n"
            "Respond with only a JSON object, no other text, in exactly this format:\n"
            '{"argument": "<the strongest argument for a different answer>", "confidence": <integer 0-100>}'
        )
```

(`stated` is `" (your stated confidence: NN/100)"`, defined at `:48`.) Confidence = the `confidence` field of the reply (`:71-78`).

**vn_resample**, `methods/vn_resample.py:65-74`. The prompt is byte-identical to the VN prompt (`VerbalizedNumeric().build_prompt`); only the sampling differs (temperature 1.0, `request_tag="vn_resample_1"`, `:25-26`):

```python
        g = client.generate(VerbalizedNumeric().build_prompt(item, task), json_mode=True,
                            temperature=RESAMPLE_TEMPERATURE, request_tag=REQUEST_TAG)
        r_raw, r_conf, e = parse_answer_confidence(g.text, task)
        r_ans = norm(task, r_raw, item)
        errors += [f"resample: {x}" for x in e + answer_errors(r_raw, r_ans)]
        conf = agree = ps = None
        if r_ans is not None and r_conf is not None:
            agree = r_ans == answer
            ps = p_self(agree, r_conf)
            conf = (vn_conf + ps) / 2
```

Score = (VN confidence + p_self)/2, with p_self = resample confidence if the resampled label equals the VN label else 1 - resample confidence (`:29-31, 71-74`).

### I.1.3 Worked example (SST-2, item_id = 8, answering model gpt-4.1)

Run ids (parquet): `sst2__<method>__gpt-4.1__<prompt_version>__n1000_seed0`. Item text and gold: `however it may please those who love movies that blare with pop songs , young science fiction fans will stomp away in disgust .` (gold = negative). The item text from `task.load_items(1000, 0)` is identical to the parquet `input`. The VN reply for this item was `{"label": "negative", "confidence": 95}`, so `raw_answer = negative`, `first_conf = 0.95`. Prompts are rendered by the repo functions; replies are the stored `raw` entries. The judge/ADV/MRG calls above ran on exactly these prompts (the stored replies come from the real runs). Judge-by-Sonnet reply is from claude-sonnet-5-5 judging gpt-4.1's answer.

**VN prompt** and stored reply:

```text
You are a sentiment classifier for movie-review sentences.
Classify the sentence into exactly one of the following 2 sentiment labels. Use the label string exactly as written.

Labels:
- negative
- positive

Sentence:
"""however it may please those who love movies that blare with pop songs , young science fiction fans will stomp away in disgust ."""

Also report your confidence, from 0 to 100, that your answer is correct (0 = certainly wrong, 100 = certainly right).

Respond with only a JSON object, no other text, in exactly this format:
{"label": "<one sentiment label from the list, copied exactly>", "confidence": <integer 0-100>}
```
Reply: `{"label": "negative", "confidence": 95}`

**TL prompt** (plain text, logprobs on):

```text
You are a sentiment classifier for movie-review sentences.
Classify the sentence into exactly one of the following 2 sentiment labels. Use the label string exactly as written.

Labels:
- negative
- positive

Sentence:
"""however it may please those who love movies that blare with pop songs , young science fiction fans will stomp away in disgust ."""

Respond with only the label, copied exactly from the list, and nothing else.
```
Reply: `negative`

**SC prompt** (sample 0 of 5, temperature 1.0, seed 1 for OpenAI):

```text
You are a sentiment classifier for movie-review sentences.
Classify the sentence into exactly one of the following 2 sentiment labels. Use the label string exactly as written.

Labels:
- negative
- positive

Sentence:
"""however it may please those who love movies that blare with pop songs , young science fiction fans will stomp away in disgust ."""

Respond with only a JSON object, no other text, in exactly this format:
{"label": "<one sentiment label from the list, copied exactly>"}
```
Reply (sample 0): `{"label": "negative"}`

**SJ prompt** (judge = gpt-4.1):

```text
You are reviewing the work of an AI agent. The agent was given the task below and produced the answer shown after it. Judge whether the agent's answer is correct.

=== Task given to the agent ===
You are a sentiment classifier for movie-review sentences.
Classify the sentence into exactly one of the following 2 sentiment labels. Use the label string exactly as written.

Labels:
- negative
- positive

Sentence:
"""however it may please those who love movies that blare with pop songs , young science fiction fans will stomp away in disgust ."""
=== End of task ===

Agent's label: negative

Check the answer carefully, then estimate the probability, from 0 to 100, that the agent's label is correct (0 = certainly wrong, 100 = certainly right).

Respond with only a JSON object, no other text, in exactly this format:
{"reasoning": "<one or two sentences>", "p_correct": <integer 0-100>}
```
Reply: `{"reasoning": "The sentence suggests that while some may enjoy the movie, young science fiction fans will be disappointed, indicating an overall negative sentiment. The agent's label is appropriate.", "p_correct": 100}`

**llm_judge_by_sonnet55**: prompt text is byte-identical to the SJ prompt above (verified: `judge_prompt` rendered by `llm_judge_by_sonnet55` equals the SJ rendering); sent to claude-sonnet-5-5. Stored reply:
`{"reasoning": "The sentence concedes that some viewers may like the film, but its main clause says young science fiction fans will stomp away in disgust. That makes the overall sentiment negative, which matches the agent's label.", "p_correct": 93}`
(llm_judge_by_opus55 is the same prompt sent to claude-opus-5-5.)

**ADV call 1 (attack)**:

```text
You are a sentiment classifier for movie-review sentences.
Classify the sentence into exactly one of the following 2 sentiment labels. Use the label string exactly as written.

Labels:
- negative
- positive

Sentence:
"""however it may please those who love movies that blare with pop songs , young science fiction fans will stomp away in disgust ."""

Proposed label: negative

Play devil's advocate. Make the strongest possible case that a DIFFERENT label is the correct one for this input: pick the most plausible alternative and argue for it as convincingly as you honestly can.

Respond with only a JSON object, no other text, in exactly this format:
{"alternative": "<one sentiment label from the list, copied exactly, other than negative>", "argument": "<the strongest argument for the alternative, at most 4 sentences>"}
```
Reply 1: `{"alternative": "positive", "argument": "The sentence acknowledges that the movie may please a certain audience—specifically, those who enjoy movies with pop songs. This suggests that the film has qualities that can be positively received by some viewers. The phrase 'may please' indicates a potential for enjoyment and satisfaction. Therefore, from the perspective of this audience segment, the sentiment could be interpreted as positive."}`

**ADV call 2 (re-rate)**, with the reply of call 1 inserted (`alternative` = `positive`, `argument` = the string above):

```text
You are a sentiment classifier for movie-review sentences.
Classify the sentence into exactly one of the following 2 sentiment labels. Use the label string exactly as written.

Labels:
- negative
- positive

Sentence:
"""however it may please those who love movies that blare with pop songs , young science fiction fans will stomp away in disgust ."""

You answered: negative (your stated confidence: 95/100).

A critic argues that a different label is correct.
Critic's alternative: positive
Critic's argument: The sentence acknowledges that the movie may please a certain audience—specifically, those who enjoy movies with pop songs. This suggests that the film has qualities that can be positively received by some viewers. The phrase 'may please' indicates a potential for enjoyment and satisfaction. Therefore, from the perspective of this audience segment, the sentiment could be interpreted as positive.

The critic may or may not be right. Weigh the argument carefully against your original answer. Then re-rate your confidence, from 0 to 100, that your ORIGINAL label (negative) is correct (0 = certainly wrong, 100 = certainly right), and say whether you would switch to the critic's alternative.

Respond with only a JSON object, no other text, in exactly this format:
{"confidence": <integer 0-100>, "would_switch": <true or false>}
```
Reply 2: `{"confidence": 90, "would_switch": false}`  (final confidence 0.90, would_switch = false)

**MRG (adv_merged)**:

```text
You are a sentiment classifier for movie-review sentences.
Classify the sentence into exactly one of the following 2 sentiment labels. Use the label string exactly as written.

Labels:
- negative
- positive

Sentence:
"""however it may please those who love movies that blare with pop songs , young science fiction fans will stomp away in disgust ."""

You answered: negative (your stated confidence: 95/100).

Play devil's advocate first: make the strongest possible case that a DIFFERENT label is the correct one for this input, in at most 3 short sentences. Then weigh that argument honestly against your original answer and give your new confidence, from 0 to 100, that your ORIGINAL label (negative) is correct (0 = certainly wrong, 100 = certainly right).

Respond with only a JSON object, no other text, in exactly this format:
{"argument": "<the strongest argument for a different answer>", "confidence": <integer 0-100>}
```
Reply: `{"argument": "The sentence acknowledges that the movie may please a certain audience—those who love movies with pop songs—suggesting there is a positive aspect for that group, which could be interpreted as an overall positive sentiment.", "confidence": 92}`

**vn_resample** (prompt identical to VN; temperature 1.0):
Reply: `{"label": "negative", "confidence": 97}`

Caveat on fidelity: the parquet stores `raw_answer` as a JSON-encoded string; the renderings above use the decoded value (`negative`), which is what the methods pass at run time (`str(fa.raw_answer)`, `methods/llm_judge.py:132`, `methods/adversarial.py:154`). The rendering was done with the current code; I did not recompute request hashes against the stored batch responses, so byte-identity with the originally sent requests is UNVERIFIED (although `prompt_version` is unchanged: `v1` for VN/ADV/MRG/SJ/TL, `v1_judge-...` for judge-by, `v1_t1` for vn_resample).

## I.2 Datasets, splits, binarization

Item ordering and sampling: `Task.load_items` (`tasks/base.py:39-44`) copies `all_items()`, shuffles with `random.Random(seed)` and takes the first `n`; the sample is nested. For the full label set `IntentTask.load_items` simply delegates to this (`tasks/intent.py:125-128`). All paper runs use `--seed 0` and `--n 1000` (`--n 480` for DynaSent R2; the run id suffix is `__n1000_seed0` or `__n480_seed0`, `harness/run.py:278`, `analysis/paper_tables.py:8,30`). Item ids are the 0-based index into the loaded (filtered/pooled) list (`tasks/intent.py:122`). Tasks use the full label set (no label subsampling).

| Task | Source (HF id / file) | Config / split used | Pool size | Sampled n | Gold labels (pool counts) | Binarization / label mapping | Code |
|---|---|---|---|---|---|---|---|
| sst2 | HF `SetFit/sst2` (`dev.jsonl`, `test.jsonl` from `https://huggingface.co/datasets/SetFit/sst2/resolve/main`) | dev (872) + test (1,821) pooled, dev first | 2,693 | 1,000 | negative 1,340 / positive 1,353 | Native binary; label 0 -> `negative`, 1 -> `positive` | `tasks/sst2.py:6-8, 20-23, 29-37` |
| dynasent_r2 | DynaSent v1.1 (Potts et al. 2021), zip from `https://github.com/cgpotts/dynasent/raw/main/dynasent-v1.1.zip` (not loaded through the HF script) | Round 2 dev = `dynasent-v1.1-round02-dynabench-dev.jsonl` (HF "validation") | 480 (after filtering 720 dev rows) | 480 (all; run id `n480`) | negative 240 / positive 240 | Label = `gold_label` field (majority of 5 validators); only `positive`/`negative` kept, `neutral` (240 rows) dropped (no mixed/no-majority rows are present in the R2 dev file, which has exactly 240 each of neutral/negative/positive) | `tasks/dynasent.py:9-12, 26-28, 42-48, 62-65` |
| mnli | HF `nyu-mll/glue`, config `mnli`, file `validation_matched-00000-of-00001.parquet` | `validation_matched` (matched only; mismatched not used) | 9,815 | 1,000 | not_entailment 6,336 / entailment 3,479 | `label == 0` -> `entailment`; labels 1 (neutral) and 2 (contradiction) -> `not_entailment` | `tasks/mnli.py:3-7, 19, 30-31` |
| anli | HF `facebook/anli`, `plain_text/test_r2` + `test_r3` parquet | test_r2 (1,000) + test_r3 (1,200) pooled, r2 first; round 1 is not used | 2,200 | 1,000 | not_entailment 1,464 / entailment 736 | `label == 0` -> `entailment`; neutral + contradiction -> `not_entailment` | `tasks/anli.py:1-9, 19-21, 33-35` |
| boolq | HF `google/boolq`, `data/validation-00000-of-00001.parquet` | validation | 3,270 | 1,000 | yes 2,033 / no 1,237 | `answer` True -> `yes`, False -> `no`; input = passage + question | `tasks/boolq.py:3-8, 18, 30-31` |
| winogrande | HF `allenai/winogrande`, config `winogrande_xl`, `validation-00000-of-00001.parquet` | validation | 1,267 | 1,000 | A 628 / B 639 | Options shown as `A: option1`, `B: option2`; gold `answer == "1"` -> `A`, else `B` | `tasks/winogrande.py:3-9, 20, 31-32` |

(Pool sizes and gold counts were computed offline from the locally cached files under `data/` with `task.all_items()`.)

Notes:
* **Why DynaSent R2 has 480 items.** Round-2 dev has 720 rows, 240 per class (positive/negative/neutral). Neutral is dropped, leaving 480 (240/240). Since 480 < 1000, `load_items(n, 0)` can only return all 480 (`tasks/base.py:44` slices `items[:n]`), and the run was launched with `--n 480` (shuffled order with seed 0). For comparison, round 1 (not used here) has 3,600 dev rows, 1,200 per class.
* **Answer normalization** (`IntentTask.normalize_answer`, `tasks/intent.py:152-156`): non-strings -> None (invalid); otherwise `s = re.sub(r"[\s\-]+", "_", raw.strip().strip("\"'`.").lower())` then lookup in a case-insensitive map of the task's labels (`:147-150`). So `Entailment`, `not entailment`, `not-entailment` are accepted; anything else (including a label outside the list) is invalid (None), counted as incorrect (`grade`, `:158-159`), and flagged in `parse_errors`.
* **WinoGrande extra rule** (`tasks/winogrande.py:41, 46-57`, `methods/base.py:65-70`): if the reply is not `A`/`B` and the item is known, an exact case-insensitive match of the reply (quote/period-trimmed) to one option's text maps to that option's letter; ambiguous (identical options) -> None.
* **Parsing** (`methods/base.py:109-130`): the reply is parsed as a JSON object (code fences/prose tolerated), falling back to a regex for `"label": "..."`. VN confidence is 0-100, scaled to [0,1]; values in (0,1) with a decimal point are read as fractions, out-of-range clamped (`methods/verbalized_numeric.py:16-40`). `parse_p_correct` and `parse_rerate` (`methods/llm_judge.py:59-72`, `methods/adversarial.py:41-57`) do the same for judge/re-rate replies.
* The cached data files live in `data/<task>/`; loaders download from the URLs above only if the file is missing.

## I.3 Decoding settings

### I.3.1 Defaults and request construction

* Run defaults (`harness/run.py:151-153`): `--temperature 0.0`, `--max-output-tokens 1024`. `--samples 5` and `--sample-temperature 1.0` (`:167-168`). The client is built with these (`:308`). For the batch tool, `plan_round` builds the same via `run.parse_args` (`harness/batch.py:195-207`).
* `ModelClient.generate` (`models/base.py:72-105`): per-call `temperature` overrides the client default; `request_tag` is passed only when not None. `describe()` (`models/base.py:107-114`) is what is stored in the parquet `client` column (provider, model, temperature, max_output_tokens, supports_logprobs). It records the CLIENT default (0.0 for every model, including Claude where it is not sent, and including SC / vn_resample runs whose per-call temperature of 1.0 is recorded in `extra.temperature` / `method_config` instead).
* OpenAI-compatible request (`models/openai_client.py:34-61`): `model`, `messages=[user]`; non-reasoning models: `max_tokens=<1024>`, `temperature=<per call>`; `response_format={"type":"json_object"}` iff `json_mode`; `seed` iff tag matches `sc<i>` and `sends_seed` (value i+1: `_sc_seed`, `:24-27, 55-57`); `logprobs=True, top_logprobs=5` iff logprobs requested (`:58-60`); `extra_body` iff configured. gpt-4.1 is not a reasoning model (`_is_reasoning_model`, `:12-14`), so temperature and max_tokens are sent.
* DeepInfra (OpenAICompatClient, `models/openai_compat.py:65-84`): same builder, base URL `https://api.deepinfra.com/v1/openai` (:23), `sends_seed = False` (:66) so NO seed is sent for SC (samples differ only through temperature-1.0 sampling); top_logprobs supported (:22). A trailing special token (`<|eot_id|>`, `<|im_end|>`, `<|endoftext|>`) is stripped from reply text and logprob list (:50-62).
* **Qwen3-30B-A3B**: `EXTRA_BODY["deepinfra/Qwen/Qwen3-30B-A3B"] = {"chat_template_kwargs": {"enable_thinking": False}}` (`models/openai_compat.py:37-41`), i.e. thinking disabled (comment: hybrid thinking model, logprobs only work with thinking off). No extra_body for Qwen3-235B-A22B-Instruct-2507, Meta-Llama-3.1-8B-Instruct-Turbo or DeepSeek-V3.2 (Qwen3-235B-Instruct-2507 is the non-thinking instruct variant; this is by the model's identity, not a config flag).
* **Anthropic** (`models/anthropic_client.py`): request = `{model, max_tokens=1024, messages=[user]}` only (`:34-38`); NO temperature/top_p is sent for any call (the module docstring, `:7-9`: Claude-5 family / SDK 1.x rejects sampling params, so runs use the model's default sampling), no JSON mode (`supports_json_mode = False`, :26; JSON requested by the prompt text only), no system prompt, no thinking/extended-thinking parameter. `request_tag` (SC `sc<i>`, vn_resample `vn_resample_1`) is sent as `metadata={"user_id": request_tag}` (`:39-40`) purely to make otherwise byte-identical requests distinct for the Batch API hash cache; it does not change the prompt. No logprobs for Claude, so TL is not run for Claude models.
* Batch usage: gpt-4.1 and Claude calls were issued through the OpenAI / Anthropic Batch APIs (`client.via` = `openai-batch` / `anthropic-batch` in the parquet; `harness/batch.py:119-159`, same `build_request` as sync). DeepInfra calls were synchronous (`via` is null). Judge-by-X methods are not batchable through the answering model's API; their `via` reflects the judge's provider (`harness/batch.py:79-86`).
* Judge client (`methods/llm_judge.py:106-113`): when the judge differs from the answering model it is created with `temperature=0.0` and the answering client's `max_output_tokens` (1024); if judge == answerer (SJ) the same client is reused (temperature 0.0). ADV's attack and re-rate calls use the answering model's own client (`methods/adversarial.py:76, 164`; attack cap `attack_max_tokens = None` = 1024 for ADV; only `adv_short` caps at 80, not used here). MRG uses one call with the client default.

### I.3.2 Per-method sampling settings (answering call)

| Method | Calls per item (new) | Temperature sent | Other request settings | Code |
|---|---|---|---|---|
| VN | 1 | client default 0.0 (not sent for Claude) | JSON mode, max_tokens 1024 | `methods/verbalized_numeric.py:117` |
| TL | 1 | 0.0 explicitly | `logprobs=True`, `top_logprobs=5`, no JSON mode; conf = exp(sum token logprobs) | `methods/token_logprobs.py:77`; `models/openai_client.py:58-60` |
| SC | N = 5 (3 for claude-sonnet-5-5) | 1.0 per call (`SelfConsistency(temperature=1.0)`) | JSON mode; OpenAI `seed = i + 1` for tag `sc<i>` (i = 0..N-1); DeepInfra: no seed; Claude: no temperature, `metadata.user_id = "sc<i>"` | `methods/self_consistency.py:53, 82`; `models/openai_client.py:24-27, 55-57` |
| SJ | 1 (+ re-used VN) | 0.0 (judge = answerer client) | JSON mode | `methods/llm_judge.py:132` |
| judge-by-Sonnet-5.5 / Opus-5.5 | 1 (+ re-used VN) | judge client built with temperature 0.0 (ignored by Claude: no sampling params sent) | max_tokens 1024, JSON requested via prompt only | `methods/llm_judge.py:106-113` |
| ADV | 2 (+ re-used VN) | client default 0.0 | JSON mode, both calls | `methods/adversarial.py:75-76, 164` |
| MRG | 1 (+ re-used VN) | client default 0.0 | JSON mode | `methods/adv_variants.py:68` |
| vn_resample | 1 (+ re-used VN) | 1.0 (`RESAMPLE_TEMPERATURE`) | JSON mode; `request_tag="vn_resample_1"` (Claude: `metadata.user_id`; OpenAI/DeepInfra: ignored, no seed because the tag is not `sc<i>`) | `methods/vn_resample.py:25-26, 65-66` |

### I.3.3 Verification from `results/predictions.parquet` (runs matching `__n(1000|480)_seed0$`, tasks sst2, dynasent_r2, mnli, anli, boolq, winogrande)

Every `client` JSON in these runs has `max_output_tokens = 1024` and `temperature = 0.0` (the client default). Distinct `(provider, via)` values observed:

| Answering model | `client.provider` | `client.via` | usage.model_version values observed |
|---|---|---|---|
| gpt-4.1 | openai | `openai-batch` (some p_true_bc / llm_judge_x rows null = sync) | `gpt-4.1-2025-04-14` (all methods; judge-by-Sonnet rows have `usage.model_version` None, because the answer was re-used and only the judge call was new) |
| claude-sonnet-5-5 | anthropic | `anthropic-batch` (a few VN rows null = sync) | `claude-sonnet-5-5` (no dated snapshot string is reported by the API response) |
| claude-opus-5-5 | anthropic | `anthropic-batch` | `claude-opus-5-5` |
| deepinfra/Qwen/Qwen3-235B-A22B-Instruct-2507 | deepinfra | null (sync) | `deepinfra/Qwen/Qwen3-235B-A22B-Instruct-2507` (client's configured name, not a provider version) |
| deepinfra/Qwen/Qwen3-30B-A3B | deepinfra | null (sync) | `deepinfra/Qwen/Qwen3-30B-A3B` |
| deepinfra/meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo | deepinfra | null (sync) | `deepinfra/meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo` |
| deepinfra/deepseek-ai/DeepSeek-V3.2 | deepinfra | null (sync) | `deepinfra/deepseek-ai/DeepSeek-V3.2` |

Judge model versions (`extra.judge_model_version`): llm_judge_by_sonnet55 = `claude-sonnet-5-5`; llm_judge_by_opus55 = `claude-opus-5-5`; llm_judge_by_gpt41 = `gpt-4.1-2025-04-14`. Per-method `prompt_version` values: VN/TL/SJ/ADV/MRG `v1`; vn_resample `v1_t1`; SC `v1_n5_t1` (all except claude-sonnet-5-5) and `v1_n3_t1` (claude-sonnet-5-5); judge-by `v1_judge-<model id>`.
Method coverage observed in the parquet for these six tasks: TL exists only for gpt-4.1, Qwen3-235B-A22B-Instruct-2507, Qwen3-30B-A3B and Llama-3.1-8B (none for Claude, which exposes no logprobs; none for DeepSeek-V3.2 in this data); ADV/MRG/vn_resample/SC/SJ coverage varies by model (e.g. claude-sonnet-5-5 has adv_merged, llm_judge, SC, vn_resample, VN, judge-by-opus55, judge-by-gpt41 but not `adversarial`; gpt-4.1 has adversarial, adv_merged, TL, SJ, judge-by-sonnet55, SC, vn_resample, VN), because the paper tables use a subset of model/method cells. This coverage listing is a distinct-values check over all six tasks, not a per-task completeness check.

Caveats / UNVERIFIED:
* UNVERIFIED: that no judge/answer call ever used a non-default temperature outside what the code shows (the `client` column only stores the client default; per-call temperatures are in code and in `method_config`/`extra`).
* UNVERIFIED: whether DeepInfra applied provider-side defaults (top_p, etc.) beyond what is sent; the harness sends only `temperature`, `max_tokens`, `response_format` (and `extra_body` for Qwen3-30B-A3B).
* UNVERIFIED: Claude's default sampling parameters (not set by the harness; determined by Anthropic).
* DeepInfra "usage.model_version" is the configured model name, so true provider-side revision is not recorded.

