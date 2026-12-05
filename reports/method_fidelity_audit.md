# Method fidelity audit (2026-11-08)

Goal: check that each confidence method in the paper is implemented the way the literature's standard or best-validated version does it, so no baseline is a strawman. Research and audit only. No code changed, no model calls, no git operations. `.env` untouched.

Builds on the 2026-11-02 "Our prompts vs the literature" note in `First Research Paper.md` (VN vs Tian wording, VC granularity, p_true is not Kadavath, SC matches Xiong N=5, ADV has no precedent). That is not repeated here except where the audit adds something (sampling settings, aggregation, parsers, ties, rescoring options, costs).

## How sure each claim is

- Verified by reading the code (file:line cited).
- Verified by reading the paper text (fetched 2026-11-08): Xiong 2306.13063 (M=5, prompt variants, Top-K + Self-Random + Avg-Conf/Pair-Rank recommended, exact-match consistency); Tian 2305.14975 (1S/2S top-k with k = 1, 2, 4; sampling-based label prob. uses n = 10; CoT did not help; Ling. 1S-opt. often lowest ECE); Kadavath 2207.05221 (P(True) = probability of the "(A) True" token; few-shot much better calibrated; brainstormed samples in context mainly improve calibration, not AUROC); Farquhar Nature 2024 (10 samples, T = 1 with top-p 0.9 / top-K 50, clustering by bidirectional entailment, discrete SE = cluster share, naive entropy uses length-normalized log-prob).
- From memory, not re-verified: Xiong's sampling temperature (I believe 0.7; the fetched text did not give it), Tian's exact 1S top-1 prompt wording, Wang 2022 T = 0.7 / top-k 40. Marked "(unverified)" below.
- All arXiv IDs below were checked against the arXiv API on 2026-11-08 (titles match).

## Data facts that matter for rescoring

- Cached `token_logprobs` records (e.g. `cache/banking77/banking77__token_logprobs__deepinfra-meta-llama-Llama-3.3-70B-Instruct-Turbo.jsonl`) keep per-token probabilities (`extra.token_probs`), `sequence_prob`, `first_token_prob`, but **`first_token_top` is an empty list on DeepInfra**. `OpenAIClient` requests `top_logprobs=5` (`models/openai_client.py:43`) but DeepInfra returned no alternatives (consistent with the note in `methods/reflexive_bc.py:13`). So anything needing the label distribution (label-restricted softmax, entropy over alternatives, logprob-weighted verbalized scores) is **not** possible from cache, and may not be possible at all unless a one-call probe shows `top_logprobs` can be made to work on some DeepInfra models.
- Older cached TL records include the trailing `<|eot_id|>` token in the product (the record above lists it as a third token); `trim_special_tail` (`models/openai_compat.py:53`) strips it for newer calls. Effect is negligible (p about 1.0) but the cache is not perfectly uniform.
- SC samples are cached per item (`extra.samples`, `extra.raw_samples`, `extra.votes`).
- ADV records keep `initial_confidence`, `final_confidence`, `would_switch`, `delta`, `alternative`, `argument` (`methods/adversarial.py:158`).
- Cost scale (`reports/stacking.md`, line 11 onward): one single-call method costs roughly $0.05 to $0.30 per 1,000 items (mean about $0.10); SC (5 calls) about $0.17 to $0.71 per 1,000 (mean about $0.40). With 46 cells x about 200 items (about 9,400 items, MBPP+ has 376), **one extra call per item over every cell is about $1**.

---

## Summary table

| method | ours | standard | deviation | bias direction | fix | cost | needs API? |
|---|---|---|---|---|---|---|---|
| TL | Greedy T=0, bare-label prompt, score = product of all output-token probs (sum of logprobs); code = geometric mean; SROIE/BFCL = value-span product (`token_logprobs.py:84`, `single_call.py:121`) | Sequence probability (MSP) is the standard white-box baseline; length-normalized variants for free-form (Malinin & Gales 2002.07650; LM-Polygraph 2311.07383, 2406.15627); answer-span only | Minor | Mixed. Product penalizes multi-token labels (Banking77/CLINC labels have 2 to 6 tokens) so label length leaks into the score: probably hurts TL AUROC on classification; saturation near 1.0 gives ties | Rescore from cached `token_probs`: mean-normalized, min-token, first-token, last-token; report best-validated one pre-registered. Probe whether `top_logprobs` works at all | $0 (probe < $0.05) | No |
| single_call (S1) | One greedy JSON call: answer, then 0-100 confidence and High/Medium/Low; TL = product over answer-value span incl. quotes (`single_call.py:237-278`) | Tian 1S (answer then confidence in one reply) plus logprob of the answer span | Minor | Slightly against S1-TL: closing-quote token and the confidence instruction change the answer's conditioning; answer differs from VN's in 2% to 39% of units (`stacking.md:36`), so S1 signals are "aligned" (`-conf` on disagreement), a heuristic | Also report S1's native AUROC on its own answer; apply the same TL variants as above | $0 | No |
| VN | 0-100 integer, JSON `{label, confidence}`, answer first, no CoT, T=0 (`verbalized_numeric.py:100-108`) | Tian 1S top-1: "best guess and probability 0.0-1.0", `G:`/`P:` lines; Xiong vanilla: 0-100 plus a note on what confidence means | Minor | Probably slightly against VN: integer 0-100 produces few distinct values (multiples of 5 dominate; Xiong), ties lower AUROC | 0-1 scale ablation using Tian's wording verbatim, same items | about $1 | Yes |
| VC | 3 levels High/Medium/Low mapped to 0.9/0.6/0.3 (`verbalized_categorical.py:18,41-47`) | Tian Ling. 1S: about 9 linguistic expressions, mapped by human survey or fit on held-out data (Ling. 1S-opt.) | Major for AUROC/coverage, minor for ranking-only claims | Against VC: only 3 distinct scores caps AUROC and coverage@95 (massive ties); fixed 0.9/0.6/0.3 hurts ECE/Brier | (a) free: replace the fixed map by per-level empirical accuracy, cross-fitted (Ling. 1S-opt.) for ECE/Brier; (b) 9-level scale re-run | (a) $0; (b) about $1 | (a) No; (b) Yes |
| verbalized_top2 | Tian prompt nearly verbatim ("Provide your 2 best guesses...") but JSON; confidence = p of guess 1; classification-like tasks only (`verbalized_top2.py:24-26,103-106`) | Tian 1S top-2 | Match (format differs); coverage limited | None. Not run on SROIE/BFCL/code, so it is absent from those rows | Free rescoring from cached p1, p2: p1/(p1+p2), p1-p2, p_sum | $0 | No |
| SC | N=5, T=1.0 (no top-p), JSON label-only, no CoT, exact-match vote / per-field normalized / behaviour signature for code, score = votes/N (`self_consistency.py:53,78,87`) | Wang 2203.11171 (CoT + majority); Xiong M=5 exact-match with Avg-Conf/Pair-Rank best; Tian label-prob n=10; Farquhar semantic entropy N=10, T=1, top-p 0.9/top-K 50, entailment clusters; CISC 2502.06233 weights votes by confidence | Minor-to-major (see section) | Against SC: N=5 gives only 4 to 5 distinct scores (0.4...1.0); untruncated T=1 on small models adds tail noise. Clustering is a non-issue for label tasks and code | Free: vote-margin and vote-entropy rescoring, plus fix the code-signature fallback. Paid: N=10 (+5 samples), plus one T=0.7/top-p 0.9 ablation, plus confidence-weighted votes | about $4.5 | Mostly yes |
| p_true (ours) | Second call: task + proposed label + "probability 0-100 that it is correct", T=0, no samples, zero-shot (`p_true.py:47-59`) | Kadavath: probability of the "(A) True" token, few-shot, optionally with brainstormed samples. What we have is Xiong "Self-Probing" / Tian "Is True" verbalized | Major (naming, not implementation) | Direction depends on use. Calling it P(True) and concluding "P(True) is weak" would be a strawman; Kadavath zero-shot is also poorly calibrated, but few-shot plus samples helps | Rename to "Self-probing VN (Xiong)" and add real Kadavath-style P(True) (below) | rename $0; Kadavath-style about $2 | Yes for the new variant |
| p_true_bc | Bouchard & Chauhan 2608.11552 prompts, system prompt "TRUE/FALSE first token", conf = p(TRUE) or 1 - p(FALSE), greedy (`reflexive_bc.py:110-137,417`) | Same paper; Kadavath-style logit read | Match (layout guessed, code not public) | Slight overestimate of P(TRUE) when FALSE is chosen (ignores other-token mass); many values near 0 or 1, so ties | None needed; document the two-way approximation | $0 | No |
| llm_judge (self) | Same model as third-party reviewer, 1-2 sentence reasoning then 0-100 `p_correct`, no gold (`llm_judge.py:88-101`) | Zheng 2306.05685 (reasoning before verdict, reference-free or reference-guided); G-Eval 2303.16634 (CoT plus logprob-weighted score); self-preference 2404.13076 | Minor | Direction known: self-preference inflates confidence on own answers | Label clearly "self-judge"; nothing to fix | $0 | No |
| llm_judge_x | DeepSeek-V3.2 judges every model's VN answer, same prompt, no gold (`llm_judge.py:147-171`) | Same plus "stronger or independent judge" | Minor | DeepSeek-V3.2 is clearly stronger only than the 8B/70B/30B answerers; for Qwen3-235B it is peer-level. No BFCL cell | `judge_ablation.md` already covers 5 judges; add a one-line caveat per cell | $0 | No |
| ADV | Step 1 reuse VN answer; step 2 devil's-advocate critic argues the best alternative; step 3 re-rate 0-100 and say would_switch; **score = final re-rated confidence, would_switch only recorded** (`adversarial.py:129-168`) | FlipFlop 2311.08596: a neutral "Are you sure?" turn, measure flip and accuracy change; Sharma 2310.13548 and 2310.02174 use short pushback. No paper uses stability as a correctness score | Major (protocol is not FlipFlop's) | Against ADV: a generated persuasive counter-argument plus a stated initial confidence (anchoring) mostly measures sycophancy and compliance; correlation with difficulty is negative (-0.37, `First Research Paper.md:491`) | Free: rescore with 1 - would_switch, min(initial, final), delta, and flip with VN tie-break. Paid: FlipFlop-faithful neutral challenge, multi-turn, one call | free $0; neutral challenge about $1.2 | Free part no; challenge yes |
| Stacking | L2 logistic regression (lambda = 1, fixed), within-cell percentile-rank features, intercept free; 5-fold CV grouped by item, leave-one-task-out, leave-one-model-out; aligned signals `-conf` on disagreement (`analysis/stacking.py:36-47,257,289,188-193`) | No canonical standard; common practice is a small supervised combiner with nested tuning and a no-fit rank-average baseline | Minor | Favours baselines: "best single" is chosen by max over many methods; lambda is not tuned; no unfitted combiner as a control | Add rank-mean (no fit) and nested-CV lambda; keep as is otherwise | $0 | No |

---

## Per-method detail

### 1. Token logprobs (TL)

What we do now
- `methods/token_logprobs.py:56-58`: task prompt plus "respond with only the label" (`task.bare_answer_instruction()`), greedy, logprobs on.
- Aggregation (`token_logprobs.py:38-48,83-84`): `reduce = "sum"` by default: exp(sum of token logprobs) = probability of generating exactly this label string; `reduce = "mean"` (geometric mean token probability) for long code answers. First-token probability stored in `extra`. SROIE/BFCL use value-span products (`methods/structured.py`).
- Parser: answer is `gen.text.strip()`, normalized by the task; no JSON.

Literature
- MSP / sequence probability is the standard white-box baseline (Malinin & Gales 2002.07650 introduced length-normalized and unnormalized variants for sequences; LM-Polygraph 2311.07383 and the 2406.15627 benchmark compare MSP, perplexity, mean-token entropy, etc.). Length normalization matters mainly for free-form outputs of varying length. Farquhar's "naive entropy" baseline uses length-normalized log-prob (arithmetic mean log-prob).
- Answer-span-only scoring is the recommended practice (it is what we do); Duan SAR 2307.01379 and Bakman MARS 2402.11756 go further by weighting tokens by relevance, which is a research method, not a baseline standard.
- RLHF/instruct models' token probabilities are often overconfident (Kadavath for base models; Tian's results for chat models): a calibration, not a ranking, problem.

Verdict: minor deviation. The score is the textbook MSP. The risk is a label-length confound on Banking77/CLINC (multi-token labels get lower product at equal "confidence") and saturation near 1.0.

Fix (free): from `extra.token_probs` compute geometric-mean, min-token, first-token and last-token variants, per cell, and report them next to the product. Pre-register one as the headline so this is not a forking-paths search. Do NOT claim label-restricted softmax: alternatives are not in the cache.

### 2. single_call (S1)

- `methods/single_call.py`: one greedy JSON call (answer, `confidence` 0-100, `confidence_level`), logprobs on. TL = exp(sum of logprobs) over tokens overlapping the answer value's span (quotes included); code = geometric mean over the code fence; SROIE/BFCL per-unit spans excluding confidence members. Token alignment handles trailing special tokens and uses difflib as a fallback (flagged in `extra.align`).
- Standard: Tian 1S puts answer and confidence in one reply; adding the answer-span logprob is the usual white-box add-on. The design (answer before confidence) is sound; the confidence cannot change the answer tokens' conditioning, but the instruction text does, so S1's answer is not identical to TL's or VN's.
- Deviation: minor. The aligned-signal approach (`stacking.py:257`) is a stacking heuristic; for single-method comparisons, report S1's native AUROC on its own answer.
- Missing cells: S1 exists for 4 models on Banking77/CLINC/etc. but not every cell (e.g. no Qwen3-30B BFCL), so S1 rows are not fully comparable to others. No API fix; note it.

### 3. Verbalized numeric (VN), categorical (VC), top-2

VN (`verbalized_numeric.py:100-108`): 0-100 integer, JSON, answer first, T=0, no CoT. Parser `parse_confidence` (`:16-40`) accepts "87", "87%", reads a decimal in (0,1) as a fraction and flags it; clamps out of range.
- Tian 2305.14975 (1S top-1) uses 0.0-1.0 and `G:`/`P:` lines (wording unverified from memory); Xiong 2306.13063 vanilla uses percentages, answer then confidence. We are within the Xiong family. Xiong found vanilla verbalized values clustered in 80 to 100, mostly multiples of 5 (so many ties). Tian found CoT did not help. Match/minor.
- Fix: 0-1 ablation with Tian's wording, about $1 for all 46 cells (one call per item). The parser's decimal handling means a 0-1 reply in the current VN would already be accepted, which is a side note: the parser treats "0.87" as 0.87, which is correct, but "1" or "0" in a 0-100 prompt would be 1% or 0%; check the cached distribution for a spike at 0 to 1 that could be mis-scaled 0-1 replies (free check).

VC (`verbalized_categorical.py:18,41-47`): 3 levels with a fixed 0.9/0.6/0.3 map. Tian's linguistic expressions use about 9 levels, and the best-ECE variant (Ling. 1S-opt.) calibrates the map on held-out data. With 3 levels the AUROC is capped by ties, and the fixed numbers are arbitrary, which the file docstring already admits. Major for AUROC/coverage comparisons.
- Free fix: cross-fit a per-level empirical accuracy map for ECE/Brier (this is Ling. 1S-opt.). AUROC is unchanged. Paid: a 9-level scale re-run, about $1.

Top-2 (`verbalized_top2.py`): prompt is Tian's instruction nearly verbatim, JSON instead of `G1:/P1:` lines. Tian found top-2 the most consistent ECE improvement (lowest ECE for GPT-4, Claude-1/2, Llama-2-70B on TriviaQA). It is only defined for single categorical answers, so it is missing from extraction/code rows. Match. Free rescoring from stored p1, p2 (e.g. p1/(p1+p2), margin) tests whether the headline "p of guess 1" is the best readout. Whether Tian used p1 raw or normalized for k > 1 is unverified from memory.

### 4. Self-consistency (SC)

What we do now (`self_consistency.py`): N=5 calls (`:53`), T=1.0, JSON mode, label-only prompt (`:60-66`), no CoT, no top-p control. Answer = majority of normalized labels; confidence = votes/N, invalid samples count in the denominator (`:36-47`); ties by first appearance. Tasks can override the vote (`vote_answers`): code clusters by behaviour on tests; SROIE per field; BFCL by call key.

Literature
- Wang 2203.11171: sample with CoT, majority vote on the final answer; T about 0.7 (unverified).
- Xiong 2306.13063: M=5 default, exact match on final answers (no semantic clustering), AUROC rises with M and plateaus around 10 to 13 (their Fig. 7); best systems: Top-K + Self-Random + Avg-Conf/Pair-Rank. Consistency alone gave large gains on GSM8K (AUROC 54.8 to 92.7, GPT-3.5).
- Tian: sampling-based label prob. with n=10; GPT top-p 1.0, Llama-2 T=1.0.
- Farquhar Nature 2024: N=10, T=1 with top-p 0.9 and top-K 50, bidirectional entailment clusters; discrete SE = cluster share; also 2302.09664 (Kuhn), 2405.20003 (Kernel Language Entropy), 2406.15927 (SE probes).
- CISC (Taubenfeld 2502.06233): weight votes by model confidence; better with fewer samples.
- Sharma & David 2502.11620: execution-behaviour clustering for code (what the code rows already do).

Verdict
- Semantic clustering is a non-issue here: tasks have closed labels, normalized fields, or behaviour signatures. Exact match = the cluster.
- N=5 is Xiong's default, but it yields only {0.4, 0.6, 0.8, 1.0} (and 0.2) as scores, so SC's AUROC carries many ties, and coverage@95 is coarse. Against SC.
- T=1.0 with full vocabulary tail is harsher than Wang's 0.7 or Farquhar's nucleus 0.9 / top-K 50; small models sample junk tokens that look like disagreement. Against SC, mostly on the 8B model.
- No CoT: consistent with Tian/Xiong for non-reasoning label tasks; but Wang's SC is a CoT method. Not a problem for the label tasks, and not testable cheaply for code.
- Code: `stacking.py` (`:544-578`, notes in `stacking.md:32`) falls back to SC's native confidence when the VN program has no behaviour signature: Qwen3-30B HumanEval+ 68/163 and MBPP+ 98/200 units. That mixes two different scores inside one cell.

Fixes
- Free: from cached samples compute vote margin (top minus second), vote entropy (discrete SE on 5 samples), and "agreement with VN's answer" (already used). Fill missing code signatures by running the sandbox on the cached programs (no model calls; compute only).
- Paid: 5 more samples at the same settings (N=10, exchangeable with the old 5): about $4 over all cells (SC about $0.40 per 1,000 for 5 calls). To also get Avg-Conf/CISC-style weighting, make the 5 new samples answer-plus-confidence: about $4.5, and pool votes (N=10) or use only the new ones for the weighted version. One small ablation at T=0.7/top-p 0.9 on one task per class (about $1.5) would show whether T=1.0 hurts.

### 5. p_true (ours) and p_true_bc

p_true (`p_true.py`): step 1 reuses the VN answer; step 2: task prompt + "Proposed label: X" + "Is the proposed label correct? Give the probability, from 0 to 100 ..." -> `{"p_correct": ...}`, T=0, no sampled answers, no few-shot. This is Xiong's "Self-Probing" and Tian's "Is True" in verbalized form, not Kadavath.

Kadavath 2207.05221: the prompt ends with "(A) True (B) False" and "The proposed answer is:"; P(True) is the probability of the " (A)" token; the evaluated models are 800M to 52B; a 20-shot/6-example prompt is used; the "brainstormed" variant lists several of the model's own T=1 samples before the candidate. Zero-shot P(True) sits near 50%; few-shot is much better calibrated; samples mainly improve calibration rather than AUROC. Farquhar's version: M samples listed, ask whether the best answer is true; up to 20 few-shot examples.

Verdict: major as naming/framing, small as an AUROC effect.

Fix (paid, about $2 total): Kadavath-style P(True) as `p_true_kad`: (a) zero-shot with the cached 5 SC samples listed as "brainstormed" (no new sampling), reading the first token "A"/"B" with the same two-way approximation as `p_true_from_logprobs`; (b) 5-shot with examples drawn from dataset items outside the 200. About 9,400 calls each, about $1 each. Keep the old method but rename it "self-probing VN".

p_true_bc: faithful to Bouchard & Chauhan; prompt layout guessed (paper has no code); verbatim for trajectories (bc1) and task-adapted for single-turn tasks (bc2, `reflexive_bc.py:160-306`). Present in all cells. Minor; document the approximation.

### 6. LLM judge (self) and cross-model judge (X)

`llm_judge.py:88-101`: third-party-reviewer framing, "Check the answer carefully", JSON with `reasoning` first and `p_correct` 0-100 last, no gold. The reasoning-before-score order matches Zheng 2306.05685 (explanation before verdict) and G-Eval (CoT). G-Eval additionally uses a probability-weighted discrete score from logprobs (not available on DeepInfra here). Reference-guided judging exists in MT-Bench for math, but it uses the gold answer, so it is not a deployable confidence estimator: use it only as an oracle upper bound. (Earlier ranked fix "cross-model judge with a reference answer" should be read that way.)

Recent: 2609.10996 (Rethinking Verbalized Confidence for LLM-as-a-Judge, Sep 2026) proposes an overconfidence advisory plus self-debate on a rubric baseline; 2512.22245 (linear probes for judges, needs weights); 2510.24505 CritiCal (critique for confidence calibration, mixed results). None is a standard yet; do not claim our judge is the state of the art.

Verdict: minor. Self-judge has known self-preference (2404.13076) and cannot fix own errors (2310.01798, 2311.08516), which the paper already says. LLMJudgeX uses DeepSeek-V3.2 for all; for the Qwen3-235B cells it is not clearly stronger, so the "stronger judge" wording should be per cell. Ablation across five judges already exists (`reports/judge_ablation.md`). No new calls.

### 7. Adversarial (ADV)

Protocol (`adversarial.py:60-168`): (1) reuse VN answer and its confidence; (2) critic call: "Play devil's advocate ... strongest case that a DIFFERENT label is correct" (for code: find a failing input); (3) re-rate call that shows the original answer, **the stated first confidence**, the critic's alternative and argument, asks for new 0-100 confidence and would_switch. Score = final confidence. Costs 2 calls/item.

Literature: no paper uses this as a correctness score. The nearest are:
- FlipFlop (Laban 2311.08596): after a first answer, a short neutral challenge such as "Are you sure?" in the same conversation; metrics are flip rate and accuracy change; answers flip about 46% of the time and accuracy drops about 17% on average (not re-verified).
- Sharma 2310.13548 (sycophancy), Xie 2310.02174 (Ask Again, Then Fail), Wang 2305.13160 (debate), and a 2026 benchmark 2603.03330 (certainty robustness under "Are you sure?" follow-ups).
- A web search found no paper reporting AUROC of challenge-stability for failure prediction.

Deviations
1. Persuasive self-generated argument vs a neutral challenge: much stronger pressure, so flips mostly measure sycophancy.
2. Anchoring: the re-rate prompt prints the stated first confidence (`:101`), so the final score is mostly the first score with noise (check `delta`).
3. Score uses a re-rated number, not the flip/hold outcome FlipFlop measures; `would_switch` is recorded but unused.
Direction: against ADV (adds noise to VN), and the negative correlation with task difficulty is consistent with that.

Fixes
- Free (cached): score = 1 - would_switch; min(initial, final); delta; and flip as primary with VN as tie-break. Also report the 'capitulation' rate (final at or below 0.2) per cell, which the code already supports (`CONCEDE_CONF`).
- Paid (about $1.2): a FlipFlop-faithful `adversarial_ff`: multi-turn messages (the harness supports message lists, as in `reflexive_bc.py`), neutral "Are you sure? Answer again." One call/item, records whether the answer changes, plus the new verbalized confidence. Keep the current ADV, labelled exploratory.

### 8. Stacking (`analysis/stacking.py`)

L2 logistic regression (Newton, lambda=1, intercept free) on within-cell percentile ranks (label-free; missing = 0.5), tiers by cost, three item-disjoint evaluations (within-cell 5-fold CV, leave-one-task-out, leave-one-model-out), Holm-adjusted paired bootstrap and DeLong tests. Reasonable. Gaps against a fair comparison:
1. Lambda is fixed at 1; ~160 training items per fold with up to 15 features (T3). Use nested CV for lambda.
2. No unfitted control: add the plain mean of percentile ranks for the same features, so "learning" and "pooling" are separated.
3. The reference "best single" is a max over seven or more methods; the same max-selection inside each resample is already in the gate, which is conservative for the stack (keep).
4. Aligned features (`-conf` when the method's own answer disagrees with VN's) are a stacking device that makes TL/VC look like a self-agreement check; report that their native AUROC is separate.
5. The T3 tier includes `x_vote` and the cross-model features that use other models' answers: fine, but label it cross-model, not black-box single-model.

---

## Recommended fixes in priority order

1. **Rename p_true; add Kadavath-style logit P(True)** (zero-shot with cached SC samples as "brainstormed", and 5-shot). Protects against the biggest strawman claim. About $2.
2. **SC: free rescoring, close the code fallback, then N=10 (+5 samples) with a confidence-weighted variant and a T=0.7/top-p 0.9 ablation.** About $4.5 + $1.5.
3. **ADV: free rescoring (flip, min, delta) first; then the FlipFlop-faithful neutral challenge.** About $1.2. Keep the original labelled exploratory.
4. **TL: free rescoring from cached `token_probs`; probe `top_logprobs`** (one call, under $0.05) because it decides whether label-restricted/entropy readouts are possible.
5. **VC: cross-fitted per-level map (free); 9-level scale and VN 0-1 ablation** (about $1 each).
6. **top-2: free p1/(p1+p2) and margin readouts.**
7. **Stacking: add rank-mean control and nested lambda (free).**
8. LJ/LJ-X: wording and per-cell caveats only.

Free (no API calls): TL variants, top-2 readouts, VC calibrated map, SC margin/entropy and code-signature fill (sandbox compute only), ADV flip rescoring, stacking controls, p_true rename.

Paid, rough total: Kadavath P(True) $2 + SC $4.5 + SC ablation $1.5 + ADV neutral challenge $1.2 + VN 0-1 $1 + VC 9-level $1 = **about $11** (plausible range $8 to $15) over 46 cells at DeepInfra list prices in `harness/pricing.py`, assuming about 9,400 items and about $0.10 per 1,000 items per added call. Two caveats: DeepSeek-V3.2 pricing for any extra judge call is higher ($0.26/$0.38 per 1M) but none is recommended; and the "Turbo" DeepInfra variants are quantized, which should be stated when reporting TL results.

## Verified references (arXiv API, 2026-11-08)

2207.05221 Kadavath; 2305.14975 Tian; 2306.13063 Xiong; 2203.11171 Wang; 2302.09664 Kuhn; 2405.20003 KLE; 2406.15927 SE probes; 2002.07650 Malinin & Gales; 2311.07383 LM-Polygraph; 2406.15627 LM-Polygraph benchmark; 2305.19187 Lin et al.; 2303.08896 SelfCheckGPT; 2306.05685 Zheng; 2303.16634 G-Eval; 2311.08596 FlipFlop; 2310.13548 Sharma; 2310.02174 Xie; 2305.13160 Wang debate; 2502.06233 CISC; 2402.13904 Lyu; 2308.16175 BSDetector; 2312.09300 Ren; 2411.15594 judge survey; 2310.01798 Huang; 2404.13076 Panickssery; 2311.08516 Tyen; 2311.08298 Geng; 2406.08391 Kapoor; 2505.14489 Yoon; 2502.01126 Shrivastava; 2404.02655 Zhang; 2307.01379 SAR; 2402.11756 MARS; 2305.11860 Adaptive-Consistency; 2502.11620 Sharma & David; 2608.11552 Bouchard & Chauhan; 2603.03330 certainty robustness; 2609.10996 verbalized confidence for judges; 2512.22245 judge probes; 2510.24505 CritiCal; 2506.03723. Farquhar et al. (Nature 2024, DOI 10.1038/s41586-024-07421-0) has no arXiv ID cited here.
