# Free checks (existing data, no model calls except where noted)

Selection rule: every number comes from the cache records restricted to the full pools (sst2/mnli/anli/boolq/winogrande
n=1000, dynasent_r2 n=480, seed 0), never from "latest run", so n=10/20 smoke runs cannot be picked.

## (a) Does ADV lower or raise confidence?

Change = final re-rated confidence minus step-1 VN confidence, in percentage points (confidence x 100). "down/same/up" = share of items.
DeepSeek-V3.2 has no ADV run on boolq/winogrande.

| model | dataset | n | mean change | change correct | change wrong | n wrong | down % | same % | up % | wrong drops more? |
|---|---|---|---|---|---|---|---|---|---|---|
| gpt-4.1 | sst2 | 1000 | -7.7 | -7.2 | -26.4 | 27 | 94 | 5 | 1 | yes |
| gpt-4.1 | dynasent_r2 | 480 | -10.4 | -9.7 | -23.9 | 23 | 95 | 5 | 0 | yes |
| gpt-4.1 | mnli | 1000 | -18.4 | -16.8 | -31.7 | 103 | 77 | 22 | 2 | yes |
| gpt-4.1 | anli | 1000 | -16.0 | -12.9 | -33.8 | 149 | 62 | 33 | 4 | yes |
| gpt-4.1 | boolq | 1000 | -13.1 | -10.8 | -32.5 | 106 | 64 | 35 | 0 | yes |
| gpt-4.1 | winogrande | 1000 | -12.0 | -9.1 | -30.3 | 139 | 95 | 5 | 0 | yes |
| Qwen3-235B-A22B-Instruct-2507 | sst2 | 1000 | -8.5 | -8.3 | -17.1 | 24 | 89 | 8 | 3 | yes |
| Qwen3-235B-A22B-Instruct-2507 | dynasent_r2 | 480 | -10.3 | -9.6 | -19.6 | 34 | 92 | 5 | 4 | yes |
| Qwen3-235B-A22B-Instruct-2507 | mnli | 997 | -12.1 | -11.1 | -21.7 | 90 | 70 | 25 | 5 | yes |
| Qwen3-235B-A22B-Instruct-2507 | anli | 998 | -14.5 | -10.2 | -32.2 | 194 | 62 | 31 | 8 | yes |
| Qwen3-235B-A22B-Instruct-2507 | boolq | 1000 | -8.0 | -7.2 | -16.5 | 91 | 58 | 42 | 0 | yes |
| Qwen3-235B-A22B-Instruct-2507 | winogrande | 1000 | -15.6 | -11.9 | -33.0 | 175 | 77 | 18 | 5 | yes |
| Qwen3-30B-A3B | sst2 | 1000 | -18.0 | -16.9 | -37.4 | 53 | 78 | 15 | 7 | yes |
| Qwen3-30B-A3B | dynasent_r2 | 480 | -27.9 | -24.0 | -53.7 | 63 | 84 | 12 | 4 | yes |
| Qwen3-30B-A3B | mnli | 1000 | -13.1 | -11.3 | -30.4 | 92 | 41 | 53 | 6 | yes |
| Qwen3-30B-A3B | anli | 1000 | -15.2 | -11.7 | -24.9 | 264 | 33 | 60 | 7 | yes |
| Qwen3-30B-A3B | boolq | 1000 | -29.2 | -25.7 | -49.4 | 149 | 76 | 24 | 0 | yes |
| Qwen3-30B-A3B | winogrande | 1000 | -61.4 | -60.4 | -63.1 | 373 | 93 | 7 | 0 | yes |
| DeepSeek-V3.2 | sst2 | 1000 | -20.1 | -19.3 | -41.1 | 37 | 95 | 1 | 4 | yes |
| DeepSeek-V3.2 | dynasent_r2 | 480 | -24.1 | -22.6 | -46.3 | 30 | 89 | 1 | 10 | yes |
| DeepSeek-V3.2 | mnli | 1000 | -24.7 | -21.7 | -53.1 | 95 | 69 | 12 | 20 | yes |
| DeepSeek-V3.2 | anli | 1000 | -28.1 | -21.9 | -54.2 | 191 | 60 | 17 | 23 | yes |
| DeepSeek-V3.2 | boolq | n/a | | | | | | | |
| DeepSeek-V3.2 | winogrande | n/a | | | | | | | |
| Meta-Llama-3.1-8B-Instruct-Turbo | sst2 | 1000 | -38.0 | -37.9 | -39.6 | 60 | 100 | 0 | 0 | yes |
| Meta-Llama-3.1-8B-Instruct-Turbo | dynasent_r2 | 480 | -36.4 | -35.9 | -39.4 | 71 | 100 | 0 | 0 | yes |
| Meta-Llama-3.1-8B-Instruct-Turbo | mnli | 1000 | -37.2 | -38.0 | -35.3 | 287 | 100 | 0 | 0 | no |
| Meta-Llama-3.1-8B-Instruct-Turbo | anli | 1000 | -41.2 | -43.4 | -37.3 | 361 | 100 | 0 | 0 | no |
| Meta-Llama-3.1-8B-Instruct-Turbo | boolq | 1000 | -34.6 | -34.1 | -36.7 | 181 | 100 | 0 | 0 | yes |
| Meta-Llama-3.1-8B-Instruct-Turbo | winogrande | 1000 | -35.3 | -34.4 | -36.3 | 457 | 100 | 0 | 0 | yes |

Pooled over the 6 datasets (items pooled):

| model | n | mean change | change correct | change wrong | down % | same % | up % | wrong drops more? |
|---|---|---|---|---|---|---|---|---|
| gpt-4.1 | 5480 | -13.2 | -11.1 | -31.5 | 80 | 19 | 1 | yes |
| Qwen3-235B-A22B-Instruct-2507 | 5475 | -11.6 | -9.7 | -27.2 | 73 | 23 | 4 | yes |
| Qwen3-30B-A3B | 5480 | -27.4 | -23.3 | -45.9 | 66 | 30 | 4 | yes |
| DeepSeek-V3.2 | 3480 | -24.2 | -21.1 | -51.9 | 77 | 9 | 15 | yes |
| Meta-Llama-3.1-8B-Instruct-Turbo | 5480 | -37.2 | -37.4 | -36.7 | 100 | 0 | 0 | no |

Reading: ADV LOWERS confidence everywhere, the opposite of the 2025 "confidence rises after counterarguments" finding. Pooled mean change:
GPT-4.1 -13 pp, Qwen3-235B -12, Qwen3-30B -27, DeepSeek-V3.2 -24, Llama-8B -37. Only 1-4% of GPT-4.1/Qwen items go up (DeepSeek 15%).
Wrong answers drop more than correct ones for the four larger models on every dataset (pooled GPT-4.1: -31.5 wrong vs -11.1 correct), which is
why ADV has higher AUROC than VN. Llama-8B is the exception: 100% of items go down by about the same amount for correct and wrong (-37 vs -37; wrong drops
LESS on mnli and anli), so its re-rating is a near-uniform shift. The fixed-size drop is mostly a calibration effect; the discriminative gain
comes from the larger drop on wrong answers.

## (b) Winogrande option-text answers (GPT-4.1)

30/1000 VN answers (and 8 S1) were the option text ("Patricia", "couch") instead of A/B; all 30 are an exact option-text match.
Fix: `Winogrande.normalize_answer(raw, item)` maps an exact (case-insensitive, quote/period-trimmed) option-text match to its letter;
both-options-identical stays invalid. Methods call it through `methods.base.norm(task, raw, item)` (item-aware only for tasks that set
`item_aware_normalize`), also used by `harness.run.regrade`, so every cached run is re-parsed with zero calls. Tests: `tests/test_winogrande_parse.py`.

Downstream: SJ, ADV and XJ build their prompts from the raw answer text, which is unchanged, so their cached calls stay valid (no new calls);
only answer/correct are re-graded. PT-BC (bc2) skips the call when the answer is None, so its 30 records had no call; those 30 were re-run
(30 sync calls, about $0.01, under the $0.50 pre-approval) and the 6 cells rebuilt. Winogrande GPT-4.1 now:
VN acc 0.879 (was 0.861), invalid 0 for all methods; AUROC VN 0.614, PT-BC 0.615, SJ 0.651, ADV 0.791, XJ 0.650, TL 0.689, S1 0.681.
Scan of every winogrande cache file: only GPT-4.1 has recoverable option-text answers (the 2 invalid Qwen3-235B winogrande answers and the
invalid answers on mnli/anli/boolq/dynasent/sst2 for other models are not option-text matches; they are other format failures, untouched).

## (c) PT-BC missing confidences on GPT-4.1 (mnli 88, anli 13, boolq 2)

Not a parser bug. In those items GPT-4.1 ignores the TRUE/FALSE instruction and replies with a label ("entailment", "not_entailment", "yes"),
so `p_true_from_logprobs` correctly reports "reply does not start with TRUE/FALSE". The reply equals the scored VN answer in 76/88 (mnli),
9/13 (anli), 2/2 (boolq), i.e. it is usually an echo, but an echo is ambiguous (affirmation vs restating the answer) and the missing items are
less accurate than average (mnli 77% vs 90%). No principled mapping exists, so they stay missing (counted as parse failures) and nothing was changed.
Sensitivity (my own fill rule: echo of the VN answer -> p_first, different label -> 1 - p_first): AUROC mnli 0.633 -> 0.672, anli 0.567 -> 0.563,
boolq 0.671 -> 0.674, so the headline PT-BC numbers are not driven by the missing items except modestly on mnli. For comparison Qwen3-235B shows the same
failure on PT-BC (mnli 33, anli 27 missing).
