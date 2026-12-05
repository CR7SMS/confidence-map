# Claude Sonnet 5.5: own confidence, and as a judge of GPT-4.1's answers

Runs 2026-11-28, Anthropic Message Batches (harness/batch.py, 50% off), same pools as the GPT-4.1 runs
(n=1000, dynasent_r2 = all 480, seed 0). Claude runs use the model's default sampling: anthropic SDK 1.x /
Claude 5-family Messages.create takes no `temperature` (all other models here run at temperature 0).
No token logprobs on the Anthropic API, so TL / S1 / PT-BC do not exist for Sonnet.

## Sonnet's own confidence (AUROC)

| dataset | acc | VN | SJ (self-judge) |
|---|---|---|---|
| sst2 | .968 | .917 | .926 |
| dynasent_r2 | .965 | .838 | .856 |
| mnli | .927 | .884 | .898 |
| anli | .855 | .808 | .823 |
| boolq | .922 | .783 | .799 |
| winogrande | .958 | .789 | .829 |
| **mean** | | **.837** | **.855** |

(GPT-4.1 means on the same items: VN .74, SJ .73, ADV .80.)

## Sonnet judging GPT-4.1's (cached VN) answers: `llm_judge_by_sonnet55`

The judge prompt holds only the task and the answer, not who produced it, so where GPT-4.1 and Sonnet gave
the same answer the request is identical to Sonnet's self-judge request and its stored reply is reused
(5,066 of 5,480 items; only the 414 disagreements needed new calls). Consequence: on agreement items the
judge score *is* Sonnet's self-judge score.

Controls (no judge call): **ctlA** = 1 if Sonnet's own answer equals GPT-4.1's, else 0 (ties broken by
Sonnet's VN confidence); **ctlB** = Sonnet VN confidence if they agree, else 1 - that confidence.
Paired bootstrap, 2000 item resamples.

| dataset | agree | GPT-4.1 acc | Sonnet acc | JBY | GPT ADV | XJ (DeepSeek) | ctlA | ctlB | JBY - ADV [95%] | JBY - ctlB [95%] |
|---|---|---|---|---|---|---|---|---|---|---|
| sst2 | .975 | .973 | .968 | .917 | .897 | .815 | .911 | .912 | +.020 [-.017, +.058] | +.005 [-.010, +.026] |
| dynasent_r2 | .946 | .952 | .965 | .930 | .827 | .727 | .920 | .921 | +.102 [+.004, +.186] | +.009 [-.007, +.031] |
| mnli | .932 | .897 | .927 | .935 | .779 | .832 | .928 | .930 | +.156 [+.122, +.190] | +.005 [-.003, +.012] |
| anli | .900 | .851 | .855 | .838 | .780 | .744 | .820 | .827 | +.057 [+.026, +.089] | +.010 [-.002, +.023] |
| boolq | .938 | .894 | .922 | .865 | .753 | .732 | .861 | .861 | +.112 [+.069, +.160] | +.004 [-.007, +.016] |
| winogrande | .885 | .879 | .958 | .943 | .791 | .650 | .928 | .937 | +.152 [+.108, +.196] | +.006 [-.005, +.019] |

Reading:
- A stronger, different-family model scoring GPT-4.1's answers beats GPT-4.1's own adversarial pipeline on
  every dataset (significant on 5 of 6), at a fraction of the calls.
- Almost all of that comes from **agreement**: whether Sonnet, answering on its own, gives the same answer
  (ctlA/ctlB within ~.01 of the judge; no difference significant). The judge call adds ~nothing over a
  plain second answer from the stronger model.
- A weaker cross-judge (DeepSeek-V3.2, XJ) does not get this (below ADV on 5 of 6). The signal is "a
  model that is right more often than the answerer", not "a judge prompt".

## Opus 5.5 as the second opinion on Sonnet's answers (agreement only, no judge call)

Opus 5.5 VN on the same items (Anthropic batch, $6.63, default sampling). ctlA/ctlB as above with Opus's own
answer/confidence; paired bootstrap vs Sonnet's own VN and self-judge (SJ).

| dataset | Sonnet acc | Opus acc | agree | Opus VN (own) | Sonnet VN | Sonnet SJ | ctlA | ctlB | ctlB - SJ [95%] | ctlB - VN [95%] |
|---|---|---|---|---|---|---|---|---|---|---|
| sst2 | .968 | .974 | .986 | .900 | .917 | .926 | .923 | .923 | -.002 [-.025, +.024] | +.007 [-.022, +.036] |
| dynasent_r2 | .965 | .960 | .983 | .928 | .838 | .856 | .918 | .919 | +.063 [+.010, +.121] | +.080 [+.022, +.144] |
| mnli | .927 | .935 | .948 | .911 | .884 | .898 | .924 | .926 | +.028 [+.007, +.050] | +.041 [+.022, +.063] |
| anli | .855 | .898 | .923 | .802 | .808 | .823 | .877 | .879 | +.055 [+.034, +.078] | +.070 [+.048, +.093] |
| boolq | .922 | .913 | .961 | .846 | .783 | .799 | .826 | .826 | +.027 [+.004, +.050] | +.043 [+.017, +.072] |
| winogrande | .958 | .980 | .958 | .824 | .789 | .829 | .927 | .930 | +.102 [+.045, +.171] | +.141 [+.076, +.219] |

Reading:
- The second-opinion effect replicates one tier up: Opus agreement beats Sonnet's own self-judge on 5 of 6
  (significant), +.03 to +.10; no gain on SST-2 (few errors left to catch).
- It works even where Opus is *not* more accurate (dynasent .960 vs .965, boolq .913 vs .922). So "stronger"
  is too strong a requirement: a comparably capable model whose errors differ is enough. DeepSeek-V3.2 on
  GPT-4.1 (no lift) and the planned GPT-4.1-judges-Sonnet run (weaker second opinion) bound it from below.
- Opus's own VN mean AUROC .869 (Sonnet .837, GPT-4.1 .74): a second no-logprob frontier model where plain
  verbalized confidence is usable.

## Judge vs agreement, both directions, on Sonnet's answers

`llm_judge_by_gpt41` (GPT-4.1 judges Sonnet; OpenAI batch, 414 new calls, $0.24: agreeing items reuse GPT-4.1's
self-judge replies) and `llm_judge_by_opus55` (Opus judges Sonnet; hard 3 sets only; Anthropic batch, ~$4).
agr = the second model's agreement score (ctlB above). Paired bootstrap, 2000 resamples.

| dataset | Sonnet SJ | GPT-4.1 agr | GPT-4.1 judge | Opus agr | Opus judge | GPT-4.1 judge - SJ [95%] | Opus judge - Opus agr [95%] | Opus judge - SJ [95%] |
|---|---|---|---|---|---|---|---|---|
| sst2 | .926 | .912 | .882 | .923 | – | -.043 [-.102, +.003] | | |
| dynasent_r2 | .856 | .876 | .822 | .919 | – | -.033 [-.174, +.109] | | |
| mnli | .898 | .837 | .751 | .926 | – | -.146 [-.203, -.084] | | |
| anli | .823 | .766 | .683 | .879 | .879 | -.140 [-.184, -.098] | +.001 [-.008, +.010] | +.056 [+.035, +.078] |
| boolq | .799 | .643 | .643 | .826 | .836 | -.156 [-.219, -.099] | +.010 [-.005, +.026] | +.037 [+.013, +.063] |
| winogrande | .829 | .701 | .664 | .930 | .930 | -.165 [-.253, -.077] | -.000 [-.016, +.013] | +.101 [+.049, +.164] |

Reading:
- **A weaker second opinion hurts.** GPT-4.1 judging Sonnet is significantly *worse* than Sonnet's own self-judge
  on 4 of 6 (-.14 to -.17); its agreement score is also below SJ there. Where the two are about equally accurate
  (sst2, dynasent) the difference is not significant.
- **The judge call again adds nothing over agreement** (Opus judge - Opus agreement: +.001, +.010, -.000, all
  n.s.), replicating the Sonnet-judges-GPT-4.1 result for a second pair.
- Rule for the guide: a second opinion helps only from a model at least about as capable as the answerer;
  below that it is worse than the answerer's own confidence. Practical catch: choosing that model needs some
  evidence of relative accuracy (a small labeled sample or public benchmarks).
