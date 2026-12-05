# ADV cost ablation on GPT-4.1: adv_merged and topk_verbal

GPT-4.1 via OpenAI Batch API, same pools (n=1000; dynasent_r2 = 480), seed 0. All methods score the SAME cached
VN answer (identical accuracy), so comparisons are paired: 2000 item resamples, delta = difference of AUROCs on
the same resample. Winogrande uses the fixed item-aware parser (VN acc .879).

- **ADV** = critique call + re-rate call (2 extra calls).
- **MRG** (adv_merged) = one call that critiques and re-rates.
- **TOPK** (topk_verbal, Tian et al. 2023) = one call listing top-2 guesses with probabilities; confidence = the
  probability given to the VN answer (no-match share: 0.0 on every dataset).

| dataset | VN | SJ | ADV | MRG | TOPK | MRG - ADV [95%] | TOPK - ADV [95%] | MRG - VN [95%] | TOPK - VN [95%] |
|---|---|---|---|---|---|---|---|---|---|
| sst2 | .879 | .852 | .897 | .893 | .895 | -.004 [-.026, +.017] | -.002 [-.037, +.031] | +.013 [-.004, +.034] | +.016 [-.009, +.041] |
| dynasent_r2 | .807 | .761 | .827 | .814 | .826 | -.013 [-.052, +.021] | -.002 [-.084, +.078] | +.008 [-.031, +.045] | +.018 [-.030, +.068] |
| mnli | .832 | .740 | .779 | .829 | .855 | +.050 [+.022, +.075] | +.076 [+.051, +.102] | -.003 [-.030, +.023] | +.023 [-.010, +.055] |
| anli | .659 | .686 | .780 | .764 | .700 | -.016 [-.043, +.011] | -.080 [-.117, -.045] | +.105 [+.061, +.148] | +.042 [-.004, +.089] |
| boolq | .617 | .697 | .753 | .736 | .807 | -.018 [-.048, +.015] | +.054 [+.011, +.095] | +.119 [+.071, +.169] | +.191 [+.146, +.237] |
| winogrande | .614 | .651 | .791 | .736 | .693 | -.055 [-.091, -.017] | -.098 [-.144, -.053] | +.123 [+.083, +.164] | +.080 [+.032, +.130] |
| **mean** | .735 | .731 | .805 | .795 | .796 | | | | |

Cost per item, new calls only (GPT-4.1 list $2/$8 per M tokens; Batch = half). Add the VN answer call ($0.51 per
1k) for the full per-item cost of every method except VN itself.

| method | in tok | out tok | extra $/1k | total $/1k (incl. VN answer) |
|---|---|---|---|---|
| VN | 204 | 13 | – | 0.51 |
| SJ | 262 | 53 | 0.95 | 1.46 |
| ADV | 611 | 127 | 2.24 | 2.75 |
| MRG | 263 | 68 | 1.07 | 1.58 |
| TOPK | 275 | 37 | 0.85 | 1.36 |

Reading:
- **MRG keeps most of ADV for ~57% of the cost** (mean .795 vs .805). Within CI of ADV on 4 of 6, better on MNLI,
  worse on Winogrande (-.055).
- **TOPK is the cheapest add-on but unstable**: big wins on MNLI/BoolQ, big losses on ANLI/Winogrande. Same mean as
  MRG, much higher variance across tasks.
- Both beat plain VN significantly on the three hard sets where VN is weakest (except TOPK on ANLI, n.s.).
- adv_short (planned only if MRG fell short) is not needed: MRG is close to ADV, and the cross-model second
  opinion (reports/sonnet55_results.md: Sonnet agreement on GPT-4.1 ~.91 mean, for one ~$0.8/1k answer call)
  dominates every self-only method at similar or lower cost.
