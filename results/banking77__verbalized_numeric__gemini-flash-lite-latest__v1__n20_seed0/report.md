# banking77 / verbalized_numeric / gemini-flash-lite-latest

Run `banking77__verbalized_numeric__gemini-flash-lite-latest__v1__n20_seed0` — status: **COMPLETE**

Prompt version `v1`, seed 0, temperature 0.0, generated 2026-10-11T17:35:01+00:00.

## Metrics

| metric | value |
|---|---|
| items scored | 20 |
| accuracy | 80.0% |
| AUROC (conf: correct vs incorrect) | 0.547 |
| Brier score | 0.191 |
| ECE (10 equal-width bins) | 0.179 |
| mean confidence | 97.9% |
| share of items with confidence >= 90 | 100.0% |
| distinct confidence values | 3 |
| coverage @ precision >= 95% | 0.0% (none reaches it) |
| coverage @ precision >= 90% | 0.0% (none reaches it) |
| parse failures / invalid answers / missing conf | 0 / 0 / 0 |
| avg calls per item | 1.0 |
| avg input / output tokens per item | 734 / 17.9 |
| avg latency per item (s) | 0.63 |

Confidence histogram (value: count): `{'0.95': 8, '0.98': 1, '1': 11}`

## Bucket table — equal-width bins (reliability)

| bucket | conf range | n | mean conf | accuracy |
|---|---|---|---|---|
| 9 | 0.90-1.00 | 20 | 0.979 | 0.800 |

Monotonic (accuracy non-decreasing with confidence): **True** (0 inversions over 1 non-empty buckets)

## Bucket table — quantile buckets (~deciles; ties kept together)

| bucket | conf range | n | mean conf | accuracy |
|---|---|---|---|---|
| 0 | 0.95-0.95 | 8 | 0.950 | 0.750 |
| 1 | 0.98-1.00 | 12 | 0.998 | 0.833 |

Monotonic (accuracy non-decreasing with confidence): **True** (0 inversions over 2 non-empty buckets)

## Plots

![reliability](reliability.png)

![risk-coverage](risk_coverage.png)
