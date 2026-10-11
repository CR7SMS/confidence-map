# banking77 / verbalized_numeric / gemini-flash-lite-latest

Run `banking77__verbalized_numeric__gemini-flash-lite-latest__v1__n200_seed0` — status: **COMPLETE**

Prompt version `v1`, seed 0, temperature 0.0, generated 2026-10-11T17:35:02+00:00.

## Metrics

| metric | value |
|---|---|
| items scored | 200 |
| accuracy | 72.0% |
| AUROC (conf: correct vs incorrect) | 0.720 |
| Brier score | 0.251 |
| ECE (10 equal-width bins) | 0.252 |
| mean confidence | 97.2% |
| share of items with confidence >= 90 | 98.0% |
| distinct confidence values | 7 |
| coverage @ precision >= 95% | 0.0% (none reaches it) |
| coverage @ precision >= 90% | 0.0% (none reaches it) |
| parse failures / invalid answers / missing conf | 0 / 0 / 0 |
| avg calls per item | 1.0 |
| avg input / output tokens per item | 736 / 18.6 |
| avg latency per item (s) | 1.89 |

Confidence histogram (value: count): `{'0.5': 1, '0.75': 1, '0.85': 2, '0.9': 8, '0.95': 75, '0.98': 4, '1': 109}`

## Bucket table — equal-width bins (reliability)

| bucket | conf range | n | mean conf | accuracy |
|---|---|---|---|---|
| 5 | 0.50-0.60 | 1 | 0.500 | 0.000 |
| 7 | 0.70-0.80 | 1 | 0.750 | 0.000 |
| 8 | 0.80-0.90 | 2 | 0.850 | 0.000 |
| 9 | 0.90-1.00 | 196 | 0.976 | 0.735 |

Monotonic (accuracy non-decreasing with confidence): **True** (0 inversions over 4 non-empty buckets)

## Bucket table — quantile buckets (~deciles; ties kept together)

| bucket | conf range | n | mean conf | accuracy |
|---|---|---|---|---|
| 0 | 0.50-0.95 | 87 | 0.936 | 0.540 |
| 1 | 0.98-1.00 | 113 | 0.999 | 0.858 |

Monotonic (accuracy non-decreasing with confidence): **True** (0 inversions over 2 non-empty buckets)

## Plots

![reliability](reliability.png)

![risk-coverage](risk_coverage.png)
