# Robustness checks after the mock ARR reviews (ADDED, descriptive, not pre-registered)

Method: analysis/review_round_checks.py (cached results only, no API calls). Test 3 uses the registered version (a) machinery of analysis/heldout2_prereg.py; development checks use analysis/review_checks.py and analysis/v3_results.py unchanged.

## A. Test 3: peer-zone threshold, zone stability, gap noise

Contrast: version (a) SELF+P - SELF (registered L2 = 1), records = (A, B, dataset) with >= 10 of 40 halves inside the zone; registered two-way bootstrap (datasets x answerers). The registered zone is |gap| < 2.

| Zone | Result |
|---|---|
| \|gap\| < 1 | +0.0306 [+0.0146, +0.0478], p 0.0005; 37 rec, 19 cells, 8 ds |
| \|gap\| < 2 | +0.0325 [+0.0142, +0.0516], p 0.0005; 61 rec, 31 cells, 10 ds |
| \|gap\| < 3 | +0.0356 [+0.0166, +0.0591], p 0.0005; 90 rec, 45 cells, 11 ds |
| \|gap\| < 5 | +0.0389 [+0.0200, +0.0586], p 0.0005; 128 rec, 64 cells, 11 ds |
| 2 <= \|gap\| < 3 (ring only) | +0.0356 [+0.0128, +0.0703], p 0.0005; 49 rec, 26 cells, 10 ds |
| 2 <= \|gap\| < 5 (ring only) | +0.0405 [+0.0209, +0.0618], p 0.0005; 106 rec, 54 cells, 11 ds |

Zone stability at |gap| < 2 (40 halves per unit):

- Units with at least one half in the zone: 111; of these, records (>= 10 halves): 61.
- Records with all 40 halves in the zone: 0; 30-39: 21; 20-29: 21; 10-19: 19. Median share of halves in the zone among records: 0.62.
- Units with 1-9 halves in the zone (not records): 50.
- Full-sample |gap| of records: median 1.40, max 2.88 points; records whose full-sample |gap| >= 2: 19.
- Standard error of the half-sample gap (paired, per unit): median 2.07 points (range 1.19-3.68); among records median 1.71.

## B. Test 3: L2 strength of the stacks (peer zone |gap| < 2)

| L2 | Result |
|---|---|
| 0.01 | +0.0324 [+0.0141, +0.0515], p 0.0005; 61 rec, 31 cells, 10 ds |
| 0.1 | +0.0324 [+0.0140, +0.0515], p 0.0005; 61 rec, 31 cells, 10 ds |
| 1 (registered) | +0.0325 [+0.0142, +0.0516], p 0.0005; 61 rec, 31 cells, 10 ds |
| 10 | +0.0326 [+0.0146, +0.0508], p 0.0005; 61 rec, 31 cells, 10 ds |
| 100 | +0.0312 [+0.0140, +0.0483], p 0.0005; 61 rec, 31 cells, 10 ds |

## C. Test 3: dollar cost of the peer call vs the answerer's own resample call (list price)

Peer-zone records: 60. Peer VN call cost / resample call cost: median 1.02, range 0.02-61.09; peer no more expensive in 30 records, more expensive in 30. Mean $ per 1k items: peer 0.542, resample 0.541.

| Records | SELF+P - SELF+RS |
|---|---|
| all peer-zone | +0.0293 [+0.0121, +0.0487], p 0.0005; 60 rec, 30 cells, 10 ds |
| peer no more expensive than the resample (dollar-matched or cheaper) | +0.0235 [+0.0040, +0.0425], p 0.0105; 30 rec, 30 cells, 10 ds |
| peer more expensive | +0.0351 [+0.0159, +0.0687], p 0.0005; 30 rec, 30 cells, 10 ds |

Per (answerer, peer): median cost ratio, records, mean SELF+P - SELF+RS: Sonnet<-Q235 0.02x (2) +0.012; Sonnet<-Q30 0.02x (3) +0.011; Sonnet<-DeepSeek 0.05x (2) +0.008; Sonnet<-GPT-4.1 0.33x (3) -0.004; Q235<-Sonnet 59.77x (2) +0.024; Q235<-Q30 1.25x (2) +0.012; Q235<-DeepSeek 2.14x (3) +0.008; Q235<-GPT-4.1 18.71x (4) +0.016; Q30<-Sonnet 47.53x (3) +0.047; Q30<-Q235 0.80x (2) +0.020; Q30<-DeepSeek 1.77x (2) +0.024; Q30<-Llama8 0.15x (3) +0.007; Q30<-GPT-4.1 15.68x (3) +0.016; DeepSeek<-Sonnet 19.55x (2) +0.063; DeepSeek<-Q235 0.47x (3) +0.024; DeepSeek<-Q30 0.57x (2) +0.030; DeepSeek<-Llama8 0.08x (1) +0.052; DeepSeek<-GPT-4.1 8.32x (2) +0.009; Llama8<-Q30 6.80x (3) +0.053; Llama8<-DeepSeek 12.61x (1) +0.080; GPT-4.1<-Sonnet 3.00x (3) +0.091; GPT-4.1<-Q235 0.05x (4) +0.040; GPT-4.1<-Q30 0.06x (3) +0.057; GPT-4.1<-DeepSeek 0.12x (2) +0.033

## D. Development: best-self comparison without Opus answering; leave-one-dataset-out

Cross-fitted records (20 splits x 2 halves per cell); means over records, 95% CI resampling datasets.

| Subset | Bin | Records | 50/50 vs best self | 50/50 vs stated conf. |
|---|---|---|---|---|
| all (as in the paper) | 0-1 | 767 | +0.020 [+0.006, +0.026] | +0.062 [+0.034, +0.112] |
| all (as in the paper) | 1-2 | 642 | +0.007 [-0.009, +0.018] | +0.050 [+0.027, +0.081] |
| all (as in the paper) | <2 | 1409 | +0.014 [-0.002, +0.023] | +0.057 [+0.032, +0.098] |
| Opus not answering | 0-1 | 600 | +0.024 [+0.009, +0.032] | +0.079 [+0.043, +0.133] |
| Opus not answering | 1-2 | 490 | +0.009 [-0.013, +0.021] | +0.065 [+0.033, +0.108] |
| Opus not answering | <2 | 1090 | +0.017 [-0.001, +0.027] | +0.072 [+0.039, +0.123] |
| no pair with Opus | 0-1 | 499 | +0.020 [-0.002, +0.030] | +0.082 [+0.042, +0.136] |
| no pair with Opus | 1-2 | 457 | +0.007 [-0.020, +0.019] | +0.065 [+0.033, +0.110] |
| no pair with Opus | <2 | 956 | +0.014 [-0.010, +0.025] | +0.074 [+0.037, +0.126] |

Share of 0-1 records with Opus answering: 0.22; best self method chosen in 0-1 records: VN 0.32, ADV 0.30, SJ 0.21, TL 0.16.

Leave one dataset out (headline frame, full-sample gap < 2 = the 35-cell peer zone; and cross-fitted 0-1 bin vs best self):

| Dataset left out | Headline cells | Gain vs stated conf. (gap < 2) | CF 0-1 vs best self |
|---|---|---|---|
| (none) | 35 | +0.062 [+0.029, +0.108] | +0.020 [+0.006, +0.026] |
| anli | 33 | +0.060 [+0.027, +0.119] | +0.021 [+0.008, +0.028] |
| boolq | 28 | +0.064 [+0.025, +0.128] | +0.023 [+0.008, +0.028] |
| dynasent_r2 | 29 | +0.066 [+0.027, +0.128] | +0.019 [-0.001, +0.027] |
| mnli | 27 | +0.039 [+0.025, +0.062] | +0.019 [-0.001, +0.027] |
| sst2 | 23 | +0.082 [+0.047, +0.128] | +0.013 [-0.001, +0.021] |
| winogrande | 35 | +0.062 [+0.029, +0.108] | +0.020 [+0.006, +0.026] |

## E. Development: self-consistency comparison over 20 splits, same items

Peer chosen on one half (eligible: accuracy >= A's - 2 points; 'cost<=SC' also requires the peer's VN call to cost no more than A's k SC calls; 'within +-2' requires |gap| <= 2), scored on the other; every self score evaluated on exactly the items that have a cross-fitted peer score. Cell = (answerer, dataset); per cell the delta is averaged over the 20 splits; pooled mean over cells with a 95% CI resampling datasets; 'range over splits' = min-max of the pooled mean when each split is taken alone.

| Variant | vs | Cells | 20-split mean [95% CI, datasets] | Range over splits | Cells > 0 | Split 0, same items | Split 0, paper-style |
|---|---|---|---|---|---|---|---|
| cost<=SC | self-agree all k | 24 | +0.091 [+0.068, +0.117] | +0.086 to +0.098 | 22 of 24 | +0.093 | +0.096 |
| cost<=SC | self-agree k=3 | 30 | +0.088 [+0.066, +0.113] | +0.083 to +0.096 | 28 of 30 | +0.088 | +0.091 |
| cost<=SC | resampled VN | 30 | +0.096 [+0.073, +0.121] | +0.091 to +0.104 | 27 of 30 | +0.100 | +0.097 |
| cost<=SC | VN | 30 | +0.128 [+0.096, +0.161] | +0.123 to +0.133 | 30 of 30 | +0.127 | +0.126 |
| within +-2 | self-agree all k | 24 | +0.082 [+0.060, +0.098] | +0.075 to +0.097 | 24 of 24 | +0.095 | +0.102 |
| within +-2 | self-agree k=3 | 30 | +0.079 [+0.065, +0.092] | +0.071 to +0.090 | 30 of 30 | +0.087 | +0.093 |
| within +-2 | resampled VN | 30 | +0.085 [+0.071, +0.097] | +0.077 to +0.096 | 29 of 30 | +0.094 | +0.099 |
| within +-2 | VN | 30 | +0.122 [+0.101, +0.146] | +0.111 to +0.129 | 30 of 30 | +0.128 | +0.130 |

'self-agree all k' = all five samples, k = 5 models only (Sonnet ran k = 3); 'self-agree k=3' = the first three samples, Sonnet included. Coverage (share of items with a cross-fitted peer score), mean: cost<=SC 0.95, within +-2 0.92.

