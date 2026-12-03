# Held-out test 3: peer vs same-budget self resample (ADDED, descriptive, not pre-registered)

Method: analysis/heldout3_resample.py. Test 3's version (a) machinery unchanged; zones from the peer's gap. One-sided p tests > 0; no decision is attached to any line.

Datasets: proofwriter, logicbench, privacy_qa, medec, bigtom, xcopa, tabfact, equibench, selfaware, scitab, hc3, supply_chain. Answerer x dataset without a resample: none. Items dropped for a missing/unparsed resample: 35 of 351802 unit-items.

## peer zone

- SELF+P - SELF (test 3's contrast, re-evaluated on items with a resample): +0.0328 [+0.0142, +0.0528]; one-sided p 0.0005; 60 records, 30 cells, 10 datasets
- SELF+RS - SELF (what a second call on A itself adds): +0.0035 [-0.0000, +0.0079]; one-sided p 0.0275; 60 records, 30 cells, 10 datasets
- **SELF+P - SELF+RS (peer vs same-budget resample)**: +0.0293 [+0.0121, +0.0487]; one-sided p 0.0005; 60 records, 30 cells, 10 datasets
- SELF+RS+P - SELF+RS (does the peer add beyond the resample): +0.0297 [+0.0128, +0.0489]; one-sided p 0.0005; 60 records, 30 cells, 10 datasets
- averaged scores: (VN+p_B)/2 - (VN+p_self)/2: +0.0380 [+0.0041, +0.0747]; one-sided p 0.0185; 60 records, 30 cells, 10 datasets

Per answerer, mean SELF+P - SELF+RS: Sonnet +0.0063 (10 rec); Q235 +0.0145 (11 rec); Q30 +0.0230 (13 rec); DeepSeek +0.0325 (10 rec); Llama8 +0.0601 (4 rec); GPT-4.1 +0.0559 (12 rec)
Per dataset, mean SELF+P - SELF+RS: bigtom +0.0168 (2 rec); equibench +0.0278 (2 rec); logicbench +0.0377 (4 rec); medec +0.0161 (2 rec); privacy_qa +0.0245 (16 rec); proofwriter +0.0370 (4 rec); scitab +0.0302 (2 rec); selfaware +0.0143 (12 rec); supply_chain +0.0476 (14 rec); xcopa +0.0241 (2 rec)

## weaker zone

- SELF+P - SELF (test 3's contrast, re-evaluated on items with a resample): +0.0237 [+0.0062, +0.0459]; one-sided p 0.0005; 91 records, 91 cells, 12 datasets
- SELF+RS - SELF (what a second call on A itself adds): +0.0025 [-0.0007, +0.0078]; one-sided p 0.0705; 91 records, 91 cells, 12 datasets
- **SELF+P - SELF+RS (peer vs same-budget resample)**: +0.0212 [+0.0052, +0.0423]; one-sided p 0.0010; 91 records, 91 cells, 12 datasets
- SELF+RS+P - SELF+RS (does the peer add beyond the resample): +0.0210 [+0.0055, +0.0424]; one-sided p 0.0005; 91 records, 91 cells, 12 datasets
- averaged scores: (VN+p_B)/2 - (VN+p_self)/2: +0.0109 [-0.0237, +0.0445]; one-sided p 0.2629; 91 records, 91 cells, 12 datasets
