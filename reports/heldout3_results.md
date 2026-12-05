# Held-out test 3: cross-fitted peer-augmented self stack (pre-registered: preregistration/preregistration_heldout3.md)

Datasets: proofwriter, logicbench, privacy_qa, medec, bigtom, xcopa, tabfact, equibench, selfaware, scitab, hc3, supply_chain; models: GPT-4.1, Sonnet, Q235, Q30, Llama8, DeepSeek

**Primary (version a, cross-fitted)** peer zone AUROC(SELF+P) - AUROC(SELF): +0.0325 [+0.0142, +0.0516]; one-sided p 0.0005; 61 records, 31 cells, 10 datasets -> **CONFIRMED**: the cross-fitted peer-augmented stack beats the self-only stack in the peer zone on twelve new task families.

Descriptive only (no decision):

- version (b), test 2's frozen weights (test 2's primary, not confirmed there): +0.0208 [-0.0199, +0.0516]; one-sided p 0.1334; 61 records, 31 cells, 10 datasets
- AURC, version (a) (negative = better): -0.0243 [-0.0400, -0.0101]; one-sided p 1.0000; 61 records, 31 cells, 10 datasets
- weaker zone (peer 2-10 points weaker), version (a): +0.0239 [+0.0068, +0.0460]; one-sided p 0.0005; 91 records, 91 cells, 12 datasets
- peer zone, Peer Check (VN_A + p_B)/2 - VN_A: +0.0527 [+0.0013, +0.1009]; one-sided p 0.0220; 61 records, 31 cells, 10 datasets

Per dataset (version a, mean over peer-zone records): bigtom +0.0159 (2 rec); equibench +0.0329 (2 rec); logicbench +0.0428 (4 rec); medec +0.0136 (2 rec); privacy_qa +0.0279 (16 rec); proofwriter +0.0367 (5 rec); scitab +0.0372 (2 rec); selfaware +0.0210 (12 rec); supply_chain +0.0482 (14 rec); xcopa +0.0281 (2 rec)

Per answerer (version a, mean over peer-zone records): Sonnet +0.0088 (10 rec); Q235 +0.0127 (11 rec); Q30 +0.0281 (13 rec); DeepSeek +0.0379 (10 rec); Llama8 +0.0542 (5 rec); GPT-4.1 +0.0617 (12 rec)
