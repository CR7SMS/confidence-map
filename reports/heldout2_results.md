# Held-out test 2: peer-augmented self stack (pre-registered: preregistration/preregistration_heldout2.md)

Datasets: csqa2, bbh_binary, ethics_cm, citizenship, truthfulqa_bin, pubmedqa, legal_diversity, halueval_dialog, processbench, cladder, implicature, dynahate; models: GPT-4.1, Sonnet, Q235, Q30, Llama8, DeepSeek

**H1 (primary, version b, frozen weights)** peer zone AUROC(SELF+P) - AUROC(SELF): +0.0187 [-0.0139, +0.0530]; one-sided p 0.1424; 53 records, 27 cells, 12 datasets -> **NOT CONFIRMED**

**H2 (version a, cross-fitted; fixed sequence after H1)**: +0.0314 [+0.0116, +0.0575]; one-sided p 0.0005; 53 records, 27 cells, 12 datasets -> **NOT TESTED (H1 not confirmed; reported descriptively)**

S1_dc_vs_sj: +0.0508 [+0.0155, +0.0947]; one-sided p 0.0025; 53 records, 27 cells, 12 datasets -> SUPPORTED (CI > 0)

S2_pc_vs_sj: -0.0021 [-0.0839, +0.0835]; one-sided p 0.5257; 53 records, 27 cells, 12 datasets -> NOT DETECTABLY DIFFERENT

S3_weaker_d_a: +0.0092 [+0.0008, +0.0220]; one-sided p 0.0125; 99 records, 99 cells, 12 datasets -> CONTRADICTED (CI > 0)

S3_weaker_d_b: -0.0280 [-0.0575, +0.0023]; one-sided p 0.9640; 99 records, 99 cells, 12 datasets -> SUPPORTED (CI upper < 0.02)

pc_vs_vn: +0.1008 [+0.0560, +0.1401]; one-sided p 0.0005; 53 records, 27 cells, 12 datasets

sens_H1_without_pubmedqa: +0.0150 [-0.0221, +0.0538]; one-sided p 0.2119; 40 records, 20 cells, 11 datasets

AURC d_b_aurc (negative = better): -0.0082 [-0.0203, +0.0015]; one-sided p 0.9500; 53 records, 27 cells, 12 datasets

AURC d_a_aurc (negative = better): -0.0105 [-0.0189, -0.0048]; one-sided p 1.0000; 53 records, 27 cells, 12 datasets

Per dataset (H1 contrast): bbh_binary -0.0168 (4 rec); citizenship +0.0007 (2 rec); cladder -0.0139 (4 rec); csqa2 +0.0307 (4 rec); dynahate +0.0323 (6 rec); ethics_cm +0.0186 (2 rec); halueval_dialog +0.0216 (2 rec); implicature +0.0149 (4 rec); legal_diversity +0.0034 (4 rec); processbench +0.0472 (6 rec); pubmedqa +0.0303 (13 rec); truthfulqa_bin -0.0164 (2 rec)

Per answerer (H1 contrast, mean over records): Sonnet -0.0191; Q235 -0.0249; Q30 +0.0251; DeepSeek +0.0243; Llama8 +0.0727; GPT-4.1 +0.0564
