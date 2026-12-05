# Held-out test 3: sensitivity of the confirmed primary to peer-model clustering (ADDED, descriptive, not pre-registered)

Method: analysis/heldout3_robustness.py on reports/tables/heldout3_records.csv. Contrast: version (a) SELF+P - SELF, peer zone; 61 records, 31 cells, 10 datasets, 6 answerers, 6 peers. 2000 bootstrap draws; one-sided p tests > 0.

| Bootstrap | Estimate | 95% CI | one-sided p |
|---|---|---|---|
| registered: datasets x answerers (H2.pooled) | +0.0325 | [+0.0142, +0.0516] | 0.0005 |
| datasets only | +0.0325 | [+0.0246, +0.0416] | 0.0005 |
| re-implemented check: datasets x answerers | +0.0325 | [+0.0142, +0.0516] | 0.0005 |
| datasets x answerers x peers | +0.0325 | [+0.0107, +0.0609] | 0.0005 |
| datasets x models (one model draw for both roles) | +0.0325 | [+0.0149, +0.0544] | 0.0005 | (17 empty draws dropped)

## Leave one model out (as answerer and as peer), registered bootstrap

| Model left out | Records | Estimate | 95% CI | one-sided p |
|---|---|---|---|---|
| Sonnet | 41 | +0.0311 | [+0.0148, +0.0488] | 0.0005 |
| Q235 | 39 | +0.0376 | [+0.0154, +0.0619] | 0.0005 |
| Q30 | 34 | +0.0333 | [+0.0093, +0.0581] | 0.0020 |
| DeepSeek | 41 | +0.0326 | [+0.0098, +0.0570] | 0.0005 |
| Llama8 | 52 | +0.0316 | [+0.0110, +0.0525] | 0.0005 |
| GPT-4.1 | 37 | +0.0292 | [+0.0115, +0.0477] | 0.0010 |

## Leave one dataset out, registered bootstrap

| Dataset left out | Records | Estimate | 95% CI | one-sided p |
|---|---|---|---|---|
| bigtom | 59 | +0.0331 | [+0.0139, +0.0531] | 0.0005 |
| equibench | 59 | +0.0325 | [+0.0135, +0.0523] | 0.0005 |
| logicbench | 57 | +0.0318 | [+0.0121, +0.0525] | 0.0005 |
| medec | 59 | +0.0332 | [+0.0138, +0.0529] | 0.0005 |
| privacy_qa | 45 | +0.0342 | [+0.0138, +0.0526] | 0.0005 |
| proofwriter | 56 | +0.0322 | [+0.0115, +0.0540] | 0.0005 |
| scitab | 59 | +0.0324 | [+0.0130, +0.0523] | 0.0005 |
| selfaware | 49 | +0.0353 | [+0.0191, +0.0523] | 0.0005 |
| supply_chain | 47 | +0.0278 | [+0.0111, +0.0451] | 0.0005 |
| xcopa | 59 | +0.0327 | [+0.0142, +0.0520] | 0.0005 |
