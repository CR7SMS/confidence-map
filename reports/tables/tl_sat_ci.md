# TL saturation: bootstrap CIs and tests

| variant | pairs (of 20), point | 95% CI | P(count >= 15) | P(count <= 10) | rho (demeaned, 22 cells), point | rho 95% CI | P(rho < 0) | P(rho < -0.2) |
|---|---|---|---|---|---|---|---|---|
| independent item bootstrap per cell | 17 | [13.0, 17.0] | 0.762 | 0.001 | -0.433 | [-0.586, -0.181] | 1.000 | 0.962 |
| paired (shared items, common-item point) | 17 | [13.0, 17.0] | 0.856 | 0.000 | -0.433 | [-0.592, -0.208] | 1.000 | 0.979 |

Sign test (pairs treated as independent): 17/20, one-sided p = 0.0013, two-sided p = 0.0026.

Within-task permutation test (exact; AUROC order permuted within each task; accounts for the 3 pairs per task sharing models): P(>= 17 of 20) = 0.0030. Permutation p for task-demeaned rho <= -0.433 (5000 permutations): 0.0480.

| pair | tasks | more saturated has lower AUROC |
|---|---|---|
| GPT-4.1 vs Q235 | 6 | 6 |
| GPT-4.1 vs Q30 | 6 | 4 |
| Q235 vs Q30 | 8 | 7 |

| model | dataset | n | sat | TL AUROC |
|---|---|---|---|---|
| GPT-4.1 | sst2 | 1000 | 0.959 | 0.804 |
| Q235 | sst2 | 1000 | 0.762 | 0.915 |
| Q30 | sst2 | 1000 | 0.815 | 0.867 |
| GPT-4.1 | dynasent_r2 | 480 | 0.931 | 0.719 |
| Q235 | dynasent_r2 | 480 | 0.613 | 0.818 |
| Q30 | dynasent_r2 | 480 | 0.773 | 0.771 |
| GPT-4.1 | mnli | 1000 | 0.928 | 0.700 |
| Q235 | mnli | 1000 | 0.264 | 0.768 |
| Q30 | mnli | 1000 | 0.852 | 0.839 |
| GPT-4.1 | anli | 1000 | 0.892 | 0.652 |
| Q235 | anli | 1000 | 0.129 | 0.660 |
| Q30 | anli | 1000 | 0.824 | 0.607 |
| GPT-4.1 | boolq | 1000 | 0.956 | 0.601 |
| Q235 | boolq | 1000 | 0.590 | 0.782 |
| Q30 | boolq | 1000 | 0.872 | 0.702 |
| GPT-4.1 | winogrande | 1000 | 0.865 | 0.689 |
| Q235 | winogrande | 1000 | 0.207 | 0.745 |
| Q30 | winogrande | 1000 | 0.418 | 0.606 |
| Q235 | banking77 | 200 | 0.380 | 0.798 |
| Q30 | banking77 | 200 | 0.560 | 0.769 |
| Q235 | clinc150 | 200 | 0.645 | 0.857 |
| Q30 | clinc150 | 200 | 0.680 | 0.822 |
