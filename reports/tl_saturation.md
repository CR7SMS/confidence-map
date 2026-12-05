# Token-logprob saturation vs TL AUROC

Analysis only (no API calls). Source: `results/runs.csv`, `results/predictions.parquet`, `cache/`. Scripts were run from a scratch directory, not committed.

## Setup and the NaN bug

**Run selection.** One run per (model, task, method): the run with the **largest `n`**, ties broken by latest `timestamp`. Taking "latest by timestamp" alone is wrong in this repo, and that is the cause of the earlier NaN.

**NaN root cause.** `correct` is a clean bool (no NaN, no missing rows). Every model/task also has an `n10` or `n20` smoke run, and for Qwen3-235B on sst2 and boolq the n=10 smoke run (`...__n10_seed0`) was written *after* the n=1000 run (sst2 00:21:36 vs 00:21:30, boolq 23:52:27 vs 23:52:21). Latest-by-timestamp therefore picked a 10-item run with 100% accuracy, i.e. zero errors, so "share of wrong answers saturated" divides by zero and gives NaN (its AUROC is NaN too). Fix: select the full-size run. Any earlier table that used latest-by-timestamp may have smoke-run numbers in other cells (e.g. Qwen3-30B and Llama have n20 runs that are older than their n1000 runs, so they were fine, but this is fragile).

**Caveats on selection.** banking77/clinc150: Qwen models have n=200, Llama has n=3080/3000, so those cells are not on the same items (Llama's is a larger sample). `confidence` is non-null for all rows used here. dynasent_r2 n=480 for all models.

**Tasks included.** sst2, dynasent_r2, mnli, anli, boolq, winogrande (all four models) plus banking77 and clinc150 (three models, no GPT-4.1 TL; GPT-4.1 has TL only on the six core tasks). Excluded as not classification (or not label-set classification): bc5cdr, sroie, bfcl, bfcl_mt, humanevalplus, mbppplus, when2call, mtbench_human, rewardbench. 30 model x task cells. Models: GPT-4.1, Q235 = Qwen3-235B-A22B-Instruct-2507, Q30 = Qwen3-30B-A3B, Llama8 = Llama-3.1-8B-Instruct-Turbo.

"Saturation" = share of all items with conf >= threshold (label-free). "wrong>=t" = share of wrong answers with conf >= t.

## 1. Per-cell table

| task | model | n | acc | TL AUROC | #distinct conf | sat>=.99 | sat>=.999 | sat>=.9999 | wrong>=.99 | wrong>=.999 | wrong>=.9999 | #wrong |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sst2 | GPT-4.1 | 1000 | 0.967 | 0.804 | 43 | 0.976 | 0.967 | 0.959 | 0.576 | 0.515 | 0.515 | 33 |
| sst2 | Q235 | 1000 | 0.974 | 0.915 | 606 | 0.946 | 0.892 | 0.762 | 0.385 | 0.192 | 0.077 | 26 |
| sst2 | Q30 | 1000 | 0.941 | 0.867 | 192 | 0.925 | 0.868 | 0.815 | 0.644 | 0.322 | 0.254 | 59 |
| sst2 | Llama8 | 1000 | 0.867 | 0.818 | 984 | 0.568 | 0.398 | 0.007 | 0.143 | 0.053 | 0.000 | 133 |
| dynasent_r2 | GPT-4.1 | 480 | 0.950 | 0.719 | 30 | 0.963 | 0.950 | 0.931 | 0.708 | 0.667 | 0.583 | 24 |
| dynasent_r2 | Q235 | 480 | 0.927 | 0.818 | 380 | 0.896 | 0.802 | 0.613 | 0.571 | 0.400 | 0.200 | 35 |
| dynasent_r2 | Q30 | 480 | 0.871 | 0.771 | 154 | 0.906 | 0.842 | 0.773 | 0.710 | 0.565 | 0.452 | 62 |
| dynasent_r2 | Llama8 | 480 | 0.833 | 0.736 | 479 | 0.529 | 0.263 | 0.000 | 0.250 | 0.062 | 0.000 | 80 |
| mnli | GPT-4.1 | 1000 | 0.903 | 0.700 | 59 | 0.960 | 0.946 | 0.928 | 0.814 | 0.742 | 0.670 | 97 |
| mnli | Q235 | 1000 | 0.932 | 0.768 | 997 | 0.708 | 0.524 | 0.264 | 0.382 | 0.147 | 0.000 | 68 |
| mnli | Q30 | 1000 | 0.906 | 0.839 | 479 | 0.927 | 0.891 | 0.852 | 0.702 | 0.564 | 0.404 | 94 |
| mnli | Llama8 | 1000 | 0.742 | 0.760 | 1000 | 0.293 | 0.075 | 0.000 | 0.062 | 0.000 | 0.000 | 258 |
| anli | GPT-4.1 | 1000 | 0.860 | 0.652 | 77 | 0.924 | 0.903 | 0.892 | 0.779 | 0.721 | 0.693 | 140 |
| anli | Q235 | 1000 | 0.804 | 0.660 | 995 | 0.592 | 0.364 | 0.129 | 0.403 | 0.168 | 0.061 | 196 |
| anli | Q30 | 1000 | 0.728 | 0.607 | 646 | 0.920 | 0.879 | 0.824 | 0.864 | 0.809 | 0.721 | 272 |
| anli | Llama8 | 1000 | 0.645 | 0.653 | 1000 | 0.343 | 0.133 | 0.000 | 0.177 | 0.051 | 0.000 | 355 |
| boolq | GPT-4.1 | 1000 | 0.890 | 0.601 | 38 | 0.980 | 0.965 | 0.956 | 0.936 | 0.855 | 0.800 | 110 |
| boolq | Q235 | 1000 | 0.913 | 0.782 | 655 | 0.885 | 0.782 | 0.590 | 0.644 | 0.414 | 0.207 | 87 |
| boolq | Q30 | 1000 | 0.812 | 0.702 | 62 | 0.937 | 0.903 | 0.872 | 0.835 | 0.718 | 0.649 | 188 |
| boolq | Llama8 | 1000 | 0.812 | 0.725 | 1000 | 0.395 | 0.053 | 0.000 | 0.144 | 0.016 | 0.000 | 188 |
| winogrande | GPT-4.1 | 1000 | 0.870 | 0.689 | 86 | 0.924 | 0.890 | 0.865 | 0.800 | 0.685 | 0.600 | 130 |
| winogrande | Q235 | 1000 | 0.812 | 0.745 | 920 | 0.691 | 0.448 | 0.207 | 0.426 | 0.170 | 0.032 | 188 |
| winogrande | Q30 | 1000 | 0.593 | 0.606 | 63 | 0.676 | 0.529 | 0.418 | 0.600 | 0.437 | 0.319 | 407 |
| winogrande | Llama8 | 1000 | 0.506 | 0.545 | 997 | 0.001 | 0.000 | 0.000 | 0.002 | 0.000 | 0.000 | 494 |
| banking77 | Q235 | 200 | 0.715 | 0.798 | 199 | 0.605 | 0.500 | 0.380 | 0.298 | 0.193 | 0.070 | 57 |
| banking77 | Q30 | 200 | 0.570 | 0.769 | 189 | 0.820 | 0.745 | 0.560 | 0.628 | 0.535 | 0.314 | 86 |
| banking77 | Llama8 | 3080 | 0.588 | 0.773 | 3080 | 0.184 | 0.019 | 0.000 | 0.040 | 0.001 | 0.000 | 1269 |
| clinc150 | Q235 | 200 | 0.920 | 0.857 | 193 | 0.815 | 0.735 | 0.645 | 0.312 | 0.188 | 0.188 | 16 |
| clinc150 | Q30 | 200 | 0.795 | 0.822 | 139 | 0.845 | 0.760 | 0.680 | 0.512 | 0.366 | 0.293 | 41 |
| clinc150 | Llama8 | 3000 | 0.670 | 0.808 | 3000 | 0.189 | 0.031 | 0.000 | 0.023 | 0.003 | 0.000 | 991 |

Model means over their cells: GPT-4.1 acc .907, AUROC .694, sat(.9999) .922; Q235 acc .875, AUROC .793, sat .449; Q30 acc .777, AUROC .748, sat .724; Llama8 acc .708, AUROC .727, sat .001.

## 2. Does saturation predict TL AUROC?

Spearman rho between label-free saturation and TL AUROC across cells (expected sign if hypothesis holds: negative):

| subset | n cells | sat>=.99 | sat>=.999 | sat>=.9999 |
|---|---|---|---|---|
| all cells | 30 | +0.07 | +0.02 | -0.01 |
| excluding Llama8 | 22 | +0.01 | -0.10 | -0.14 |
| excluding Llama8, within-task demeaned | 22 | -0.31 | -0.35 | -0.43 |
| 6 core tasks, no Llama8, within-task demeaned | 18 | -0.19 | -0.25 | -0.33 |
| all cells, within-task demeaned | 30 | +0.01 | -0.04 | -0.10 |

Number of distinct confidence values vs AUROC: rho +0.12 (all), +0.28 (no Llama), +0.58 within-task (no Llama).

Take-away: **pooled, there is no relationship (rho about 0).** Llama8 breaks it: near-zero saturation but mediocre AUROC (it is the weakest model on accuracy, and has a hard ceiling near 0.9999, see section 4). Among the models that actually saturate (GPT-4.1, Q30, Q235), within-task the more-saturated model has the lower AUROC in 17 of 20 pairwise comparisons (15/18 on the 6 core tasks); within all four models it is 25/42, i.e. barely better than chance. Cells are few, not independent (same 6-8 tasks, only 4 models, three of them with overlapping saturation ranges), and no CIs were computed (with ~100 errors per cell, AUROC SE is roughly .02-.03). Treat rho values as descriptive.

Text scatter. Bucket of sat>=.9999 : cells, mean TL AUROC, range
- <=0.01 (Llama8 only): 8 cells, mean 0.727, range 0.545-0.818
- 0.01-0.4: 4 cells, mean 0.743, range 0.660-0.798
- 0.4-0.7: 6 cells, mean 0.776, range 0.606-0.857
- 0.7-0.85: 4 cells, mean 0.790, range 0.607-0.915
- 0.85-1.0: 8 cells, mean 0.713, range 0.601-0.839

Mean AUROC is non-monotone (.73, .74, .78, .79, then .71 in the top bucket): only the most saturated bucket (GPT-4.1 plus Q30) is lower, and ranges overlap heavily.

The cleanest single contrast: Q235 is less saturated than Q30 on all 8 tasks and has higher AUROC on 7 of 8 (mnli is the exception: Q30 .839 vs Q235 .768).

### Within-task rank by saturation vs rank by AUROC

Order is lowest to highest. Most-saturated model is GPT-4.1 on all four-model tasks, then Q30, then Q235, then Llama8 (identical ordering on every task: Llama8 < Q235 < Q30 < GPT-4.1 on sat>=.9999).

| task | saturation rank (low to high) | TL AUROC rank (low to high) |
|---|---|---|
| sst2 | Llama8, Q235, Q30, GPT-4.1 | GPT-4.1, Llama8, Q30, Q235 |
| dynasent_r2 | Llama8, Q235, Q30, GPT-4.1 | GPT-4.1, Llama8, Q30, Q235 |
| mnli | Llama8, Q235, Q30, GPT-4.1 | GPT-4.1, Llama8, Q235, Q30 |
| anli | Llama8, Q235, Q30, GPT-4.1 | Q30, GPT-4.1, Llama8, Q235 |
| boolq | Llama8, Q235, Q30, GPT-4.1 | GPT-4.1, Q30, Llama8, Q235 |
| winogrande | Llama8, Q235, Q30, GPT-4.1 | Llama8, Q30, GPT-4.1, Q235 |
| banking77 | Llama8, Q235, Q30 | Q30, Llama8, Q235 |
| clinc150 | Llama8, Q235, Q30 | Llama8, Q30, Q235 |

Among GPT-4.1, Q30 and Q235 the AUROC order is the reverse of the saturation order (Q235 best, GPT-4.1 worst) on sst2 and dynasent_r2, and Q235 is top on all six four-model tasks except mnli; mnli, anli, boolq and winogrande have rank swaps among the lower two models. Llama8 sits mid-pack despite zero measured saturation. No task reproduces the full predicted ordering with Llama8 included.

### TL vs best non-TL method on the same cell

Best non-TL = highest AUROC among single_call, verbalized_numeric, p_true_bc, llm_judge, adversarial, llm_judge_x (best-of-six, so the gap is biased against TL; max over six noisy estimates).

| task | model | sat>=.9999 | TL AUROC | best non-TL method | its AUROC | TL minus best |
|---|---|---|---|---|---|---|
| sst2 | GPT-4.1 | 0.959 | 0.804 | adversarial | 0.897 | -0.093 |
| sst2 | Q235 | 0.762 | 0.915 | single_call | 0.932 | -0.017 |
| sst2 | Q30 | 0.815 | 0.867 | single_call | 0.896 | -0.029 |
| sst2 | Llama8 | 0.007 | 0.818 | llm_judge_x | 0.895 | -0.076 |
| dynasent_r2 | GPT-4.1 | 0.931 | 0.719 | adversarial | 0.827 | -0.108 |
| dynasent_r2 | Q235 | 0.613 | 0.818 | llm_judge_x | 0.811 | +0.007 |
| dynasent_r2 | Q30 | 0.773 | 0.771 | llm_judge_x | 0.863 | -0.092 |
| dynasent_r2 | Llama8 | 0.000 | 0.736 | llm_judge_x | 0.893 | -0.157 |
| mnli | GPT-4.1 | 0.928 | 0.700 | verbalized_numeric | 0.832 | -0.132 |
| mnli | Q235 | 0.264 | 0.768 | p_true_bc | 0.896 | -0.128 |
| mnli | Q30 | 0.852 | 0.839 | single_call | 0.863 | -0.024 |
| mnli | Llama8 | 0.000 | 0.760 | llm_judge_x | 0.896 | -0.137 |
| anli | GPT-4.1 | 0.892 | 0.652 | adversarial | 0.780 | -0.128 |
| anli | Q235 | 0.129 | 0.660 | adversarial | 0.762 | -0.103 |
| anli | Q30 | 0.824 | 0.607 | llm_judge_x | 0.830 | -0.224 |
| anli | Llama8 | 0.000 | 0.653 | llm_judge_x | 0.851 | -0.198 |
| boolq | GPT-4.1 | 0.956 | 0.601 | adversarial | 0.753 | -0.151 |
| boolq | Q235 | 0.590 | 0.782 | p_true_bc | 0.770 | +0.012 |
| boolq | Q30 | 0.872 | 0.702 | p_true_bc | 0.792 | -0.091 |
| boolq | Llama8 | 0.000 | 0.725 | llm_judge_x | 0.827 | -0.102 |
| winogrande | GPT-4.1 | 0.865 | 0.689 | adversarial | 0.794 | -0.106 |
| winogrande | Q235 | 0.207 | 0.745 | adversarial | 0.775 | -0.030 |
| winogrande | Q30 | 0.418 | 0.606 | llm_judge_x | 0.808 | -0.202 |
| winogrande | Llama8 | 0.000 | 0.545 | llm_judge_x | 0.836 | -0.291 |
| banking77 | Q235 | 0.380 | 0.798 | p_true_bc | 0.810 | -0.013 |
| banking77 | Q30 | 0.560 | 0.769 | single_call | 0.785 | -0.016 |
| banking77 | Llama8 | 0.000 | 0.773 | llm_judge_x | 0.835 | -0.062 |
| clinc150 | Q235 | 0.645 | 0.857 | adversarial | 0.902 | -0.045 |
| clinc150 | Q30 | 0.680 | 0.822 | llm_judge_x | 0.894 | -0.073 |
| clinc150 | Llama8 | 0.000 | 0.808 | llm_judge_x | 0.918 | -0.110 |

Counts where TL beats the best non-TL: GPT-4.1 0/6, Llama8 0/8, Q30 0/8, Q235 2/8 (dynasent_r2 +.007, boolq +.012, both within noise). Mean gap TL minus best: GPT-4.1 -.120, Llama8 -.142, Q30 -.094, Q235 -.040. Spearman(sat>=.9999, gap) = +0.10 (n=30): the gap does not widen as saturation rises across cells. So "TL beats the alternatives" does not flip with saturation in this data; TL is almost never the best, at any saturation level, and only the least-saturated well-behaved model (Q235) comes close. Q235 is the only model where TL is within .05 of the best method on 5 of 8 tasks. We cannot say TL would win in an unsaturated regime from these data.

## 3. TL AUROC restricted to non-saturated items (conf < .9999)

| task | model | #items conf<.9999 | #wrong among them | TL AUROC (all) | TL AUROC (conf<.9999) |
|---|---|---|---|---|---|
| sst2 | GPT-4.1 | 41 | 16 | 0.804 | 0.812 |
| sst2 | Q235 | 238 | 24 | 0.915 | 0.830 |
| sst2 | Q30 | 185 | 44 | 0.867 | 0.614 |
| sst2 | Llama8 | 993 | 133 | 0.818 | 0.817 |
| dynasent_r2 | GPT-4.1 | 33 | 10 | 0.719 | 0.613 |
| dynasent_r2 | Q235 | 186 | 28 | 0.818 | 0.687 |
| dynasent_r2 | Q30 | 109 | 34 | 0.771 | 0.581 |
| dynasent_r2 | Llama8 | 480 | 80 | 0.736 | 0.736 |
| mnli | GPT-4.1 | 72 | 32 | 0.700 | 0.518 |
| mnli | Q235 | 736 | 68 | 0.768 | 0.676 |
| mnli | Q30 | 148 | 56 | 0.839 | 0.522 |
| mnli | Llama8 | 1000 | 258 | 0.760 | 0.760 |
| anli | GPT-4.1 | 108 | 43 | 0.652 | 0.584 |
| anli | Q235 | 871 | 184 | 0.660 | 0.645 |
| anli | Q30 | 176 | 76 | 0.607 | 0.524 |
| anli | Llama8 | 1000 | 355 | 0.653 | 0.653 |
| boolq | GPT-4.1 | 44 | 22 | 0.601 | 0.325 |
| boolq | Q235 | 410 | 69 | 0.782 | 0.673 |
| boolq | Q30 | 128 | 66 | 0.702 | 0.540 |
| boolq | Llama8 | 1000 | 188 | 0.725 | 0.725 |
| winogrande | GPT-4.1 | 135 | 52 | 0.689 | 0.450 |
| winogrande | Q235 | 793 | 182 | 0.745 | 0.685 |
| winogrande | Q30 | 582 | 277 | 0.606 | 0.523 |
| winogrande | Llama8 | 1000 | 494 | 0.545 | 0.545 |
| banking77 | Q235 | 124 | 53 | 0.798 | 0.652 |
| banking77 | Q30 | 88 | 59 | 0.769 | 0.697 |
| banking77 | Llama8 | 3080 | 1269 | 0.773 | 0.773 |
| clinc150 | Q235 | 71 | 13 | 0.857 | 0.813 |
| clinc150 | Q30 | 64 | 29 | 0.822 | 0.752 |
| clinc150 | Llama8 | 3000 | 991 | 0.808 | 0.808 |

Signal below the ceiling exists but is weaker than whole-sample AUROC for every model that saturates: model means GPT-4.1 .550 (as low as .33 on boolq, n=44 items, 22 wrong: very noisy), Q30 .594, Q235 .708, Llama8 .727 (unchanged, since nothing is saturated). For Q235 the non-saturated AUROCs are .65-.83 (`mnli` .676, `anli` .645, `sst2` .830), well above chance on large subsets; for GPT-4.1 the non-saturated subsets are only 33-135 items and the AUROCs (.33-.81) are near chance on 4 of 6 tasks. The whole-sample AUROC is partly the saturated-vs-not contrast itself (being at the ceiling is a good sign), and part of it is ordering below the ceiling.

## 4. Llama-3.1-8B-Instruct-Turbo check

Code path: `methods/token_logprobs.py` (`TokenLogprobs.run`), `models/openai_compat.py` (`OpenAICompatClient`, DeepInfra), `models/openai_client.py` (`to_generation`). Cache: `cache/<task>/<task>__token_logprobs__deepinfra-meta-llama-Meta-Llama-3.1-8B-Instruct-Turbo.jsonl` (path built by `harness/cachepaths.py`). Records hold the answer, `confidence`, and `extra` (rounded per-token probs, 6 d.p.), not the raw API response; raw API logprobs are not preserved.

- **Computation (same for all models):** greedy, `logprobs=True`, confidence = exp(sum of logprobs of all generated tokens) = probability of the exact generated label string. It is **not** normalized over the label set, and it is not a single token except for single-token labels (sst2, boolq, etc.; one token for sst2/boolq, 3-4 tokens for mnli, 3-10 for banking77/clinc150). GPT-4.1 is requested with `top_logprobs=5`; DeepInfra models return **no** top-k (`first_token_top` is empty for Llama and both Qwens), so mass on alternative labels cannot be checked for open models.
- **Real and sensible?** Yes. Values are continuous (distinct values about equal n: 984/1000 sst2, 1000/1000 boolq, 3080/3080 banking77), no rounding/binning, not truncated. Example banking77 `declined_transfer` (wrong): tokens `decl` .52, `ined` .98, `_transfer` .80 -> conf .41. The low-confidence tail is informative: AUROC .55-.82, ranks by correctness, mean conf .76-.93 vs accuracy .59-.87 (overconfident but not absurdly).
- **Multi-token:** yes for mnli/banking77/clinc150. Llama's cached banking77/clinc150 records still include the trailing `<|eot_id|>` (prob about .9999) in the product (the Qwen235 banking77/clinc150 caches also include `<|im_end|>`); `trim_special_tail` now strips it but the caches predate that. Effect: confidence for those cells is multiplied by about .9999-.99999; recomputing without it changes AUROC by <=.005 and Llama's sat(.999) by +0.00-0.01. Negligible.
- **Cap near 0.9999:** the maximum confidence in every Llama cell is .9998-.99992 (sst2 .999922, boolq .999839, mnli .999866, anli .999836, dynasent .999862, banking77 .999834, clinc150 .999882; winogrande .993), while Qwen and GPT-4.1 reach 1.0 (Qwen235 up to .999999, others exactly 1.0) on the same items. Over thousands of Llama items and eight tasks, including single-token sst2 where `<|eot_id|>` is not part of the product, nothing exceeds .99992, and sst2 has 391/1000 items packed into [.999,.9999). That is a hard ceiling, unusual for an instruct model on easy items such as sst2 (even though its median .996). I cannot determine the cause without an API call; likely candidates are a Turbo (FP8-quantized) serving-stack effect on logit/softmax precision, or genuinely softer Llama distributions. **Consequently sat(.9999)=0 for Llama is a ceiling artifact, not evidence it is "unsaturated"**; at .99 and .999 it is a real quantity (sat>=.999 is .0-.40 and tracks task difficulty: sst2 .40, boolq .05, winogrande 0.00).
- **Verdict:** Llama's TL numbers are trustworthy as a *ranking* score (real, continuous, tie-free, informative, no obvious bug in the harness) and its AUROC (.55-.82) can be compared as is. They are **not** trustworthy as evidence about saturation or for cross-model comparisons of absolute confidence, because of the apparent ~.9999 ceiling on the Turbo endpoint. Do not use Llama in the saturation correlation at the .9999 threshold; the table above reports it both ways. A direct check (one non-quantized endpoint for the same sst2 items, a handful of calls) would settle it, but was not done.

## 5. What we can and cannot claim

Can claim:
- GPT-4.1 TL is heavily saturated (sat>=.9999 is .86-.96 on every task; only 30-86 distinct values per task) and its non-saturated slice is tiny and near chance on 4 of 6 tasks. Wrong answers are mostly at the ceiling too (69-86% of wrong answers at conf>=.999 on boolq/winogrande/anli/mnli).
- Among models that saturate, more saturation within the same task goes with lower TL AUROC (17/20 pairs; within-task rho about -.3 to -.4), the Q235-vs-Q30 contrast being the cleanest (7/8 tasks).
- Saturation is label-free and cheap, so it is usable as a screening diagnostic for "TL will have many ties".
- TL is rarely the best method (0/6, 0/8, 0/8, 2/8), regardless of saturation.

Cannot claim:
- That saturation predicts TL AUROC across models in general: pooled rho is about 0 (-.01 at .9999, n=30). The hypothesis is only supported conditional on dropping Llama8 and demeaning by task (22 cells, 4 models, not independent, no CIs).
- That low saturation implies good TL: Llama8 is unsaturated and still weak, and Q235's AUROC is not high on anli/winogrande/mnli despite modest saturation. Task difficulty and model accuracy are confounded with saturation (GPT-4.1 is both the most accurate and the most saturated; confidence ceilings with few errors also gives small-sample AUROC noise).
- That Llama's saturation is genuinely near zero (probable ~.9999 endpoint ceiling).
- That "TL beats alternatives" flips at low saturation: not observed even for Q235, which is the only model at moderate saturation.
- Anything causal about quantization or training; the Llama ceiling cause is unverified.
- banking77/clinc150 comparisons across models are on different item sets (n=200 vs 3000+).


## 6. Bootstrap CIs and tests for the within-task result (added 2026-11-28)

Code: `analysis/tl_sat_ci.py` (`python -m analysis.tl_sat_ci`), tables in `reports/tables/tl_sat_ci.md`. No API calls. Same run selection as above (largest n per model x task). The three saturating models (GPT-4.1, Q235, Q30): 6 core tasks x 3 pairs + banking77 and clinc150 (Q235 vs Q30) = 20 within-task pairs, 22 cells. Statistics, recomputed on every resample: S1 = number of pairs in which the more saturated model (share of TL confidences >= .9999) has the lower TL AUROC; S2 = Spearman rho of task-demeaned (saturation, AUROC) over the 22 cells. 2000 item resamples, seed 0, items resampled inside each model x dataset cell (a variant that resamples shared items jointly within a task gives the same picture).

Point estimates reproduce the earlier numbers: S1 = 17 of 20, S2 rho = -0.433.

| statistic | point | bootstrap 95% CI (independent cells) | paired-items variant |
|---|---|---|---|
| S1, pairs (of 20) where more saturated -> lower AUROC | 17 | [13, 17] | [13, 17] |
| S2, task-demeaned Spearman rho (22 cells) | -0.433 | [-0.586, -0.181] | [-0.592, -0.208] |

- P(S1 <= 10 of 20) over resamples = 0.001 (independent) / 0.000 (paired); P(S1 >= 15) = 0.76 / 0.86. P(rho < 0) = 1.000 in both variants.
- Sign test on 17/20 treating pairs as independent: one-sided p = 0.0013, two-sided p = 0.0026. The 20 pairs are not independent (three pairs per task share models), so a within-task permutation test is more appropriate: permuting the AUROC order within each task (exact), P(>= 17 of 20 discordant) = 0.0030. Permutation p for rho <= -0.433 (5000 permutations of AUROCs within task) = 0.048.

Reading:
- Item-level sampling noise does not overturn the sign: S1 stays well above the 10/20 chance level in essentially every resample, and the rho CI excludes 0. The S1 CI is truncated at 17 because the point estimate is already near the pairs' maximum (resampling can only lower it).
- The item bootstrap only covers noise from items. It does not cover which models and tasks were chosen. The rho evidence is weaker once that is taken into account: the task-exchangeability permutation p is 0.048 (borderline), against a bootstrap interval that looks far from 0.
- The effect is concentrated in comparisons with Q235 (GPT-4.1 vs Q235: 6 of 6 tasks, Q235 vs Q30: 7 of 8), while GPT-4.1 vs Q30 is 4 of 6 (sign test p about 0.34 on its own). Three models and one family difference (Q235 is both the least saturated and the best at TL on most tasks) mean this is a statement about this model set, not evidence that saturation drives TL AUROC; the pooled rho of about 0 (section 2) and the Llama8 exception stand.
