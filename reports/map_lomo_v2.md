# Leave-one-model-out check of the FINAL map (v2)

Analysis only. Reproduce: `python -m analysis.map_lomo --v2`. The old version is `map_lomo.md` (python -m analysis.map_lomo).

## Final map and what was run

Averaged score = (A's VN confidence + pB) / 2, pB = B's VN confidence if B's VN answer equals A's else 1 - it. Q1 extra call allowed? Yes: B = training model (all but the held-out A) with the highest mean VN accuracy over the 4 datasets every model has (sst2, dynasent_r2, mnli, anli), chosen without A's labels (first one that has VN on the dataset) -> averaged score with B. Label-check variant: use B only if B's accuracy on a random 100-item labelled sample >= A's accuracy on the same sample, else A's VN (seed 0, 200 draws, regret averaged over draws). No: TL if A has TL and its saturation < theta, else VN. Saturation (new) = share of A's TL confidences >= (A's own max TL confidence - 1e-4); old = share >= 0.9999 (kept for comparison). theta is fitted on the TRAINING models only: among grid values 0, .05, ..., 1, 1.01 the one maximising the mean AUROC of the resulting TL/VN picks over training TL cells (i.e. the cutoff that best separates cells where TL beats VN from those where it does not; ties -> median of the plateau). Oracle = max AUROC over all methods A has on that dataset (TL, S1, VN, PT-BC, SJ, ADV, XJ, MRG, TOPK, judge-by-X) plus the averaged score and the agreement-only score with EVERY other model B. Regret = oracle - picked AUROC. 'Without Llama8' drops Llama8 both as held-out model and from the training pool (so theta is refitted).

## All 7 models (40 cells; DeepSeek has 4 datasets)

### Scenario 'one extra call' (42 cells)

| policy | cells | mean regret | median | max |
|---|---|---|---|---|
| map: averaged score with B (one extra call) | 42 | 0.008 | 0.003 | 0.031 |
| label-check variant (100 labelled items) | 42 | 0.019 | 0.014 | 0.065 |
| always VN | 42 | 0.215 | 0.232 | 0.527 |
| always SJ | 36 | 0.206 | 0.198 | 0.477 |
| always TL | 24 | 0.220 | 0.229 | 0.448 |
| always agreement-only with B | 42 | 0.009 | 0.000 | 0.074 |

Same cells for every policy except TL (cells with SJ: 36):

| policy | cells | mean regret | median | max |
|---|---|---|---|---|
| map: averaged score with B (one extra call) | 36 | 0.006 | 0.002 | 0.025 |
| label-check variant (100 labelled items) | 36 | 0.019 | 0.014 | 0.065 |
| always VN | 36 | 0.249 | 0.266 | 0.527 |
| always SJ | 36 | 0.206 | 0.198 | 0.477 |
| always agreement-only with B | 36 | 0.003 | 0.000 | 0.027 |

### Scenario 'no extra call' (42 cells, oracle = best of all methods)

| policy | cells | mean regret | median | max |
|---|---|---|---|---|
| map: TL if not saturated (new def) else VN | 42 | 0.174 | 0.169 | 0.448 |
| same with OLD saturation (>= 0.9999) | 42 | 0.174 | 0.169 | 0.448 |
| always VN | 42 | 0.215 | 0.232 | 0.527 |
| always SJ | 36 | 0.206 | 0.198 | 0.477 |
| always TL | 24 | 0.220 | 0.229 | 0.448 |

Only cells where TL exists (24; TL picked by new-def map in 24, by old-def map in 24):

| policy | cells | mean regret | median | max |
|---|---|---|---|---|
| map: TL if not saturated (new def) else VN | 24 | 0.220 | 0.229 | 0.448 |
| same with OLD saturation (>= 0.9999) | 24 | 0.220 | 0.229 | 0.448 |
| always VN | 24 | 0.291 | 0.296 | 0.527 |
| always SJ | 24 | 0.250 | 0.228 | 0.477 |
| always TL | 24 | 0.220 | 0.229 | 0.448 |

Regret of the no-extra-call map vs the best SELF-ONLY method (new def): mean 0.098.

### Mean regret by held-out model

| held-out | regret map1 | regret labelcheck | regret VN | regret agree | regret noextra (new) | regret noextra (old) |
|---|---|---|---|---|---|---|
| DeepSeek | 0.004 | 0.022 | 0.256 | 0.003 | 0.256 | 0.256 |
| GPT-4.1 | 0.004 | 0.024 | 0.195 | 0.004 | 0.235 | 0.235 |
| Llama8 | 0.002 | 0.004 | 0.405 | 0.001 | 0.264 | 0.264 |
| Opus | 0.018 | 0.016 | 0.013 | 0.042 | 0.013 | 0.013 |
| Q235 | 0.003 | 0.027 | 0.254 | 0.004 | 0.154 | 0.154 |
| Q30 | 0.008 | 0.013 | 0.312 | 0.001 | 0.225 | 0.225 |
| Sonnet | 0.015 | 0.026 | 0.070 | 0.006 | 0.070 | 0.070 |

## Without Llama8

### Scenario 'one extra call' (36 cells)

| policy | cells | mean regret | median | max |
|---|---|---|---|---|
| map: averaged score with B (one extra call) | 36 | 0.009 | 0.004 | 0.031 |
| label-check variant (100 labelled items) | 36 | 0.021 | 0.016 | 0.065 |
| always VN | 36 | 0.183 | 0.148 | 0.449 |
| always SJ | 30 | 0.172 | 0.187 | 0.376 |
| always TL | 18 | 0.205 | 0.224 | 0.386 |
| always agreement-only with B | 36 | 0.010 | 0.001 | 0.074 |

Same cells for every policy except TL (cells with SJ: 30):

| policy | cells | mean regret | median | max |
|---|---|---|---|---|
| map: averaged score with B (one extra call) | 30 | 0.007 | 0.002 | 0.025 |
| label-check variant (100 labelled items) | 30 | 0.022 | 0.018 | 0.065 |
| always VN | 30 | 0.217 | 0.232 | 0.449 |
| always SJ | 30 | 0.172 | 0.187 | 0.376 |
| always agreement-only with B | 30 | 0.004 | 0.000 | 0.027 |

### Scenario 'no extra call' (36 cells, oracle = best of all methods)

| policy | cells | mean regret | median | max |
|---|---|---|---|---|
| map: TL if not saturated (new def) else VN | 36 | 0.159 | 0.145 | 0.386 |
| same with OLD saturation (>= 0.9999) | 36 | 0.159 | 0.145 | 0.386 |
| always VN | 36 | 0.183 | 0.148 | 0.449 |
| always SJ | 30 | 0.172 | 0.187 | 0.376 |
| always TL | 18 | 0.205 | 0.224 | 0.386 |

Only cells where TL exists (18; TL picked by new-def map in 18, by old-def map in 18):

| policy | cells | mean regret | median | max |
|---|---|---|---|---|
| map: TL if not saturated (new def) else VN | 18 | 0.205 | 0.224 | 0.386 |
| same with OLD saturation (>= 0.9999) | 18 | 0.205 | 0.224 | 0.386 |
| always VN | 18 | 0.254 | 0.273 | 0.449 |
| always SJ | 18 | 0.209 | 0.203 | 0.376 |
| always TL | 18 | 0.205 | 0.224 | 0.386 |

Regret of the no-extra-call map vs the best SELF-ONLY method (new def): mean 0.087.

### Mean regret by held-out model

| held-out | regret map1 | regret labelcheck | regret VN | regret agree | regret noextra (new) | regret noextra (old) |
|---|---|---|---|---|---|---|
| DeepSeek | 0.004 | 0.023 | 0.256 | 0.003 | 0.256 | 0.256 |
| GPT-4.1 | 0.004 | 0.024 | 0.195 | 0.004 | 0.235 | 0.235 |
| Opus | 0.018 | 0.016 | 0.013 | 0.042 | 0.013 | 0.013 |
| Q235 | 0.003 | 0.027 | 0.254 | 0.004 | 0.154 | 0.154 |
| Q30 | 0.008 | 0.013 | 0.312 | 0.001 | 0.225 | 0.225 |
| Sonnet | 0.015 | 0.026 | 0.070 | 0.006 | 0.070 | 0.070 |

## Fitted parameters (training models only)

| held-out | theta new sat | theta old sat | B (training only) |
|---|---|---|---|
| GPT-4.1 | 0.975 | 0.975 | Opus |
| Sonnet | 0.900 | 0.900 | Opus |
| Opus | 0.900 | 0.900 | Sonnet |
| Q235 | 0.900 | 0.900 | Opus |
| Q30 | 0.900 | 0.900 | Opus |
| Llama8 | 0.900 | 0.900 | Opus |
| DeepSeek | 0.900 | 0.900 | Opus |

Without Llama8:

| held-out | theta new sat | theta old sat | B (training only) |
|---|---|---|---|
| GPT-4.1 | 0.975 | 0.975 | Opus |
| Sonnet | 0.900 | 0.900 | Opus |
| Opus | 0.900 | 0.900 | Sonnet |
| Q235 | 0.900 | 0.900 | Opus |
| Q30 | 0.900 | 0.900 | Opus |
| DeepSeek | 0.900 | 0.900 | Opus |

## Special case: held-out A = Opus (strongest model; B = Sonnet is weaker)

| dataset | B | accA | accB | VN | AUROC avg | AUROC agree | AUROC oracle | oracle | avg minus VN | avg minus oracle |
|---|---|---|---|---|---|---|---|---|---|---|
| sst2 | Sonnet | 0.974 | 0.968 | 0.900 | 0.909 | 0.901 | 0.938 | avg(Q235) | 0.009 | -0.028 |
| dynasent_r2 | Sonnet | 0.960 | 0.965 | 0.928 | 0.907 | 0.864 | 0.938 | avg(DeepSeek) | -0.021 | -0.031 |
| mnli | Sonnet | 0.935 | 0.927 | 0.911 | 0.905 | 0.882 | 0.924 | avg(Q235) | -0.006 | -0.019 |
| anli | Sonnet | 0.898 | 0.855 | 0.802 | 0.784 | 0.751 | 0.810 | avg(DeepSeek) | -0.019 | -0.026 |
| boolq | Sonnet | 0.913 | 0.922 | 0.846 | 0.840 | 0.816 | 0.846 | VN | -0.006 | -0.006 |
| winogrande | Sonnet | 0.980 | 0.958 | 0.824 | 0.835 | 0.824 | 0.835 | avg(Sonnet) | 0.011 | 0.000 |

Mean avg minus VN for Opus: -0.005; mean avg minus oracle -0.018.

## Per held-out model x dataset

| held-out | dataset | B | accA | accB | AUROC avg | AUROC labelcheck | P(use B) | pick noextra (new) | AUROC noextra (new) | pick noextra (old) | sat new | sat old | oracle | AUROC oracle | regret map1 | regret labelcheck | regret noextra (new) | VN | SJ | TL | AUROC agree |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GPT-4.1 | sst2 | Opus | 0.973 | 0.974 | 0.913 | 0.903 | 0.700 | TL | 0.804 | TL | 0.959 | 0.959 | avg(Q235) | 0.933 | 0.020 | 0.030 | 0.129 | 0.879 | 0.852 | 0.804 | 0.913 |
| GPT-4.1 | dynasent_r2 | Opus | 0.952 | 0.960 | 0.951 | 0.915 | 0.755 | TL | 0.719 | TL | 0.931 | 0.931 | agree(Opus) | 0.953 | 0.002 | 0.038 | 0.234 | 0.807 | 0.761 | 0.719 | 0.953 |
| GPT-4.1 | mnli | Opus | 0.897 | 0.935 | 0.949 | 0.945 | 0.970 | TL | 0.700 | TL | 0.928 | 0.928 | agree(Opus) | 0.950 | 0.001 | 0.004 | 0.250 | 0.832 | 0.740 | 0.700 | 0.950 |
| GPT-4.1 | anli | Opus | 0.851 | 0.898 | 0.887 | 0.879 | 0.965 | TL | 0.652 | TL | 0.892 | 0.892 | avg(Opus) | 0.887 | 0.000 | 0.008 | 0.235 | 0.659 | 0.686 | 0.652 | 0.882 |
| GPT-4.1 | boolq | Opus | 0.894 | 0.913 | 0.877 | 0.814 | 0.760 | TL | 0.601 | TL | 0.956 | 0.956 | agree(Opus) | 0.879 | 0.002 | 0.065 | 0.278 | 0.617 | 0.697 | 0.601 | 0.879 |
| GPT-4.1 | winogrande | Opus | 0.879 | 0.980 | 0.973 | 0.973 | 1.000 | TL | 0.689 | TL | 0.865 | 0.865 | agree(Opus) | 0.974 | 0.001 | 0.001 | 0.285 | 0.614 | 0.651 | 0.689 | 0.974 |
| Sonnet | sst2 | Opus | 0.968 | 0.974 | 0.930 | 0.928 | 0.865 | VN | 0.917 | VN |  |  | avg(Q235) | 0.950 | 0.020 | 0.022 | 0.033 | 0.917 | 0.926 |  | 0.923 |
| Sonnet | dynasent_r2 | Opus | 0.965 | 0.960 | 0.893 | 0.868 | 0.535 | VN | 0.838 | VN |  |  | agree(Opus) | 0.919 | 0.025 | 0.051 | 0.080 | 0.838 | 0.856 |  | 0.919 |
| Sonnet | mnli | Opus | 0.927 | 0.935 | 0.920 | 0.910 | 0.705 | VN | 0.884 | VN |  |  | avg(Q235) | 0.926 | 0.006 | 0.016 | 0.042 | 0.884 | 0.898 |  | 0.926 |
| Sonnet | anli | Opus | 0.855 | 0.898 | 0.868 | 0.866 | 0.965 | VN | 0.808 | VN |  |  | JBY-Opus | 0.879 | 0.011 | 0.013 | 0.071 | 0.808 | 0.823 |  | 0.879 |
| Sonnet | boolq | Opus | 0.922 | 0.913 | 0.815 | 0.798 | 0.450 | VN | 0.783 | VN |  |  | JBY-Opus | 0.836 | 0.021 | 0.039 | 0.053 | 0.783 | 0.799 |  | 0.826 |
| Sonnet | winogrande | Opus | 0.958 | 0.980 | 0.922 | 0.916 | 0.950 | VN | 0.789 | VN |  |  | agree(Opus) | 0.930 | 0.008 | 0.014 | 0.141 | 0.789 | 0.829 |  | 0.930 |
| Opus | sst2 | Sonnet | 0.974 | 0.968 | 0.909 | 0.904 | 0.445 | VN | 0.900 | VN |  |  | avg(Q235) | 0.938 | 0.028 | 0.034 | 0.038 | 0.900 |  |  | 0.901 |
| Opus | dynasent_r2 | Sonnet | 0.960 | 0.965 | 0.907 | 0.912 | 0.790 | VN | 0.928 | VN |  |  | avg(DeepSeek) | 0.938 | 0.031 | 0.027 | 0.010 | 0.928 |  |  | 0.864 |
| Opus | mnli | Sonnet | 0.935 | 0.927 | 0.905 | 0.909 | 0.435 | VN | 0.911 | VN |  |  | avg(Q235) | 0.924 | 0.019 | 0.016 | 0.013 | 0.911 |  |  | 0.882 |
| Opus | anli | Sonnet | 0.898 | 0.855 | 0.784 | 0.801 | 0.060 | VN | 0.802 | VN |  |  | avg(DeepSeek) | 0.810 | 0.026 | 0.008 | 0.007 | 0.802 |  |  | 0.751 |
| Opus | boolq | Sonnet | 0.913 | 0.922 | 0.840 | 0.842 | 0.770 | VN | 0.846 | VN |  |  | VN | 0.846 | 0.006 | 0.005 | 0.000 | 0.846 |  |  | 0.816 |
| Opus | winogrande | Sonnet | 0.980 | 0.958 | 0.835 | 0.826 | 0.160 | VN | 0.824 | VN |  |  | avg(Sonnet) | 0.835 | 0.000 | 0.010 | 0.011 | 0.824 |  |  | 0.824 |
| Q235 | sst2 | Opus | 0.976 | 0.974 | 0.932 | 0.918 | 0.605 | TL | 0.915 | TL | 0.762 | 0.762 | S1 | 0.932 | 0.001 | 0.015 | 0.017 | 0.896 | 0.865 | 0.915 | 0.920 |
| Q235 | dynasent_r2 | Opus | 0.929 | 0.960 | 0.956 | 0.939 | 0.935 | TL | 0.818 | TL | 0.615 | 0.613 | agree(Opus) | 0.971 | 0.016 | 0.033 | 0.154 | 0.694 | 0.739 | 0.818 | 0.971 |
| Q235 | mnli | Opus | 0.905 | 0.935 | 0.953 | 0.906 | 0.830 | TL | 0.768 | TL | 0.264 | 0.264 | avg(Opus) | 0.953 | 0.000 | 0.047 | 0.185 | 0.678 | 0.792 | 0.768 | 0.946 |
| Q235 | anli | Opus | 0.802 | 0.898 | 0.916 | 0.913 | 0.990 | TL | 0.660 | TL | 0.129 | 0.129 | avg(Opus) | 0.916 | 0.000 | 0.003 | 0.256 | 0.592 | 0.711 | 0.660 | 0.914 |
| Q235 | boolq | Opus | 0.909 | 0.913 | 0.851 | 0.793 | 0.645 | TL | 0.782 | TL | 0.590 | 0.590 | agree(Opus) | 0.855 | 0.004 | 0.062 | 0.073 | 0.687 | 0.661 | 0.782 | 0.855 |
| Q235 | winogrande | Opus | 0.825 | 0.980 | 0.983 | 0.983 | 1.000 | TL | 0.745 | TL | 0.207 | 0.207 | avg(Opus) | 0.983 | 0.000 | 0.000 | 0.239 | 0.540 | 0.738 | 0.745 | 0.983 |
| Q30 | sst2 | Opus | 0.947 | 0.974 | 0.968 | 0.965 | 0.970 | TL | 0.867 | TL | 0.815 | 0.815 | avg(Opus) | 0.968 | 0.000 | 0.004 | 0.101 | 0.847 | 0.814 | 0.867 | 0.963 |
| Q30 | dynasent_r2 | Opus | 0.869 | 0.960 | 0.982 | 0.982 | 1.000 | TL | 0.771 | TL | 0.773 | 0.773 | agree(Opus) | 0.984 | 0.002 | 0.002 | 0.213 | 0.641 | 0.664 | 0.771 | 0.984 |
| Q30 | mnli | Opus | 0.908 | 0.935 | 0.921 | 0.897 | 0.905 | TL | 0.839 | TL | 0.852 | 0.852 | agree(Opus) | 0.945 | 0.024 | 0.048 | 0.106 | 0.675 | 0.801 | 0.839 | 0.945 |
| Q30 | anli | Opus | 0.736 | 0.898 | 0.920 | 0.920 | 1.000 | TL | 0.607 | TL | 0.824 | 0.824 | agree(Opus) | 0.939 | 0.019 | 0.019 | 0.332 | 0.564 | 0.696 | 0.607 | 0.939 |
| Q30 | boolq | Opus | 0.851 | 0.913 | 0.915 | 0.910 | 0.985 | TL | 0.702 | TL | 0.872 | 0.872 | agree(Opus) | 0.916 | 0.001 | 0.005 | 0.214 | 0.601 | 0.692 | 0.702 | 0.916 |
| Q30 | winogrande | Opus | 0.627 | 0.980 | 0.991 | 0.991 | 1.000 | TL | 0.606 | TL | 0.418 | 0.418 | agree(Opus) | 0.992 | 0.001 | 0.001 | 0.386 | 0.543 | 0.615 | 0.606 | 0.992 |
| Llama8 | sst2 | Opus | 0.940 | 0.974 | 0.968 | 0.959 | 0.965 | TL | 0.818 | TL | 0.074 | 0.007 | avg(Opus) | 0.968 | 0.000 | 0.009 | 0.150 | 0.709 | 0.673 | 0.818 | 0.966 |
| Llama8 | dynasent_r2 | Opus | 0.852 | 0.960 | 0.981 | 0.981 | 1.000 | TL | 0.736 | TL | 0.042 | 0.000 | agree(Opus) | 0.985 | 0.004 | 0.004 | 0.250 | 0.638 | 0.672 | 0.736 | 0.985 |
| Llama8 | mnli | Opus | 0.713 | 0.935 | 0.985 | 0.985 | 1.000 | TL | 0.760 | TL | 0.005 | 0.000 | avg(Opus) | 0.985 | 0.000 | 0.000 | 0.225 | 0.581 | 0.610 | 0.760 | 0.984 |
| Llama8 | anli | Opus | 0.639 | 0.898 | 0.943 | 0.943 | 1.000 | TL | 0.653 | TL | 0.002 | 0.000 | agree(Opus) | 0.951 | 0.008 | 0.008 | 0.297 | 0.424 | 0.509 | 0.653 | 0.951 |
| Llama8 | boolq | Opus | 0.819 | 0.913 | 0.935 | 0.933 | 0.995 | TL | 0.725 | TL | 0.003 | 0.000 | agree(Opus) | 0.937 | 0.002 | 0.004 | 0.212 | 0.535 | 0.598 | 0.725 | 0.937 |
| Llama8 | winogrande | Opus | 0.543 | 0.980 | 0.993 | 0.993 | 1.000 | TL | 0.545 | TL | 0.001 | 0.000 | agree(Opus) | 0.993 | 0.000 | 0.000 | 0.448 | 0.502 | 0.516 | 0.545 | 0.993 |
| DeepSeek | sst2 | Opus | 0.963 | 0.974 | 0.940 | 0.921 | 0.805 | VN | 0.842 | VN |  |  | avg(Q235) | 0.945 | 0.005 | 0.024 | 0.103 | 0.842 | 0.859 |  | 0.939 |
| DeepSeek | dynasent_r2 | Opus | 0.938 | 0.960 | 0.966 | 0.945 | 0.915 | VN | 0.729 | VN |  |  | avg(Opus) | 0.966 | 0.000 | 0.020 | 0.236 | 0.729 | 0.799 |  | 0.961 |
| DeepSeek | mnli | Opus | 0.905 | 0.935 | 0.944 | 0.905 | 0.890 | VN | 0.593 | VN |  |  | agree(Opus) | 0.950 | 0.006 | 0.044 | 0.357 | 0.593 | 0.731 |  | 0.950 |
| DeepSeek | anli | Opus | 0.809 | 0.898 | 0.920 | 0.918 | 0.995 | VN | 0.562 | VN |  |  | avg(Opus) | 0.920 | 0.000 | 0.002 | 0.358 | 0.562 | 0.741 |  | 0.912 |
| DeepSeek | boolq | Opus | 0.893 | 0.913 | 0.868 | 0.839 | 0.795 | VN | 0.729 | VN |  |  | agree(Opus) | 0.878 | 0.011 | 0.039 | 0.149 | 0.729 | 0.684 |  | 0.878 |
| DeepSeek | winogrande | Opus | 0.780 | 0.980 | 0.985 | 0.985 | 1.000 | VN | 0.656 | VN |  |  | agree(Opus) | 0.986 | 0.001 | 0.001 | 0.330 | 0.656 | 0.725 |  | 0.986 |

## What is circular

Not circular: B (chosen from training models' accuracies only), theta (fitted on training models only), saturation itself (label-free). 
Circular or optimistic:
- The label-check variant uses A's and B's labels on a 100-item sample, and the 100 items come from the same items used to compute the AUROCs (the AUROC is computed on all items, so the sample overlaps the evaluation set); the point is the cost of a noisy check, not an unbiased test.
- Oracle = max over ~15 noisy AUROCs computed on the same items, so regret is overstated for every policy (selection bias for the oracle); the averaged and agreement scores with every B are in the oracle, which makes them look close to it.
- The map's structure (averaged score recommended, saturation re-defined after the Llama8 failure of the old rule, which was seen in the first LOMO) was designed after looking at all models including the held-out one; LOMO only checks the fitted numbers (theta, B). The new saturation definition in particular was chosen because of Llama8's endpoint ceiling.
- Seven models (4 with TL), 6 datasets, items shared by models: cells are not independent. With Opus the dominant partner for all other models, choosing B among the training models is trivial for 6 of 7 held-out models.
- Accuracy on the common items is used for the label-check and in Task-2-style gap analyses; the 'strongest model' ranking uses accuracy on the 4 shared datasets of the training models, which includes labels of the training models but never of the held-out one.
