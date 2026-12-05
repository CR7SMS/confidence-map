# reports/tables: regeneration and cross-check

`python -m analysis.paper_tables` rebuilds every file here from `results/predictions.parquet` (read only, no API calls). Files: `auroc.md` (A), `cost.md` (B), `tl_saturation.md` (C), `second_opinion_pairs_long.md` and `second_opinion_pairs_summary.md` (task 2), `map_lomo.md` (task 3), `tl_sat_ci.md` (task 4).

Run selection: run_id must match `__n(?:1000|480)_seed0$`, latest timestamp per (task, method, model), duplicate item_ids dropped. AUROC drops items with missing confidence (PT-BC has some). Tolerance for 'match': 0.0011 (rounding of 3-decimal tables).

## Cross-check against reports/*.md

294 numbers compared, 282 match, 12 do not.

### Mismatches

| source | what | paper | mine |
|---|---|---|---|
| gpt41_binary.md | GPT-4.1 winogrande S1 acc | 0.880 | 0.887 |
| gpt41_binary.md | GPT-4.1 winogrande S1 AUROC | 0.701 | 0.681 |
| gpt41_binary.md | GPT-4.1 winogrande VN acc | 0.861 | 0.879 |
| gpt41_binary.md | GPT-4.1 winogrande VN AUROC | 0.618 | 0.614 |
| gpt41_binary.md | GPT-4.1 winogrande PT-BC acc | 0.861 | 0.879 |
| gpt41_binary.md | GPT-4.1 winogrande PT-BC AUROC | 0.586 | 0.615 |
| gpt41_binary.md | GPT-4.1 winogrande SJ acc | 0.861 | 0.879 |
| gpt41_binary.md | GPT-4.1 winogrande SJ AUROC | 0.661 | 0.651 |
| gpt41_binary.md | GPT-4.1 winogrande ADV acc | 0.861 | 0.879 |
| gpt41_binary.md | GPT-4.1 winogrande ADV AUROC | 0.794 | 0.791 |
| gpt41_binary.md | GPT-4.1 winogrande XJ acc | 0.861 | 0.879 |
| gpt41_binary.md | GPT-4.1 winogrande XJ AUROC | 0.656 | 0.650 |

### Which is right (interpretation)

- All 12 mismatches are the GPT-4.1 **winogrande** rows (S1, VN, PT-BC, SJ, ADV, XJ; accuracy and AUROC) of `reports/gpt41_binary.md`. That table predates the Winogrande option-text fix (`reports/free_checks.md` section (b)): it shows VN acc 0.861 / AUROC 0.618, while the regenerated data give VN acc 0.879 / AUROC 0.614. The regenerated numbers are right: they equal the post-fix values stated in `free_checks.md` (VN .879/.614, PT-BC .615, SJ .651, ADV .791, XJ .650, S1 .681) and the Winogrande column of `adv_cost_ablation.md`. `gpt41_binary.md` winogrande rows (and its spend line, which was not checked) are stale; its other 72 acc/AUROC rows, incl. winogrande TL, match.
- Everything else matches within rounding: `tl_saturation.md` per-cell acc, TL AUROC, sat>=.9999 and wrong>=.9999 for all 24 binary cells (4 models x 6 datasets); `adv_cost_ablation.md` AUROC table (VN, SJ, ADV, MRG, TOPK) and token counts / $ per 1k (the paper rounds tokens to integers, so $ matches within 0.006); `sonnet55_results.md` accuracy, VN/SJ AUROC, agreement rates, JBY AUROC, ctlB, Opus VN, ctlB (Opus on Sonnet), GPT-4.1-judge and Opus-judge AUROCs.
- Not cross-checked: `tl_saturation.md` model-mean rows (they average over 8 tasks incl. banking77/clinc150, Table C averages the 6 binary tasks: GPT-4.1 .922 both, Q235 .427 vs .449, Q30 .759 vs .724) and the banking77/clinc150 rows (not binary).
- Missing confidences are dropped from AUROC (GPT-4.1 PT-BC mnli 88 missing; Q235 VN has 5 on anli/mnli, Q30 SJ up to 35 on anli); `n_scored` in `auroc.md` long table shows the count.
- `cost.md`: usage for judge methods whose reply was re-used (JBY-*, answer-agreement items) is counted as stored, i.e. as if every judge call were paid, so JBY cost is an upper bound on what was actually billed.


