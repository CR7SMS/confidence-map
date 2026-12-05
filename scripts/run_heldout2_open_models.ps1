# Held-out test 2 (preregistration/preregistration_heldout2.md; run only AFTER the pre-registration commit): the 4 open DeepInfra
# models on the 12 new tasks, n=1000 seed 0 (truthfulqa_bin has 790 items, pubmedqa 890, implicature 716: all of
# them), sync calls, 8 workers.
#   VN (verbalized_numeric) for all 4; TL (token_logprobs) for Qwen3-235B, Qwen3-30B, Llama-3.1-8B (the models with
#   logprobs, as on the 9 existing datasets; not DeepSeek); SJ (llm_judge) for all 4, after that model's VN on that task.
# Resumable: finished items are cached and skipped; Ctrl+C and rerun is safe.
#   cd C:\Users\melvi\Documents\GitHub\confidence-map
#   powershell -ExecutionPolicy Bypass -File scripts\run_heldout2_open_models.ps1
# Estimated new spend ~$5.26 (list price) from measured tokens of the same models' VN/TL/SJ records on the 9 existing
# datasets, scaled by the new tasks' prompt lengths (Q235 1.36, Q30 1.64, Llama8 0.22, DeepSeek 2.04);
# python -m analysis.heldout2_costs, preregistration/heldout2_plan.md.
Set-Location "C:\Users\melvi\Documents\GitHub\confidence-map"
$py = ".\.venv\Scripts\python.exe"
$estimate = 5.26
# harness.run's --budget-usd is CUMULATIVE over all cached spend (list price): current total + this estimate + $60
# slack, because the OpenAI/Anthropic batch jobs running in parallel add their (list-price) spend to the same total
# (gpt-4.1 + Sonnet ~ $72 at list price, i.e. ~$36 billed at Batch price; the slack only has to cover what they add
# while this script is still running).
$spent = [double](& $py -c "from pathlib import Path; from harness import pricing; print(pricing.total_paid_spend(Path('cache')))")
$budget = [math]::Ceiling($spent + $estimate + 60)
Write-Host "cached spend so far `$$spent -> --budget-usd $budget"

$tasks = "csqa2","bbh_binary","ethics_cm","citizenship","truthfulqa_bin","pubmedqa","legal_diversity","halueval_dialog","processbench","cladder","implicature","dynahate"
$open4 = "deepinfra/Qwen/Qwen3-235B-A22B-Instruct-2507","deepinfra/Qwen/Qwen3-30B-A3B","deepinfra/meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo","deepinfra/deepseek-ai/DeepSeek-V3.2"
$tl3 = "deepinfra/Qwen/Qwen3-235B-A22B-Instruct-2507","deepinfra/Qwen/Qwen3-30B-A3B","deepinfra/meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo"
$steps = @()
foreach ($t in $tasks) {
  foreach ($m in $open4) { $steps += ,@($t, "verbalized_numeric", $m) }
  foreach ($m in $tl3)   { $steps += ,@($t, "token_logprobs", $m) }
  foreach ($m in $open4) { $steps += ,@($t, "llm_judge", $m) }   # needs that model's VN on $t: queued after it
}
$nsteps = $steps.Count  # 12 x (4 + 3 + 4) = 132
$step = 0
foreach ($s in $steps) {
  $step++
  Write-Host "$(Get-Date -Format HH:mm:ss) [$step/$nsteps] $($s[1]) $($s[0]) $($s[2])"
  & $py -m harness.run --task $s[0] --method $s[1] --model $s[2] --n 1000 --seed 0 --workers 8 --budget-usd $budget
}
Write-Host "$(Get-Date -Format HH:mm:ss) ALL DONE"
