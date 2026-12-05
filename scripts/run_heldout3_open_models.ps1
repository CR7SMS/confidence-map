# Held-out test 3 (preregistration/preregistration_heldout3.md; run only AFTER the pre-registration commit): the 4 open DeepInfra
# models on the 12 new tasks, n=1000 seed 0 (equibench has 974 items, scitab 868: all of them), sync calls, 8 workers.
#   VN (verbalized_numeric) for all 4; TL (token_logprobs) for Qwen3-235B, Qwen3-30B, Llama-3.1-8B (the models with
#   logprobs, as on the earlier datasets; not DeepSeek); SJ (llm_judge) for all 4, after that model's VN on that task.
# Resumable: finished items are cached and skipped; Ctrl+C and rerun is safe.
#   cd C:\Users\melvi\Documents\GitHub\confidence-map
#   powershell -ExecutionPolicy Bypass -File scripts\run_heldout3_open_models.ps1
# Estimated new spend ~$6.65 (list price) from measured tokens of the same models' VN/TL/SJ records on the 21 datasets
# already run, scaled by the new tasks' prompt lengths (Q235 1.70, Q30 2.05, Llama8 0.28, DeepSeek 2.63);
# python -m analysis.heldout3_costs, preregistration/heldout3_plan.md.
Set-Location "C:\Users\melvi\Documents\GitHub\confidence-map"
$py = ".\.venv\Scripts\python.exe"
$estimate = 6.65
# harness.run's --budget-usd is CUMULATIVE over all cached spend (list price): current total + this estimate + $60
# slack, because the OpenAI/Anthropic batch jobs running in parallel add their (list-price) spend to the same total
# (gpt-4.1 + Sonnet ~ $97 at list price, i.e. ~$48.5 billed at Batch price; the slack only has to cover what they add
# while this script is still running; if the guard stops a step, rerun the script: the budget is recomputed at start).
$spent = [double](& $py -c "from pathlib import Path; from harness import pricing; print(pricing.total_paid_spend(Path('cache')))")
$budget = [math]::Ceiling($spent + $estimate + 60)
Write-Host "cached spend so far `$$spent -> --budget-usd $budget"

$tasks = "proofwriter","logicbench","privacy_qa","medec","bigtom","xcopa","tabfact","equibench","selfaware","scitab","hc3","supply_chain"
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
