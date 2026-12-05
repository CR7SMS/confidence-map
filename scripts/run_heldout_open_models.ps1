# Held-out Peer Check test (preregistration/preregistration_heldout.md, pre-registered in commit 2bc3ca8): the 4 open DeepInfra
# models on the 3 held-out tasks (paws, strategyqa, fever), n=1000 seed 0, sync calls, 8 workers.
#   VN (verbalized_numeric) for all 4; TL (token_logprobs) for Qwen3-235B, Qwen3-30B, Llama-3.1-8B (the models with
#   logprobs, as on the original six; not DeepSeek); SJ (llm_judge) for all 4, after that model's VN on that task.
# Resumable: finished items are cached and skipped; Ctrl+C and rerun is safe.
#   cd C:\Users\melvi\Documents\GitHub\confidence-map
#   powershell -ExecutionPolicy Bypass -File scripts\run_heldout_open_models.ps1
# Estimated new spend ~$1.01 from measured tokens of the same models' VN/TL/SJ records on the six original tasks
# (Q235 0.28, Q30 0.32, Llama8 0.04, DeepSeek 0.37); see preregistration/heldout_plan.md.
Set-Location "C:\Users\melvi\Documents\GitHub\confidence-map"
$py = ".\.venv\Scripts\python.exe"
$estimate = 1.01
# harness.run's --budget-usd is CUMULATIVE over all cached spend: current total + estimate + $2 slack.
$spent = [double](& $py -c "from pathlib import Path; from harness import pricing; print(pricing.total_paid_spend(Path('cache')))")
$budget = [math]::Ceiling($spent + $estimate + 45)  # +45: the OpenAI/Anthropic batch jobs running in parallel add list-price spend to the same total (~$33 list)
Write-Host "cached spend so far `$$spent -> --budget-usd $budget"

$tasks = "paws","strategyqa","fever"
$open4 = "deepinfra/Qwen/Qwen3-235B-A22B-Instruct-2507","deepinfra/Qwen/Qwen3-30B-A3B","deepinfra/meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo","deepinfra/deepseek-ai/DeepSeek-V3.2"
$tl3 = "deepinfra/Qwen/Qwen3-235B-A22B-Instruct-2507","deepinfra/Qwen/Qwen3-30B-A3B","deepinfra/meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo"
$steps = @()
foreach ($t in $tasks) {
  foreach ($m in $open4) { $steps += ,@($t, "verbalized_numeric", $m) }
  foreach ($m in $tl3)   { $steps += ,@($t, "token_logprobs", $m) }
  foreach ($m in $open4) { $steps += ,@($t, "llm_judge", $m) }   # needs that model's VN on $t: queued after it
}
$nsteps = $steps.Count  # 3 x (4 + 3 + 4) = 33
$step = 0
foreach ($s in $steps) {
  $step++
  Write-Host "$(Get-Date -Format HH:mm:ss) [$step/$nsteps] $($s[1]) $($s[0]) $($s[2])"
  & $py -m harness.run --task $s[0] --method $s[1] --model $s[2] --n 1000 --seed 0 --workers 8 --budget-usd $budget
}
Write-Host "$(Get-Date -Format HH:mm:ss) ALL DONE"
