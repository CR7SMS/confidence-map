# Held-out test 3, ADDED descriptive baseline (not part of the pre-registration): vn_resample (one extra VN call on
# the answerer itself at T=1, the same-call-budget control for the peer's one extra call) for the 4 open DeepInfra
# models on the 12 test-3 tasks, n=1000 seed 0, sync calls, 8 workers. Needs that model's VN cached (it is).
# Resumable: finished items are cached and skipped; Ctrl+C and rerun is safe.
#   cd C:\Users\melvi\Documents\GitHub\confidence-map
#   powershell -ExecutionPolicy Bypass -File scripts\run_heldout3_resample_open.ps1
# Estimated new spend ~$2.2 (list price) = the VN rows of python -m analysis.heldout3_costs.
Set-Location "C:\Users\melvi\Documents\GitHub\confidence-map"
$py = ".\.venv\Scripts\python.exe"
$estimate = 2.25
# --budget-usd is CUMULATIVE over all cached spend (list price): current total + estimate + $60 slack for the
# parallel gpt-4.1 / Sonnet resample batch jobs (~$32 at list price). If the guard stops a step, rerun the script.
$spent = [double](& $py -c "from pathlib import Path; from harness import pricing; print(pricing.total_paid_spend(Path('cache')))")
$budget = [math]::Ceiling($spent + $estimate + 60)
Write-Host "cached spend so far `$$spent -> --budget-usd $budget"

$tasks = "proofwriter","logicbench","privacy_qa","medec","bigtom","xcopa","tabfact","equibench","selfaware","scitab","hc3","supply_chain"
$open4 = "deepinfra/Qwen/Qwen3-235B-A22B-Instruct-2507","deepinfra/Qwen/Qwen3-30B-A3B","deepinfra/meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo","deepinfra/deepseek-ai/DeepSeek-V3.2"
$steps = @()
foreach ($t in $tasks) { foreach ($m in $open4) { $steps += ,@($t, $m) } }
$nsteps = $steps.Count  # 48
$step = 0
foreach ($s in $steps) {
  $step++
  Write-Host "$(Get-Date -Format HH:mm:ss) [$step/$nsteps] vn_resample $($s[0]) $($s[1])"
  & $py -m harness.run --task $s[0] --method vn_resample --model $s[1] --n 1000 --seed 0 --workers 8 --budget-usd $budget
}
Write-Host "$(Get-Date -Format HH:mm:ss) ALL DONE"
