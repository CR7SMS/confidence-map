# Safe to Ctrl+C the old sequential run and restart this script: finished items are cached and skipped.
# Open-model second-sample control (vn_resample) + DeepSeek BoolQ/Winogrande fill.
# Resumable: finished items are cached, so rerunning skips them. Run from a normal PowerShell window:
#   cd C:\Users\melvi\Documents\GitHub\confidence-map
#   powershell -ExecutionPolicy Bypass -File scripts\run_open_models_fill.ps1
Set-Location "C:\Users\melvi\Documents\GitHub\confidence-map"
$py = ".\.venv\Scripts\python.exe"
$budget = 225   # harness.run's budget is CUMULATIVE over all cached spend (list prices; ~$189 at 2026-11-28 + GPT-4.1 self-consistency ~$14 list + this script ~$2 + slack)

# backup the results file once before writing
$b = "results_backup_$(Get-Date -Format yyyyMMdd_HHmmss)"
New-Item -ItemType Directory -Force "$env:TEMP\$b" | Out-Null
Copy-Item results\* "$env:TEMP\$b"
Write-Host "results backed up to $env:TEMP\$b"

$step = 0; $nsteps = 30
# 1) second-sample control on the open models
foreach ($t in "sst2","dynasent_r2","mnli","anli","boolq","winogrande") {
  foreach ($m in "deepinfra/Qwen/Qwen3-235B-A22B-Instruct-2507","deepinfra/Qwen/Qwen3-30B-A3B","deepinfra/meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo") {
    $step++; Write-Host "$(Get-Date -Format HH:mm:ss) [$step/$nsteps] vn_resample $t $m"
    & $py -m harness.run --task $t --method vn_resample --model $m --n 1000 --workers 8 --budget-usd $budget
  }
}
foreach ($t in "sst2","dynasent_r2","mnli","anli") {
  $step++; Write-Host "$(Get-Date -Format HH:mm:ss) [$step/$nsteps] vn_resample $t DeepSeek"
  & $py -m harness.run --task $t --method vn_resample --model deepinfra/deepseek-ai/DeepSeek-V3.2 --n 1000 --workers 8 --budget-usd $budget
}

# 2) DeepSeek fill: BoolQ and Winogrande (VN first; the others reuse its answers)
foreach ($m in "verbalized_numeric","llm_judge","adversarial","vn_resample") {
  foreach ($t in "boolq","winogrande") {
    $step++; Write-Host "$(Get-Date -Format HH:mm:ss) [$step/$nsteps] DeepSeek $m $t"
    & $py -m harness.run --task $t --method $m --model deepinfra/deepseek-ai/DeepSeek-V3.2 --n 1000 --workers 8 --budget-usd $budget
  }
}
Write-Host "$(Get-Date -Format HH:mm:ss) ALL DONE"
