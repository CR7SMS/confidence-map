# Safe to Ctrl+C the old sequential run and restart this script: finished items are cached and skipped.
# Self-consistency baseline (k=5, temperature 1.0) on the open DeepInfra models, sync calls.
# RUN ONLY AFTER scripts\run_open_models_fill.ps1 HAS FINISHED (it is still adding cached spend and DeepSeek
# boolq/winogrande VN; this script reads the cumulative spend once at start). Resumable: finished items are cached.
#   cd C:\Users\melvi\Documents\GitHub\confidence-map
#   powershell -ExecutionPolicy Bypass -File scripts\run_sc_open_models.ps1
# Estimated new spend ~$3.5 (Qwen3-235B 0.75, Qwen3-30B 0.92, Llama-8B 0.13, DeepSeek-V3.2 ~1.65 incl. boolq/winogrande).
Set-Location "C:\Users\melvi\Documents\GitHub\confidence-map"
$py = ".\.venv\Scripts\python.exe"
$estimate = 3.5
# harness.run's --budget-usd is CUMULATIVE over all cached spend: current total + estimate + $3 slack.
$spent = [double](& $py -c "from pathlib import Path; from harness import pricing; print(pricing.total_paid_spend(Path('cache')))")
$budget = [math]::Ceiling($spent + $estimate + 3)
Write-Host "cached spend so far `$$spent -> --budget-usd $budget"

$step = 0; $nsteps = 24
$tasks6 = "sst2","dynasent_r2","mnli","anli","boolq","winogrande"
$open = "deepinfra/Qwen/Qwen3-235B-A22B-Instruct-2507","deepinfra/Qwen/Qwen3-30B-A3B","deepinfra/meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo"
foreach ($t in $tasks6) {
  foreach ($m in $open) {
    $step++; Write-Host "$(Get-Date -Format HH:mm:ss) [$step/$nsteps] self_consistency $t $m"
    & $py -m harness.run --task $t --method self_consistency --model $m --samples 5 --sample-temperature 1.0 --n 1000 --workers 8 --budget-usd $budget
  }
}
# DeepSeek-V3.2: boolq/winogrande only make sense if its verbalized_numeric exists (they are comparable cells);
# the fill script creates it. Remove the last two names to skip them.
foreach ($t in "sst2","dynasent_r2","mnli","anli","boolq","winogrande") {
  $step++; Write-Host "$(Get-Date -Format HH:mm:ss) [$step/$nsteps] self_consistency $t DeepSeek"
  & $py -m harness.run --task $t --method self_consistency --model deepinfra/deepseek-ai/DeepSeek-V3.2 --samples 5 --sample-temperature 1.0 --n 1000 --workers 8 --budget-usd $budget
}
Write-Host "$(Get-Date -Format HH:mm:ss) ALL DONE"
