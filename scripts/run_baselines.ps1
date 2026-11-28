# Runs the plain-prompt baselines on data\eval.jsonl, one model after another.
# Finished models (results\<name>.json exists) are skipped, so it is safe to re-run.
# Usage (venv active):  .\scripts\run_baselines.ps1

$models = @(
    @("Qwen/Qwen3-0.6B",   "qwen3-0.6b"),
    @("Qwen/Qwen3.5-0.8B", "qwen35-0.8b"),
    @("Qwen/Qwen3-1.7B",   "qwen3-1.7b"),
    @("Qwen/Qwen3.5-2B",   "qwen35-2b"),
    @("Qwen/Qwen3-4B",     "qwen3-4b"),
    @("Qwen/Qwen3.5-4B",   "qwen35-4b")
)

foreach ($m in $models) {
    $id = $m[0]; $name = $m[1]
    if (Test-Path "results\$name.json") { Write-Host "skip $name (done)"; continue }
    Write-Host "=== $id ==="
    python -m slm_extract.evaluate --model $id --name $name --batch-size 8
    if ($LASTEXITCODE -ne 0) { Write-Host "FAILED $id, continuing"; }
}
Write-Host "done"
