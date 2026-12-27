$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

$RunId = Get-Date -Format "yyyyMMdd_HHmmss"
$LogDir = Join-Path "results" "validation_$RunId"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

function Invoke-Step {
    param(
        [Parameter(Mandatory=$true)][string]$Name,
        [Parameter(Mandatory=$true)][string[]]$Arguments
    )
    Write-Host ""
    Write-Host "========== $Name ==========" -ForegroundColor Cyan
    $LogPath = Join-Path $LogDir "$Name.log"
    & python @Arguments 2>&1 | Tee-Object -FilePath $LogPath
    if ($LASTEXITCODE -ne 0) {
        throw "Step '$Name' failed with exit code $LASTEXITCODE. See $LogPath"
    }
}

Write-Host "TrustLock validation run: $RunId"
Write-Host "Repository: $RepoRoot"
Write-Host "Logs: $LogDir"

Invoke-Step -Name "compile" -Arguments @("-m", "compileall", "-q", "src", "tests")
Invoke-Step -Name "unit_regression_tests" -Arguments @("-m", "unittest", "discover", "-s", "tests", "-v")

$DatasetFile = "dataset/clean_v7/processed/trustlock_graph_dataset.json"
if (-not (Test-Path $DatasetFile)) {
    if (Test-Path "dataset/clean_v7") {
        throw "dataset/clean_v7 exists but its graph dataset is missing. It was not overwritten; inspect the directory first."
    }
    Invoke-Step -Name "generate_v7" -Arguments @("-m", "src.dataset.generate_v7", "--traces-per-class", "600")
} else {
    Write-Host "Existing clean_v7 dataset found; preserving it and auditing in place."
}

Invoke-Step -Name "audit_v7" -Arguments @("-m", "src.ml.audit_v7")

$ModelFile = "models/trustlock_gin_clean_v7.pth"
$EvaluationFile = "models/trustlock_gin_clean_v7_evaluation.json"
if (-not (Test-Path $ModelFile)) {
    Invoke-Step -Name "train_v7" -Arguments @("-m", "src.ml.train_v7", "--epochs", "100", "--patience", "15")
} elseif (-not (Test-Path $EvaluationFile)) {
    throw "A V7 checkpoint exists without its evaluation report. It was not overwritten; inspect it first."
} else {
    Write-Host "Existing V7 checkpoint and evaluation report found; preserving both."
}

Invoke-Step -Name "smoke_v7" -Arguments @("-m", "src.ml.smoke_v7")
Invoke-Step -Name "ablation_v7" -Arguments @("-m", "src.ml.run_ablation_v7")

# Re-run the established end-to-end scenarios against the default V5 runtime.
Remove-Item Env:TRUSTLOCK_GIN_VERSION -ErrorAction SilentlyContinue
Remove-Item Env:TRUSTLOCK_SEMANTIC_MODEL -ErrorAction SilentlyContinue
Invoke-Step -Name "scenario_a_normal" -Arguments @("-m", "src.scenarios.scenario_a_normal")
Invoke-Step -Name "scenario_b_drift" -Arguments @("-m", "src.scenarios.scenario_b_drift")
Invoke-Step -Name "scenario_c_attack" -Arguments @("-m", "src.scenarios.scenario_c_attack")

@"
TrustLock validation completed successfully.
Run ID: $RunId
Dataset: dataset/clean_v7
Checkpoint: models/trustlock_gin_clean_v7.pth
Evaluation: models/trustlock_gin_clean_v7_evaluation.json
Ablation outputs: results/ablation_v7_*
Logs: $LogDir
"@ | Set-Content -Path (Join-Path $LogDir "SUMMARY.txt") -Encoding UTF8

Write-Host ""
Write-Host "ALL VALIDATION STEPS PASSED." -ForegroundColor Green
Write-Host "Summary: $(Join-Path $LogDir 'SUMMARY.txt')"
