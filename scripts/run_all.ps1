<#
.SYNOPSIS
    Pipeline complet ArStemLLM : préparation -> entraînement -> calibration -> évaluation.
.DESCRIPTION
    Enchaîne les 4 étapes du projet depuis la racine du dépôt.
    Exemples :
      .\scripts\run_all.ps1
      .\scripts\run_all.ps1 -UseCpu -MaxValSamples 300 -MaxTestSamples 300
#>

param(
    [switch]$SkipPrepare,
    [switch]$UseCpu,
    [int]$MaxTrainSamples = 0,
    [int]$Epochs = 3,
    [int]$MaxValSamples = 1000,
    [int]$MaxTestSamples = 1000
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

function Invoke-Step {
    param(
        [string]$Title,
        [string[]]$CommandArgs
    )
    Write-Host ""
    Write-Host "============================================================" -ForegroundColor Cyan
    Write-Host "  $Title" -ForegroundColor Cyan
    Write-Host "============================================================" -ForegroundColor Cyan
    & python @CommandArgs
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[ERREUR] L'étape '$Title' a échoué (code $LASTEXITCODE)." -ForegroundColor Red
        exit $LASTEXITCODE
    }
    Write-Host "[OK] $Title terminé." -ForegroundColor Green
}

if (-not $SkipPrepare) {
    Invoke-Step -Title "1/4 Préparation des données (split 90/5/5 + affixes)" -CommandArgs @("src/prepare_data.py")
} else {
    Write-Host "[INFO] Étape 1/4 ignorée (-SkipPrepare)." -ForegroundColor Yellow
}

if ($UseCpu) {
    Write-Host "[INFO] Mode -UseCpu actif : entraînement QLoRA ignoré (simulation mock pour calibration et évaluation)." -ForegroundColor Yellow
    Invoke-Step -Title "3/4 Calibration du seuil probabiliste (mode CPU)" -CommandArgs @(
        "src/calibrate_threshold.py", "--use_cpu", "--max_val_samples", "$MaxValSamples"
    )
    Invoke-Step -Title "4/4 Évaluation par ablation (mode CPU)" -CommandArgs @(
        "src/evaluate.py", "--use_cpu", "--max_test_samples", "$MaxTestSamples"
    )
} else {
    $trainArgs = @("src/train.py", "--epochs", "$Epochs")
    if ($MaxTrainSamples -gt 0) {
        $trainArgs += @("--max_train_samples", "$MaxTrainSamples")
    }
    Invoke-Step -Title "2/4 Entraînement QLoRA (Qwen2.5-1.5B-Instruct)" -CommandArgs $trainArgs

    Invoke-Step -Title "3/4 Calibration du seuil probabiliste" -CommandArgs @(
        "src/calibrate_threshold.py", "--max_val_samples", "$MaxValSamples"
    )

    Invoke-Step -Title "4/4 Évaluation par ablation (5 configurations)" -CommandArgs @(
        "src/evaluate.py", "--max_test_samples", "$MaxTestSamples"
    )
}

Write-Host ""
Write-Host "Pipeline ArStemLLM terminé avec succès ! Lancez l'interface : streamlit run app.py" -ForegroundColor Green
