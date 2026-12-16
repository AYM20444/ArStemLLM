<#
.SYNOPSIS
    Pipeline complet ArStemLLM : prepare_data -> train -> build_vocab -> evaluate.
.DESCRIPTION
    Enchaîne les 4 étapes du projet depuis la racine du dépôt :
      1. Préparation des données (src/prepare_data.py)
      2. Entraînement QLoRA (src/train.py)
      3. Construction du vocabulaire des stems (src/build_vocab.py)
      4. Évaluation des 3 configurations (src/evaluate.py)
    Exemples :
      .\scripts\run_all.ps1
      .\scripts\run_all.ps1 -SkipPrepare -UseCpu -MaxTestSamples 300
#>

param(
    [switch]$SkipPrepare,
    [switch]$UseCpu,
    [int]$MaxTrainSamples = 0,
    [int]$Epochs = 3,
    [int]$MaxTestSamples = 1000,
    [int]$BatchSize = 24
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

# Étape 1 : Nettoyage du TSV, split 90/5/5 (seed=42) et extraction des affixes
if (-not $SkipPrepare) {
    Invoke-Step -Title "1/4 Préparation des données (split 90/5/5 + affixes)" -CommandArgs @("src/prepare_data.py")
} else {
    Write-Host "[INFO] Étape 1/4 ignorée (-SkipPrepare)." -ForegroundColor Yellow
}

# Étape 2 : Fine-tuning QLoRA 4 bits sur GPU (ignoré si -UseCpu est actif)
if ($UseCpu) {
    Write-Host "[INFO] Mode -UseCpu actif : entraînement QLoRA ignoré (mode démo CPU pour l'évaluation)." -ForegroundColor Yellow
} else {
    $trainArgs = @("src/train.py", "--epochs", "$Epochs")
    if ($MaxTrainSamples -gt 0) {
        $trainArgs += @("--max_train_samples", "$MaxTrainSamples")
    }
    Invoke-Step -Title "2/4 Entraînement QLoRA (Qwen2.5-1.5B-Instruct)" -CommandArgs $trainArgs
}

# Étape 3 : Construction du vocabulaire complet des stems depuis data/train.jsonl
Invoke-Step -Title "3/4 Construction du vocabulaire des stems (train.jsonl -> config/vocab_stems.txt)" -CommandArgs @(
    "src/build_vocab.py"
)

# Étape 4 : Benchmark comparatif des 3 configurations (Baseline / LLM seul / LLM + filtre vocabulaire)
if ($UseCpu) {
    Invoke-Step -Title "4/4 Évaluation des 3 configurations (mode CPU)" -CommandArgs @(
        "src/evaluate.py", "--use_cpu", "--max_test_samples", "$MaxTestSamples", "--batch_size", "$BatchSize"
    )
} else {
    Invoke-Step -Title "4/4 Évaluation des 3 configurations" -CommandArgs @(
        "src/evaluate.py", "--max_test_samples", "$MaxTestSamples", "--batch_size", "$BatchSize"
    )
}

Write-Host ""
Write-Host "Pipeline ArStemLLM terminé avec succès ! Lancez l'interface : streamlit run app.py" -ForegroundColor Green
