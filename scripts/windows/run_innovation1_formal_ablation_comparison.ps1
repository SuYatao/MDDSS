param(
    [string]$CondaEnv = "syt",
    [string]$PythonBin = "python",
    [string]$RuntimeConfig = "configs/runtime/parallel_innovation1_formal_ablation_comparison.json"
)

$ErrorActionPreference = "Stop"
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $ProjectRoot

if ($env:SKIP_CONDA_ACTIVATE -ne "1") {
    $condaCommand = Get-Command conda -ErrorAction SilentlyContinue
    if ($null -eq $condaCommand) {
        throw "Conda was not found. Activate '$CondaEnv' first and set SKIP_CONDA_ACTIVATE=1, or add Conda to PATH."
    }
    (& conda "shell.powershell" "hook") | Out-String | Invoke-Expression
    conda activate $CondaEnv
}

if (-not $env:CUDA_VISIBLE_DEVICES) {
    $env:CUDA_VISIBLE_DEVICES = "0"
}
$env:PYTHONUNBUFFERED = "1"

$requiredFiles = @(
    $RuntimeConfig,
    "data/feta_2.4_preprocessed/manifests/mri_list.txt",
    "data/feta_2.4_preprocessed/manifests/mask_list.txt",
    "data/feta_2.4_preprocessed/manifests/gestational_age.txt"
)
foreach ($requiredFile in $requiredFiles) {
    if (-not (Test-Path -LiteralPath $requiredFile -PathType Leaf)) {
        throw "Required file was not found: $requiredFile"
    }
}

foreach ($fold in 1..5) {
    $checkpoint = "outputs/reproduction/innovation1_final_5fold/i1_final_5fold_fold${fold}_seed42/pretraining/checkpoints/best.pth"
    if (-not (Test-Path -LiteralPath $checkpoint -PathType Leaf)) {
        throw "Existing full-method checkpoint was not found: $checkpoint"
    }
}

New-Item -ItemType Directory -Force -Path "outputs/reproduction" | Out-Null
New-Item -ItemType Directory -Force -Path "outputs/parallel/innovation1_formal_ablation_comparison" | Out-Null

& $PythonBin -c "import torch; print('[Environment] CUDA available:', torch.cuda.is_available(), '| devices:', torch.cuda.device_count())"
if ($LASTEXITCODE -ne 0) { throw "Python/PyTorch environment check failed." }

& $PythonBin -m experiments.parallel_runner --config $RuntimeConfig
if ($LASTEXITCODE -ne 0) { throw "Formal experiments failed. Check outputs/parallel/innovation1_formal_ablation_comparison for logs." }

Write-Host "Innovation-1 formal 5-fold ablation and comparison completed."
Write-Host "Results: $ProjectRoot\outputs\reproduction"
