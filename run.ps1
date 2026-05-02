param(
    [string]$PythonVersion = "3.10",
    [string]$RepoDir = "external/Gaussian-Shading",
    [string]$ResultsDir = "results",
    [int]$Num = 50,
    [double]$Fpr = 0.000001,
    [int]$ChannelCopy = 1,
    [int]$HwCopy = 8,
    [int]$JpegRatio = 25,
    [string]$ModelPath = "sd2-community/stable-diffusion-2-1-base",
    [switch]$NoChacha
)

$ErrorActionPreference = "Stop"

Write-Host "Creating/using uv virtual environment..."
uv venv --python $PythonVersion

$python = ".venv/Scripts/python.exe"
function Invoke-UvPip {
    param(
        [Parameter(ValueFromRemainingArguments = $true)]
        [string[]]$Args
    )
    & uv pip install --python $python @Args
}

Write-Host "Installing orchestration dependencies..."
Invoke-UvPip "huggingface_hub"

Write-Host "Preparing Gaussian-Shading repository..."
& $python "scripts/prepare_gaussian_shading.py" --repo-dir $RepoDir

Write-Host "Installing Gaussian-Shading requirements..."
Invoke-UvPip "-r" "$RepoDir/requirements.txt"
Invoke-UvPip "accelerate"

Write-Host "Running experiment..."
$runArgs = @(
    "scripts/run_experiment.py",
    "--repo-dir", $RepoDir,
    "--results-dir", $ResultsDir,
    "--num", "$Num",
    "--fpr", "$Fpr",
    "--channel-copy", "$ChannelCopy",
    "--hw-copy", "$HwCopy",
    "--jpeg-ratio", "$JpegRatio",
    "--model-path", "$ModelPath"
)
if ($NoChacha) {
    $runArgs += "--no-chacha"
}

& $python $runArgs

Write-Host ""
Write-Host "Done. Check the latest folder in $ResultsDir for run.log and run_config.json."
