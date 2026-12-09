param([string]$Python, [ValidateSet('flux','qwen','zimage','zimage-base','qwen2512')][string]$Model = 'flux')
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$environment = Join-Path $root 'local/.cache/flux-env'
$pythonExe = Join-Path $environment 'Scripts/python.exe'
if (-not (Test-Path -LiteralPath $pythonExe)) {
    if ($Python) { & $Python -m venv $environment }
    else { & py -3.12 -m venv $environment }
    if ($LASTEXITCODE -ne 0) { throw 'Could not create the FLUX Python 3.12 environment.' }
}
$env:PIP_CACHE_DIR = Join-Path $root 'local/.cache/pip-flux'
$cuda = 'cu118'
$capabilities = @(& nvidia-smi --query-gpu=compute_cap --format=csv,noheader)
if ($LASTEXITCODE -ne 0) { throw 'Could not identify the NVIDIA GPU with nvidia-smi.' }
if ($capabilities | Where-Object { $_ -match '^\s*(\d+)\.' -and [int]$Matches[1] -ge 10 }) { $cuda = 'cu128' }
& $pythonExe -m pip install "torch==2.7.1+$cuda" --index-url "https://download.pytorch.org/whl/$cuda"
if ($LASTEXITCODE -ne 0) { throw 'Could not install CUDA PyTorch.' }
& $pythonExe -m pip install -r (Join-Path $PSScriptRoot 'requirements.txt') --index-url https://pypi.org/simple
if ($LASTEXITCODE -ne 0) { throw 'Could not install FLUX dependencies.' }
if ($Model -in @('qwen','qwen2512')) {
    & $pythonExe -m pip install "torchvision==0.22.1+$cuda" --no-deps --index-url "https://download.pytorch.org/whl/$cuda"
    if ($LASTEXITCODE -ne 0) { throw 'Could not install torchvision for Qwen.' }
    & $pythonExe -m pip install 'peft==0.17.1' --index-url https://pypi.org/simple
    if ($LASTEXITCODE -ne 0) { throw 'Could not install PEFT for Qwen.' }
    & $pythonExe (Join-Path $PSScriptRoot 'prepare_model.py') --model "$Model-lightning"
    if ($LASTEXITCODE -ne 0) { throw 'Could not install Qwen Lightning.' }
}
& $pythonExe (Join-Path $PSScriptRoot 'prepare_model.py') --model $Model
if ($LASTEXITCODE -ne 0) { throw 'Model setup failed. Run the same command to resume.' }
