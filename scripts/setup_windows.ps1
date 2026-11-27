# One-time setup on Windows: creates ./venv with CUDA PyTorch and all dependencies.
# Usage (from the repo root):  powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1 [-Cpu]
param([switch]$Cpu)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
    Write-Host "FFmpeg not found. Install it with:  winget install Gyan.FFmpeg" -ForegroundColor Yellow
}

if (-not (Test-Path venv)) {
    py -3.11 -m venv venv
}
$py = ".\venv\Scripts\python.exe"
& $py -m pip install --upgrade pip

if ($Cpu) {
    # No NVIDIA GPU: latest compatible versions, CPU PyTorch
    & $py -m pip install torch torchvision
    & $py -m pip install -r requirements.txt
} else {
    # NVIDIA GPU: the exact versions this project was tested with (CUDA 12.6 PyTorch included)
    & $py -m pip install -r requirements-lock.txt
    & $py -m pip install -e . --no-deps
}
& $py -c "import torch; print('CUDA available:', torch.cuda.is_available())"
Write-Host "Done. Start the dashboard with scripts\run_dashboard.bat" -ForegroundColor Green
