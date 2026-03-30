# Setup script for Deformable DETR
# This script creates a virtual environment and installs all dependencies

Write-Host "Creating virtual environment..." -ForegroundColor Green
python -m venv venv

Write-Host "Activating virtual environment..." -ForegroundColor Green
.\venv\Scripts\Activate.ps1

Write-Host "Upgrading pip..." -ForegroundColor Green
python -m pip install --upgrade pip

Write-Host "Installing PyTorch with CUDA 12.8 support..." -ForegroundColor Green
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128

Write-Host "Verifying CUDA installation..." -ForegroundColor Green
python -c "import torch; print('PyTorch version:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('CUDA version:', torch.version.cuda if torch.cuda.is_available() else 'N/A'); print('Device count:', torch.cuda.device_count()); exit(0 if torch.cuda.is_available() else 1)"

if ($LASTEXITCODE -ne 0) {
    Write-Host "ERROR: CUDA is not available! Please check:" -ForegroundColor Red
    Write-Host "  1. NVIDIA GPU drivers are installed" -ForegroundColor Yellow
    Write-Host "  2. CUDA Toolkit is installed (https://developer.nvidia.com/cuda-downloads)" -ForegroundColor Yellow
    Write-Host "  3. PyTorch CUDA version matches your CUDA Toolkit" -ForegroundColor Yellow
    Write-Host "`nSetup cannot continue without CUDA." -ForegroundColor Red
    exit 1
}

Write-Host "Installing build dependencies..." -ForegroundColor Green
pip install wheel setuptools cython ninja

Write-Host "Installing core dependencies from requirements.txt..." -ForegroundColor Green
pip install -r requirements.txt

Write-Host "NOTE: Using HuggingFace Transformers DETR implementation" -ForegroundColor Green
Write-Host "This is simpler and requires no custom builds" -ForegroundColor Green
Write-Host "`nInstalling Transformers and additional dependencies..." -ForegroundColor Green
pip install transformers[torch] accelerate datasets

if ($LASTEXITCODE -ne 0) {
    Write-Host "`nERROR: Failed to install Transformers" -ForegroundColor Red
    exit 1
}

Write-Host "`nSetup complete!" -ForegroundColor Green
Write-Host "To activate the environment, run: .\venv\Scripts\Activate.ps1" -ForegroundColor Yellow
Write-Host "`nNOTE: Requires Visual Studio Build Tools with C++ support for CUDA operations" -ForegroundColor Cyan