# Setup script for Faster R-CNN with Detectron2
# This script creates a virtual environment and installs all dependencies

Write-Host "Creating virtual environment..." -ForegroundColor Green
python -m venv venv

Write-Host "Activating virtual environment..." -ForegroundColor Green
.\venv\Scripts\Activate.ps1

Write-Host "Upgrading pip..." -ForegroundColor Green
python -m pip install --upgrade pip

Write-Host "Installing PyTorch with CUDA 12.8 support..." -ForegroundColor Green
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128

Write-Host "Installing build dependencies..." -ForegroundColor Green
pip install wheel setuptools cython

Write-Host "Installing core dependencies from requirements.txt..." -ForegroundColor Green
pip install -r requirements.txt

Write-Host "Installing Detectron2 from source..." -ForegroundColor Green
# Build from source - requires Visual Studio Build Tools with C++ support
# First, verify torch is installed and visible
python -c "import torch; print(f'PyTorch {torch.__version__} with CUDA {torch.version.cuda}')"

# Install detectron2 from source with build isolation disabled (uses already-installed torch)
pip install --no-build-isolation 'git+https://github.com/facebookresearch/detectron2.git'

Write-Host "`nSetup complete!" -ForegroundColor Green
Write-Host "To activate the environment, run: .\venv\Scripts\Activate.ps1" -ForegroundColor Yellow
