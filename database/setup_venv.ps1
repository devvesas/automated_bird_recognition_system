# Setup Virtual Environment for Azure SQL Database Management
# This script creates a Python virtual environment and installs required packages

Write-Host "=" * 60 -ForegroundColor Cyan
Write-Host "Azure SQL Database - Virtual Environment Setup" -ForegroundColor Cyan
Write-Host "=" * 60 -ForegroundColor Cyan
Write-Host ""

# Check if Python is installed
Write-Host "Checking Python installation..." -ForegroundColor Yellow
try {
    $pythonVersion = python --version 2>&1
    Write-Host "✓ Found: $pythonVersion" -ForegroundColor Green
} catch {
    Write-Host "✗ Python is not installed or not in PATH" -ForegroundColor Red
    Write-Host "Please install Python from https://www.python.org/" -ForegroundColor Red
    exit 1
}

# Set virtual environment directory
$venvDir = "venv"
$venvPath = Join-Path $PSScriptRoot $venvDir

# Check if venv already exists
if (Test-Path $venvPath) {
    Write-Host ""
    $response = Read-Host "Virtual environment already exists. Recreate it? (y/N)"
    if ($response -eq 'y' -or $response -eq 'Y') {
        Write-Host "Removing existing virtual environment..." -ForegroundColor Yellow
        Remove-Item -Path $venvPath -Recurse -Force
    } else {
        Write-Host "Keeping existing virtual environment." -ForegroundColor Green
        Write-Host ""
        Write-Host "To activate it, run: .\activate_venv.ps1" -ForegroundColor Cyan
        exit 0
    }
}

# Create virtual environment
Write-Host ""
Write-Host "Creating virtual environment..." -ForegroundColor Yellow
python -m venv $venvPath

if ($LASTEXITCODE -ne 0) {
    Write-Host "✗ Failed to create virtual environment" -ForegroundColor Red
    exit 1
}
Write-Host "✓ Virtual environment created successfully" -ForegroundColor Green

# Activate virtual environment
Write-Host ""
Write-Host "Activating virtual environment..." -ForegroundColor Yellow
$activateScript = Join-Path $venvPath "Scripts\Activate.ps1"

if (Test-Path $activateScript) {
    & $activateScript
    Write-Host "✓ Virtual environment activated" -ForegroundColor Green
} else {
    Write-Host "✗ Could not find activation script" -ForegroundColor Red
    exit 1
}

# Upgrade pip
Write-Host ""
Write-Host "Upgrading pip..." -ForegroundColor Yellow
python -m pip install --upgrade pip --quiet

if ($LASTEXITCODE -eq 0) {
    Write-Host "✓ pip upgraded successfully" -ForegroundColor Green
} else {
    Write-Host "⚠ Warning: pip upgrade failed, continuing anyway..." -ForegroundColor Yellow
}

# Install requirements
Write-Host ""
Write-Host "Installing dependencies from requirements.txt..." -ForegroundColor Yellow
$requirementsPath = Join-Path $PSScriptRoot "requirements.txt"

if (Test-Path $requirementsPath) {
    pip install -r $requirementsPath
    
    if ($LASTEXITCODE -eq 0) {
        Write-Host "✓ Dependencies installed successfully" -ForegroundColor Green
    } else {
        Write-Host "✗ Failed to install dependencies" -ForegroundColor Red
        exit 1
    }
} else {
    Write-Host "✗ requirements.txt not found" -ForegroundColor Red
    exit 1
}

# Success message
Write-Host ""
Write-Host "=" * 60 -ForegroundColor Cyan
Write-Host "✓ Setup completed successfully!" -ForegroundColor Green
Write-Host "=" * 60 -ForegroundColor Cyan
Write-Host ""
Write-Host "Next steps:" -ForegroundColor Cyan
Write-Host "  1. Authenticate with Azure: az login" -ForegroundColor White
Write-Host "  2. Activate venv: .\activate_venv.ps1" -ForegroundColor White
Write-Host "  3. Run scripts: python execute_sql.py" -ForegroundColor White
Write-Host ""
Write-Host "Note: You need to install ODBC Driver 18 for SQL Server separately" -ForegroundColor Yellow
Write-Host "Download: https://learn.microsoft.com/en-us/sql/connect/odbc/download-odbc-driver-for-sql-server" -ForegroundColor Yellow
Write-Host ""
