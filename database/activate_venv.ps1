# Activate Virtual Environment
# Quick helper script to activate the Python virtual environment

$venvPath = Join-Path $PSScriptRoot "venv"
$activateScript = Join-Path $venvPath "Scripts\Activate.ps1"

if (Test-Path $activateScript) {
    Write-Host "Activating virtual environment..." -ForegroundColor Cyan
    & $activateScript
    Write-Host "✓ Virtual environment activated" -ForegroundColor Green
    Write-Host ""
    Write-Host "Python location: $(Get-Command python | Select-Object -ExpandProperty Source)" -ForegroundColor Gray
    Write-Host "Python version: $(python --version)" -ForegroundColor Gray
    Write-Host ""
} else {
    Write-Host "✗ Virtual environment not found!" -ForegroundColor Red
    Write-Host "Run .\setup_venv.ps1 first to create it." -ForegroundColor Yellow
    exit 1
}
