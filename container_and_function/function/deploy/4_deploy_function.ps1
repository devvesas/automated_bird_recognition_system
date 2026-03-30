# Step 4: Deploy Function Code
# Run this after all configuration is complete

# ============================================
# CONFIGURATION - Update these values
# ============================================
$functionAppName = "<your-function-app-name>"

# ============================================
# Deploy using Azure Functions Core Tools
# ============================================

Write-Host "Deploying function code to $functionAppName..." -ForegroundColor Cyan

# Navigate to the function folder (parent of deploy folder)
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$functionDir = Split-Path -Parent $scriptDir

Push-Location $functionDir
try {
    func azure functionapp publish $functionAppName
    Write-Host "Step 4 complete! Function deployed successfully." -ForegroundColor Green
}
finally {
    Pop-Location
}
