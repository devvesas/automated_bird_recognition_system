# Enable portal editing for functions deployed via zip
# Run this if you want to edit/disable functions from the Azure Portal

# ============================================
# CONFIGURATION - Update these values
# ============================================
$resourceGroup = "<your-resource-group>"
$functionAppName = "<your-function-app-name>"

# ============================================
# Enable portal editing
# ============================================

Write-Host "Enabling portal editing mode..." -ForegroundColor Cyan
az functionapp config appsettings set `
    --name $functionAppName `
    --resource-group $resourceGroup `
    --settings "WEBSITE_RUN_FROM_PACKAGE=0"

Write-Host "Portal editing enabled. Redeploy the function with 4_deploy_function.ps1" -ForegroundColor Green
