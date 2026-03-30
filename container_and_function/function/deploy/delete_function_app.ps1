# Delete the Function App
# Use this to completely remove the function app and its resources

# ============================================
# CONFIGURATION - Update these values
# ============================================
$resourceGroup = "<your-resource-group>"
$functionAppName = "<your-function-app-name>"

# ============================================
# Confirm and delete
# ============================================

Write-Host "WARNING: This will permanently delete the Function App '$functionAppName'" -ForegroundColor Yellow
$confirm = Read-Host "Type 'yes' to confirm deletion"

if ($confirm -eq "yes") {
    Write-Host "Deleting Function App..." -ForegroundColor Cyan
    az functionapp delete --name $functionAppName --resource-group $resourceGroup
    Write-Host "Function App deleted." -ForegroundColor Green
} else {
    Write-Host "Deletion cancelled." -ForegroundColor Cyan
}
