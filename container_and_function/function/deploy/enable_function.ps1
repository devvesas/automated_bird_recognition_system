# Enable the timer function
# Use this to resume the hourly execution after disabling

# ============================================
# CONFIGURATION - Update these values
# ============================================
$resourceGroup = "<your-resource-group>"
$functionAppName = "<your-function-app-name>"
$functionName = "check_images_and_trigger_job"

# ============================================
# Enable the function
# ============================================

Write-Host "Enabling function '$functionName'..." -ForegroundColor Cyan
az functionapp config appsettings set `
    --name $functionAppName `
    --resource-group $resourceGroup `
    --settings "AzureWebJobs.$functionName.Disabled=false"

Write-Host "Function enabled. It will now run on the hourly schedule." -ForegroundColor Green
