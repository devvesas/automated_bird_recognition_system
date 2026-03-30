# Disable the timer function
# Use this to stop the hourly execution without deleting the function

# ============================================
# CONFIGURATION - Update these values
# ============================================
$resourceGroup = "<your-resource-group>"
$functionAppName = "<your-function-app-name>"
$functionName = "check_images_and_trigger_job"

# ============================================
# Disable the function
# ============================================

Write-Host "Disabling function '$functionName'..." -ForegroundColor Cyan
az functionapp config appsettings set `
    --name $functionAppName `
    --resource-group $resourceGroup `
    --settings "AzureWebJobs.$functionName.Disabled=true"

Write-Host "Function disabled. It will no longer run on the hourly schedule." -ForegroundColor Green
