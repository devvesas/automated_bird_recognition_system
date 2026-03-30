# Manually trigger the timer function for testing
# Use this to verify the function works without waiting for the hourly schedule

# ============================================
# CONFIGURATION - Update these values
# ============================================
$resourceGroup = "<your-resource-group>"
$functionAppName = "<your-function-app-name>"
$functionName = "check_images_and_trigger_job"

# ============================================
# Trigger the function
# ============================================

Write-Host "Getting function master key..." -ForegroundColor Cyan
$key = (az functionapp keys list --name $functionAppName --resource-group $resourceGroup --query masterKey -o tsv)

if (-not $key) {
    Write-Host "Failed to get master key. Make sure you're logged in and the function app exists." -ForegroundColor Red
    exit 1
}

Write-Host "Triggering function '$functionName'..." -ForegroundColor Cyan
$uri = "https://$functionAppName.azurewebsites.net/admin/functions/$functionName"

try {
    $response = Invoke-RestMethod -Uri $uri `
        -Method Post `
        -Headers @{ "x-functions-key" = $key } `
        -Body '{}' `
        -ContentType "application/json"
    
    Write-Host "Function triggered successfully!" -ForegroundColor Green
    Write-Host "Check the function logs in Azure Portal for execution details." -ForegroundColor Cyan
}
catch {
    Write-Host "Error triggering function: $_" -ForegroundColor Red
    Write-Host "Response: $($_.Exception.Response)" -ForegroundColor Red
}
