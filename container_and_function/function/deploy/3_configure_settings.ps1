# Step 3: Configure Application Settings
# Run this after RBAC roles are assigned

# ============================================
# CONFIGURATION - Update these values
# ============================================
$resourceGroup = "<your-resource-group>"
$functionAppName = "<your-function-app-name>"
$containerAppJobResourceGroup = "<your-resource-group>"  # Resource group containing the Container Apps Job

# ============================================
# Get subscription ID
# ============================================

$subscriptionId = (az account show --query id -o tsv)
Write-Host "Subscription ID: $subscriptionId" -ForegroundColor Cyan

# ============================================
# Set application settings
# ============================================

Write-Host "Configuring application settings..." -ForegroundColor Cyan
az functionapp config appsettings set `
    --name $functionAppName `
    --resource-group $resourceGroup `
    --settings `
        "AZURE_SUBSCRIPTION_ID=$subscriptionId" `
        "RESOURCE_GROUP=$containerAppJobResourceGroup" `
        "CONTAINER_APP_JOB_NAME=<your-container-app-job-name>" `
        "STORAGE_ACCOUNT_NAME=<your-bird-images-storage-account>" `
        "BLOB_CONTAINER_NAME=<your-storage-container-name>"

Write-Host "Step 3 complete! Application settings configured." -ForegroundColor Green
