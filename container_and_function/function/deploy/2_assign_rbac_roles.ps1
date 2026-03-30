# Step 2: Assign RBAC Roles to Function App's Managed Identity
# Run this after the Function App is created

# ============================================
# CONFIGURATION - Update these values
# ============================================
$resourceGroup = "<your-resource-group>"
$functionAppName = "<your-function-app-name>"

# Storage account containing bird images
$birdImagesStorageAccount = "<your-bird-images-storage-account>"
$birdImagesResourceGroup = "<your-resource-group>"  

# Container Apps Job
$containerAppJobName = "<your-container-app-job-name>"
$containerAppJobResourceGroup = "<your-resource-group>"  

# ============================================
# Get subscription and principal ID
# ============================================

$subscriptionId = (az account show --query id -o tsv)
Write-Host "Subscription ID: $subscriptionId" -ForegroundColor Cyan

$principalId = (az functionapp identity show --name $functionAppName --resource-group $resourceGroup --query principalId -o tsv)
Write-Host "Function App Principal ID: $principalId" -ForegroundColor Cyan

# ============================================
# Assign roles
# ============================================

Write-Host "Assigning Storage Blob Data Reader role..." -ForegroundColor Cyan
az role assignment create `
    --assignee $principalId `
    --role "Storage Blob Data Reader" `
    --scope "/subscriptions/$subscriptionId/resourceGroups/$birdImagesResourceGroup/providers/Microsoft.Storage/storageAccounts/$birdImagesStorageAccount"

Write-Host "Assigning Contributor role on Container Apps Job..." -ForegroundColor Cyan
az role assignment create `
    --assignee $principalId `
    --role "Contributor" `
    --scope "/subscriptions/$subscriptionId/resourceGroups/$containerAppJobResourceGroup/providers/Microsoft.App/jobs/$containerAppJobName"

Write-Host "Step 2 complete! RBAC roles assigned." -ForegroundColor Green
