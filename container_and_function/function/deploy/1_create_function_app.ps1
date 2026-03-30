# Step 1: Create Function App with Managed Identity
# Run this first to set up the infrastructure

# ============================================
# CONFIGURATION - Update these values
# ============================================
$resourceGroup = "<your-resource-group>"
$location = "<your-azure-region>"
$functionAppName = "<your-function-app-name>"
$functionStorageAccount = "<your-function-storage-account>"  # Must be globally unique, 3-24 lowercase letters/numbers

# ============================================
# Create resources
# ============================================

#Write-Host "Creating resource group (if needed)..." -ForegroundColor Cyan
#az group create --name $resourceGroup --location $location

Write-Host "Creating storage account for Function App..." -ForegroundColor Cyan
az storage account create `
    --name $functionStorageAccount `
    --resource-group $resourceGroup `
    --location $location `
    --sku Standard_LRS

Write-Host "Creating Function App with system-assigned managed identity..." -ForegroundColor Cyan
az functionapp create `
    --name $functionAppName `
    --resource-group $resourceGroup `
    --storage-account $functionStorageAccount `
    --consumption-plan-location $location `
    --runtime python `
    --runtime-version 3.11 `
    --functions-version 4 `
    --os-type Linux `
    --assign-identity [system]

Write-Host "Step 1 complete! Function App created: $functionAppName" -ForegroundColor Green
