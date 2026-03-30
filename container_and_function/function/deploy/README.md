# Deployment Scripts

Run these scripts in order to deploy the Bird Image Checker function.

## Prerequisites

- Azure CLI installed and logged in (`az login`)
- Azure Functions Core Tools installed (`winget install Microsoft.Azure.FunctionsCoreTools`)

## Scripts

| Script | Purpose |
|--------|---------|
| `1_create_function_app.ps1` | Creates resource group, storage account, and Function App |
| `2_assign_rbac_roles.ps1` | Assigns managed identity permissions for blob access and job trigger |
| `3_configure_settings.ps1` | Sets required environment variables |
| `4_deploy_function.ps1` | Deploys the function code |

## Before Running

Update the configuration variables at the top of each script:

- `$resourceGroup` - Your Azure resource group name
- `$location` - Azure region (e.g., eastus, westeurope)
- `$functionAppName` - Name for the Function App (must be globally unique)
- `$functionStorageAccount` - Storage account name for Function App runtime (must be globally unique)

## Usage

```powershell
.\1_create_function_app.ps1
.\2_assign_rbac_roles.ps1
.\3_configure_settings.ps1
.\4_deploy_function.ps1
```
