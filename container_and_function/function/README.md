# Bird Image Checker Function

Azure Function that monitors the `<your-storage-container-name>` container and triggers processing when needed.

## Behavior

- Runs every hour (timer trigger)
- Checks if `<your-storage-container-name>` container in storage account has more than 100 images
- If yes, triggers the `<your-container-app-job-name>` Container Apps Job

## Required RBAC Roles

Assign these roles to the Function App's managed identity:

| Role | Scope |
|------|-------|
| Storage Blob Data Reader |  storage account |
| Contributor | `<your-container-app-job-name>` Container Apps Job |

## Application Settings

| Setting | Description |
|---------|-------------|
| `AZURE_SUBSCRIPTION_ID` | Azure subscription ID |
| `RESOURCE_GROUP` | Resource group containing the Container Apps Job |

## Deploy

```bash
func azure functionapp publish <function-app-name>
```
