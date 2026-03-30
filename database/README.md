# Azure SQL Database Management Scripts

This directory contains SQL scripts and Python utilities for managing an Azure SQL Database for bird detection data.

## 📁 Files Overview

### SQL Scripts
- **create_detections_table.sql** - Creates the `detections` table for storing bird detection events
- **create_readonly_user.sql** - SQL template for creating read-only database user
- **create_writeuser.sql** - SQL template for creating write database user
- **migrate_add_bounding_boxes.sql** - Migration script to add bounding boxes and staging table
- **fix_merge_procedure.sql** - Fixes NULL handling in MergeDetectionsFromStaging procedure
- **grant_writeuser_permissions.sql** - Grants stored procedure permissions to write user

### Python Scripts
- **keyvault_secrets.py** - Retrieves secrets from Azure Key Vault
- **execute_sql.py** - Executes SQL queries against Azure SQL Database
- **create_readonly_user.py** - Creates read-only user and stores credentials in Key Vault
- **create_writeuser.py** - Creates write user and stores credentials in Key Vault
- **run_migration.py** - Runs database migration scripts
- **fix_merge_procedure.py** - Updates stored procedure to fix NULL bbox handling
- **grant_staging_permissions.py** - Grants detectionsStaging permissions to write user

### PowerShell Scripts
- **setup_venv.ps1** - Creates virtual environment and installs dependencies
- **activate_venv.ps1** - Activates the virtual environment
- **update_firewall.ps1** - Updates Azure SQL Server firewall rule with your current IP

### Configuration
- **requirements.txt** - Python package dependencies
- **.env.example** - Environment variable template
- **.gitignore** - Git ignore rules

## 🚀 Setup

### Prerequisites

1. **Azure CLI** (system-wide installation, NOT in venv)
   - Download from: https://learn.microsoft.com/en-us/cli/azure/install-azure-cli
   - After installation, authenticate: `az login`
   - Note: Run this BEFORE setting up the virtual environment

2. **ODBC Driver 18 for SQL Server**
   - Download from: https://learn.microsoft.com/en-us/sql/connect/odbc/download-odbc-driver-for-sql-server

3. **Python Virtual Environment & Packages**
   ```powershell
   # Create venv and install dependencies
   .\setup_venv.ps1
   
   # Activate venv (for each new terminal session)
   .\activate_venv.ps1
   ```

### Quick Start

```powershell
# 1. Authenticate with Azure (system-wide, run once)
az login

# 2. Update firewall to allow your IP (run when your IP changes)
.\update_firewall.ps1

# 3. Setup virtual environment (run once)
.\setup_venv.ps1

# 4. Activate venv (run every time you open a new terminal)
.\activate_venv.ps1

# 5. Run your scripts
python execute_sql.py
python create_readonly_user.py
```

**Note:** Azure CLI is a system-level tool and works regardless of whether the venv is activated. The venv is only for Python packages.

### Required Secrets in Key Vault

The following secrets should exist in your Key Vault:

**Required (admin credentials):**
- `db-server` - Azure SQL server name (e.g., `myserver.database.windows.net`)
- `db-name` - Database name
- `db-admin-login` - Admin username
- `db-admin-password` - Admin password

**Created by scripts:**
- `db-read-only-user-name` - Read-only username (created by create_readonly_user.py)
- `db-read-only-user-password` - Read-only password
- `db-write-user-name` - Write user username (created by create_writeuser.py)
- `db-write-user-password` - Write user password

## 📊 Database Schema

### Detections Table

| Column | Type | Description |
|--------|------|-------------|
| id | INT (PK, Identity) | Auto-incrementing primary key |
| class | INT | Detection class/category (bird species) |
| confidence | FLOAT | Confidence score (0.0 to 1.0) |
| timestamp | DATETIME2 | Detection timestamp (defaults to UTC) |
| feederID | UNIQUEIDENTIFIER | Unique identifier for the feeder |
| imageName | NVARCHAR(100) | Image filename |
| x1 | FLOAT | Bounding box top-left X coordinate |
| y1 | FLOAT | Bounding box top-left Y coordinate |
| x2 | FLOAT | Bounding box bottom-right X coordinate |
| y2 | FLOAT | Bounding box bottom-right Y coordinate |

### DetectionsStaging Table

Same structure as `detections` table but **without** the `id` column. Used for batch processing before merging to the main table.

**Stored Procedure:** `MergeDetectionsFromStaging` - Idempotently merges staging records to main table using MERGE statement.

**Usage Pattern:**
1. **Caller:** Insert records to staging and commit
2. **Caller:** Execute `MergeDetectionsFromStaging`
3. **Procedure:** Merges new records, skips duplicates, clears staging

**Transaction Handling:** The procedure does NOT manage transactions. Caller should commit staging inserts before calling the procedure. This ensures staging is always cleared even when duplicates are found.

**Unique Constraint:** A unique constraint on `(imageName, class, x1, y1, x2, y2)` in the main table ensures no duplicate detections. MERGE uses `ISNULL()` for proper NULL comparison.

## 🔧 Usage Examples

### 1. Create Detections Table

```powershell
# Using Python script
python execute_sql.py
```

Or manually using Azure Data Studio / SSMS:
```sql
-- Run the create_detections_table.sql script
```

### 2. Create Read-Only User

```powershell
python create_readonly_user.py
```

This will:
- Generate a secure random password
- Create the login and user
- Grant read-only permissions (SELECT only)
- Print credentials to console
- Store credentials in Key Vault as:
  - `db-read-only-user-name`
  - `db-read-only-user-password`

**Permissions:** `db_datareader`, `CONNECT`, `VIEW DEFINITION`

### 3. Create Write User

```powershell
python create_writeuser.py
```

This will:
- Generate a secure random password
- Create the login and user
- Grant read and write permissions (SELECT, INSERT, UPDATE, DELETE)
- Grant EXECUTE permission for stored procedures
- Print credentials to console
- Store credentials in Key Vault as:
  - `db-write-user-name`
  - `db-write-user-password`

**Permissions:** `db_datareader`, `db_datawriter`, `EXECUTE`, `CONNECT`, `VIEW DEFINITION`

**Note:** This user can:
- Modify data (INSERT, UPDATE, DELETE)
- Execute stored procedures (like `MergeDetectionsFromStaging`)
- **Cannot** modify schema (no CREATE/DROP/ALTER tables)
- **Cannot** directly TRUNCATE tables (but can via stored procedures using ownership chaining)

**Important:** When executing `MergeDetectionsFromStaging`, the TRUNCATE happens inside the procedure under the procedure owner's (dbo) permissions. The write user doesn't need direct TRUNCATE permission due to SQL Server's ownership chaining.

### 4. Run Database Migration (Add Bounding Boxes)

If you have an existing `detections` table without bounding box columns:

```powershell
python run_migration.py
```

This migration will:
- Add bounding box columns (x1, y1, x2, y2) to existing `detections` table
- Add unique constraint on `(imageName, class, x1, y1, x2, y2)` to prevent duplicates
- Create `detectionsStaging` table for batch processing
- Create `MergeDetectionsFromStaging` stored procedure with idempotent MERGE logic
- Safe to run multiple times (idempotent)

### 5. Batch Processing with Staging Table

**Important:** Commit staging inserts BEFORE calling the merge procedure. The procedure does NOT wrap operations in a transaction - it assumes staging data is already committed.

```python
from execute_sql import AzureSQLExecutor

executor = AzureSQLExecutor()

try:
    # Step 1: Insert batch data into staging and commit
    insert_query = """
    INSERT INTO detectionsStaging 
        (class, confidence, feederID, imageName, x1, y1, x2, y2)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """
    
    batch_data = [
        (1, 0.95, 'a1b2c3d4-e5f6-7890-abcd-ef1234567890', 'image1.jpg', 100, 200, 300, 400),
        (2, 0.87, 'a1b2c3d4-e5f6-7890-abcd-ef1234567890', 'image2.jpg', 150, 250, 350, 450),
    ]
    
    for data in batch_data:
        executor.execute_non_query(insert_query, data)
    
    # Inserts are now committed (execute_non_query commits automatically)
    
    # Step 2: Call merge procedure (safe to rerun - skips duplicates)
    executor.execute_query("EXEC MergeDetectionsFromStaging")
    print("Merge completed - staging cleared")
    
    # Benefits of this approach:
    # - If merge finds duplicates: skips them, clears staging anyway
    # - If job crashes after staging inserts: rerun will skip duplicates
    # - If job crashes during merge: rerun is safe (idempotent)
    
finally:
    executor.close()
```

**Key Points:**
- ✅ Staging inserts are committed before merge
- ✅ MERGE skips duplicates (doesn't error)
- ✅ Staging is ALWAYS cleared after merge
- ✅ Safe to rerun if job crashes at any point

### 6. Retrieve Secrets from Key Vault

```python
from keyvault_secrets import KeyVaultSecrets

kv = KeyVaultSecrets()

# Get admin credentials
admin_creds = kv.get_database_credentials()

# Get read-only credentials
readonly_creds = kv.get_readonly_credentials()

# Get write credentials
write_creds = kv.get_write_credentials()

# Get specific secret
secret = kv.get_secret('my-secret-name')
```

### 7. Execute SQL Queries

```python
from execute_sql import AzureSQLExecutor

# Option 1: SQL Authentication (uses Key Vault)
executor = AzureSQLExecutor(use_entra_id=False)

# Option 2: EntraID Authentication
executor = AzureSQLExecutor(use_entra_id=True)

try:
    # Execute a script file
    executor.execute_script_file('create_detections_table.sql')
    
    # Insert data with bounding box
    query = """
    INSERT INTO detections (class, confidence, feederID, imageName, x1, y1, x2, y2)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """
    executor.execute_non_query(query, (
        1, 
        0.95, 
        'a1b2c3d4-e5f6-7890-abcd-ef1234567890',
        'a1b2c3d4_2026-01-21_detection.jpg',
        100.5, 200.5, 300.5, 400.5
    ))
    
    # Query data
    results = executor.execute_query(
        "SELECT TOP 10 * FROM detections ORDER BY timestamp DESC"
    )
    for row in results:
        print(row)
        
finally:
    executor.close()
```

## 🔐 Authentication Options

### Option 1: SQL Authentication (Default)
- Uses credentials from environment variables or Key Vault
- Environment variables (optional):
  ```powershell
  $env:DB_SERVER = "yourserver.database.windows.net"
  $env:DB_NAME = "yourdatabase"
  $env:DB_USERNAME = "yourusername"
  $env:DB_PASSWORD = "yourpassword"
  ```

### Option 2: EntraID (Azure AD) Authentication
- Recommended for Azure-hosted applications
- Uses Azure Default Credential (Azure CLI, Managed Identity, etc.)
- No password storage required
- Set `use_entra_id=True` when creating executor

## 🔑 Key Vault Access

Ensure you have proper permissions on the Key Vault:
- **Get** permission for secrets (to read)
- **Set** permission for secrets (to write, for create_readonly_user.py)

Grant access via Azure Portal or CLI:
```powershell
az keyvault set-policy `
  --name <your-key-vault-name> `
  --upn user@example.com `
  --secret-permissions get set
```

## � Firewall Configuration

Azure SQL Database blocks all connections by default. Use the firewall script to allow your current IP:

```powershell
# Update firewall with your current public IP
.\update_firewall.ps1
```

The script will:
- Detect your current public IP address
- Create/update a firewall rule on the Azure SQL Server
- Display all current firewall rules

**Note:** Run this script whenever your IP address changes (e.g., different network, VPN, etc.)

You can also set environment variables to avoid prompts:
```powershell
$env:DB_SERVER_NAME = "your-server-name"
$env:DB_RESOURCE_GROUP = "your-resource-group"
```

## �🛡️ Security Best Practices

1. **Never commit secrets** to version control
2. **Use EntraID authentication** when possible
3. **Rotate passwords** regularly
4. **Use Key Vault** for all sensitive credentials
5. **Limit permissions** - use read-only user for queries
6. **Enable auditing** on Azure SQL Database
7. **Use encryption** - Azure SQL encrypts data at rest by default
## 🔧 Troubleshooting

### Duplicate Key Violations in MergeDetectionsFromStaging

**Error:** `Violation of UNIQUE KEY constraint 'UQ_Detections'` or `Transaction count mismatch`

**Root Causes:**
1. **NULL handling issue:** The stored procedure wasn't properly comparing NULL bounding box coordinates
2. **Transaction rollback:** When duplicates were found, ROLLBACK also undid the TRUNCATE, leaving data in staging

**Solution:** Run the fix script to update the stored procedure:

```powershell
python fix_merge_procedure.py
```

**What the fix does:**
1. Uses `ISNULL()` for proper NULL comparison in MERGE ON clause
2. Removes transaction wrapper - procedure runs without BEGIN/COMMIT
3. Staging is ALWAYS cleared, even when duplicates are found
4. Caller commits staging inserts before calling procedure

**Proper usage pattern:**
```sql
-- 1. Insert to staging (commits automatically with execute_non_query)
INSERT INTO detectionsStaging (...) VALUES (...);

-- 2. Call merge (skips duplicates, always clears staging)
EXEC MergeDetectionsFromStaging;
```

After the fix:
- ✅ Duplicates are silently skipped (not errors)
- ✅ Staging is always cleared
- ✅ Safe to rerun after crashes

### Connection Refused / Firewall Errors

**Error:** Cannot connect to database

**Solution:** Update firewall rule with your current IP:
```powershell
.\update_firewall.ps1
```

### Authentication Errors

**Error:** Login failed or credential errors

**Solutions:**
- For SQL auth: Verify credentials in Key Vault or environment variables
- For EntraID: Run `az login` and ensure you have database permissions
- Check that user exists: `SELECT name FROM sys.database_principals`

### Stored Procedure Permission Denied

**Error:** `The EXECUTE permission was denied on the object 'MergeDetectionsFromStaging'`

**Cause:** Write user doesn't have EXECUTE permission on the stored procedure.

**Solution:** Grant permissions using the provided script:

```powershell
# Using execute_sql.py
python -c "from execute_sql import AzureSQLExecutor; e = AzureSQLExecutor(); e.execute_script_file('grant_writeuser_permissions.sql'); e.close()"
```

Or manually:
```sql
GRANT EXECUTE ON dbo.MergeDetectionsFromStaging TO [db-write-user];
```

**Prevention:** The migration and fix scripts now automatically grant EXECUTE to db-write-user if the user exists.

### Cannot Find detectionsStaging Table

**Error:** `Cannot find the object "detectionsStaging" because it does not exist or you do not have permissions`

**Cause:** Either the table doesn't exist, or the write user was created before the table and lacks explicit permissions.

**Solutions:**

1. **If table doesn't exist** - Run the migration first:
   ```powershell
   python run_migration.py
   ```

2. **If table exists but no permissions** - Grant explicit permissions:
   ```powershell
   # Quick fix script (recommended)
   python grant_staging_permissions.py
   
   # Or using grant script directly
   python -c "from execute_sql import AzureSQLExecutor; e = AzureSQLExecutor(); e.execute_script_file('grant_writeuser_permissions.sql'); e.close()"
   ```
   
   Or manually with admin credentials:
   ```sql
   GRANT SELECT, INSERT, UPDATE, DELETE ON dbo.detectionsStaging TO [db-write-user];
   ```

3. **Quick fix** - Re-run write user creation (safe, idempotent, grants all needed permissions):
   ```powershell
   python create_writeuser.py
   ```

**Prevention:** The migration script now automatically grants permissions on detectionsStaging when creating the table. If you created the write user before running the migration, just re-run `create_writeuser.py`.

## 📝 Notes

- All timestamps are stored in UTC (DATETIME2)
- The `imageName` column supports filenames up to 100 characters
- Bounding box coordinates (x1, y1, x2, y2) are stored as FLOAT and are nullable
- **Unique constraint** on `(imageName, class, x1, y1, x2, y2)` prevents duplicate detections
- Indexes are created on `timestamp`, `feederID`, and `class` for query performance
- The read-only user has `db_datareader` role and cannot modify data
- Use `detectionsStaging` for batch processing before merging to main `detections` table
- **Transaction handling:** The caller commits staging inserts, then calls `MergeDetectionsFromStaging` (procedure doesn't wrap in transaction)
- The `MergeDetectionsFromStaging` stored procedure uses **MERGE** for idempotency:
  - Skips duplicates silently (no errors)
  - Always clears staging table
  - Safe to rerun even if a job crashes mid-process
  - Reports: "X inserted, Y skipped as duplicates"
