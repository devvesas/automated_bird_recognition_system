-- =====================================================================
-- Create Managed Identity User for Container Apps Job
-- Run this on the target database as an Azure AD admin
-- =====================================================================
--
-- PREREQUISITES:
--   - Connected to the SQL database as an Azure AD admin
--   - Container Apps Job "<your-container-app-job-name>" has a system-assigned managed identity enabled
--   - The managed identity has the correct Azure RBAC roles on the SQL resource
--
-- =====================================================================

-- Create user from the managed identity
IF NOT EXISTS (SELECT * FROM sys.database_principals WHERE name = '<your-container-app-job-name>')
BEGIN
    CREATE USER [<your-container-app-job-name>] FROM EXTERNAL PROVIDER;
    PRINT 'Created user: <your-container-app-job-name> (managed identity)';
END
ELSE
    PRINT 'User <your-container-app-job-name> already exists';
GO

-- Grant read + write roles
ALTER ROLE db_datareader ADD MEMBER [<your-container-app-job-name>];
ALTER ROLE db_datawriter ADD MEMBER [<your-container-app-job-name>];

-- Connect
GRANT CONNECT TO [<your-container-app-job-name>];

-- Execute on all procedures + explicit on merge proc
GRANT EXECUTE TO [<your-container-app-job-name>];
GRANT EXECUTE ON dbo.MergeDetectionsFromStaging TO [<your-container-app-job-name>];

-- View definitions
GRANT VIEW DEFINITION TO [<your-container-app-job-name>];

-- Staging table (ALTER needed for TRUNCATE in merge proc)
GRANT SELECT, INSERT, UPDATE, DELETE, ALTER ON dbo.detectionsStaging TO [<your-container-app-job-name>];

-- Detections table read
GRANT SELECT ON dbo.detections TO [<your-container-app-job-name>];

PRINT 'Managed identity user permissions granted';
GO
