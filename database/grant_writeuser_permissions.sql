-- Grant Stored Procedure Permissions to Write User
-- Run this to ensure db-write-user can execute stored procedures

PRINT 'Granting stored procedure permissions to db-write-user...'
GO

-- Check if write user exists
IF NOT EXISTS (SELECT * FROM sys.database_principals WHERE name = 'db-write-user')
BEGIN
    PRINT 'Error: db-write-user does not exist. Run create_writeuser.py first.';
    RAISERROR('db-write-user does not exist', 16, 1);
END
GO

-- Grant EXECUTE on MergeDetectionsFromStaging
IF EXISTS (SELECT * FROM sys.objects WHERE type = 'P' AND name = 'MergeDetectionsFromStaging')
BEGIN
    GRANT EXECUTE ON dbo.MergeDetectionsFromStaging TO [db-write-user];
    PRINT 'Granted EXECUTE on MergeDetectionsFromStaging';
END
ELSE
    PRINT 'Warning: MergeDetectionsFromStaging procedure does not exist yet';
GO

-- Grant general EXECUTE permission (for all current and future procedures)
GRANT EXECUTE TO [db-write-user];
PRINT 'Granted general EXECUTE permission to db-write-user';
GO

-- Grant explicit permissions on detectionsStaging table
IF EXISTS (SELECT * FROM sys.objects WHERE type = 'U' AND name = 'detectionsStaging')
BEGIN
    GRANT SELECT, INSERT, UPDATE, DELETE ON dbo.detectionsStaging TO [db-write-user];
    PRINT 'Granted SELECT, INSERT, UPDATE, DELETE on detectionsStaging';
END
ELSE
    PRINT 'Warning: detectionsStaging table does not exist yet';
GO

-- Grant explicit permissions on detections table (for verification queries)
IF EXISTS (SELECT * FROM sys.objects WHERE type = 'U' AND name = 'detections')
BEGIN
    GRANT SELECT ON dbo.detections TO [db-write-user];
    PRINT 'Granted SELECT on detections (read-only for verification)';
END
GO

PRINT '';
PRINT 'Permissions granted successfully!';
PRINT '';
PRINT 'db-write-user can now:';
PRINT '  - Execute MergeDetectionsFromStaging';
PRINT '  - Execute any other stored procedures in the database';
PRINT '  - INSERT into detectionsStaging';
PRINT '  - SELECT from detectionsStaging and detections';
GO

-- Verify permissions
PRINT '';
PRINT 'Current permissions for db-write-user:';
SELECT 
    dp.class_desc,
    OBJECT_NAME(dp.major_id) AS object_name,
    dp.permission_name,
    dp.state_desc
FROM sys.database_permissions dp
JOIN sys.database_principals pr ON dp.grantee_principal_id = pr.principal_id
WHERE pr.name = 'db-write-user'
ORDER BY dp.class_desc, object_name, dp.permission_name;
GO
