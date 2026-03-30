-- Create write user for Azure SQL Database
-- Password should be passed as a parameter when executing
-- This user can INSERT, UPDATE, DELETE but not modify schema

-- Create login at server level (requires admin connection to master database)
-- Run this first on master database:
-- CREATE LOGIN [db-write-user] WITH PASSWORD = '<password>';

-- Create user in the target database
CREATE USER [db-write-user] FOR LOGIN [db-write-user];
GO

-- Grant read permissions
ALTER ROLE db_datareader ADD MEMBER [db-write-user];
GO

-- Grant write permissions (INSERT, UPDATE, DELETE)
ALTER ROLE db_datawriter ADD MEMBER [db-write-user];
GO

-- Grant CONNECT permission
GRANT CONNECT TO [db-write-user];
GO

-- Grant EXECUTE permission on stored procedures
GRANT EXECUTE TO [db-write-user];
GO

-- Grant explicit EXECUTE on MergeDetectionsFromStaging if it exists
IF EXISTS (SELECT * FROM sys.objects WHERE type = 'P' AND name = 'MergeDetectionsFromStaging')
BEGIN
    GRANT EXECUTE ON dbo.MergeDetectionsFromStaging TO [db-write-user];
END
GO

-- Optional: Grant VIEW DEFINITION to see object definitions
GRANT VIEW DEFINITION TO [db-write-user];
GO

PRINT 'Write user created successfully';
GO
