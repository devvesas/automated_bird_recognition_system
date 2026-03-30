-- Create read-only user for Azure SQL Database
-- Password should be passed as a parameter when executing
-- Usage: Replace @password with actual password

-- Create login at server level (requires admin connection to master database)
-- Run this first on master database:
-- CREATE LOGIN [db-read-only-user] WITH PASSWORD = '<password>';

-- Create user in the target database
CREATE USER [db-read-only-user] FOR LOGIN [db-read-only-user];
GO

-- Grant read-only permissions
ALTER ROLE db_datareader ADD MEMBER [db-read-only-user];
GO

-- Grant CONNECT permission
GRANT CONNECT TO [db-read-only-user];
GO

-- Optional: Grant VIEW DEFINITION to see object definitions
GRANT VIEW DEFINITION TO [db-read-only-user];
GO

PRINT 'Read-only user created successfully';
GO
