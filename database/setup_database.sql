-- =====================================================================
-- Database Setup Script
-- Consolidated SQL for setting up the bird detection database from scratch
-- =====================================================================
-- 
-- This script creates:
--   1. Main detections table with bounding box support
--   2. Staging table for batch processing
--   3. Merge stored procedure for idempotent inserts
--   4. Read-only user
--   5. Write user with appropriate permissions
--   6. Managed identity user for Container Apps Job (<your-container-app-job-name>)
--   7. Detection classes lookup table (multilingual class names)
--
-- PREREQUISITES:
--   - Azure SQL Database already created
--   - Admin connection to the database
--   - Logins created at server level (see comments in user creation sections)
--
-- =====================================================================

PRINT '========================================';
PRINT 'Starting Database Setup';
PRINT '========================================';
PRINT '';
GO

-- =====================================================================
-- PART 1: Create Main Detections Table
-- =====================================================================

PRINT 'PART 1: Creating detections table...';
GO

-- Drop table if exists (for clean setup)
IF OBJECT_ID('dbo.detections', 'U') IS NOT NULL
BEGIN
    DROP TABLE dbo.detections;
    PRINT 'Dropped existing detections table';
END
GO

CREATE TABLE detections (
    -- Detection ID as primary key
    id INT IDENTITY(1,1) PRIMARY KEY,
    
    -- Detection class (bird species 0-28)
    class INT NOT NULL,
    
    -- Confidence score of the detection (0.0 to 1.0)
    confidence FLOAT NOT NULL,
    
    -- Timestamp when detection occurred
    timestamp DATETIME2 NOT NULL DEFAULT GETUTCDATE(),
    
    -- Unique identifier for the feeder
    feederID UNIQUEIDENTIFIER NOT NULL,
    
    -- Image filename: GUID (36) + underscore (1) + YYYY-MM-DD (10) + buffer (10) + extension (5) = ~62 chars
    -- Adding buffer for safety, setting to 100
    imageName NVARCHAR(100) NOT NULL,
    
    -- Bounding box coordinates (top-left and bottom-right corners)
    -- Stored as FLOAT from model, but hash uses rounded values for stability
    x1 FLOAT NULL,
    y1 FLOAT NULL,
    x2 FLOAT NULL,
    y2 FLOAT NULL,
    
    -- Computed hash for fast duplicate detection
    -- Uses imageName + class + rounded bbox (2 decimal places) for stable identity
    -- Rounded bbox avoids "same box but 0.000001 different" producing new hashes
    detectionHash AS (
        HASHBYTES('SHA2_256', 
            CONCAT(
                imageName, '|',
                CAST(class AS NVARCHAR(10)), '|',
                CAST(ROUND(ISNULL(x1, -1), 2) AS NVARCHAR(20)), '|',
                CAST(ROUND(ISNULL(y1, -1), 2) AS NVARCHAR(20)), '|',
                CAST(ROUND(ISNULL(x2, -1), 2) AS NVARCHAR(20)), '|',
                CAST(ROUND(ISNULL(y2, -1), 2) AS NVARCHAR(20))
            )
        )
    ) PERSISTED,
    
    -- Unique constraint on hash for idempotency (much faster than multi-column float comparison)
    CONSTRAINT UQ_Detections_Hash UNIQUE (detectionHash),
    
    -- Indexes for common query patterns
    INDEX IX_detections_timestamp (timestamp DESC),
    INDEX IX_detections_feederID (feederID),
    INDEX IX_detections_class (class)
);
GO

-- Add table description
EXEC sp_addextendedproperty 
    @name = N'MS_Description', 
    @value = N'Stores bird detection events from feeder cameras',
    @level0type = N'SCHEMA', @level0name = 'dbo',
    @level1type = N'TABLE', @level1name = 'detections';
GO

PRINT 'Detections table created successfully';
GO

-- =====================================================================
-- PART 2: Create Staging Table
-- =====================================================================

PRINT '';
PRINT 'PART 2: Creating detectionsStaging table...';
GO

-- Drop table if it exists (for clean setup)
IF OBJECT_ID('dbo.detectionsStaging', 'U') IS NOT NULL
BEGIN
    DROP TABLE dbo.detectionsStaging;
    PRINT 'Dropped existing detectionsStaging table';
END
GO

-- Staging table is a heap (no indexes) for maximum insert speed
-- It's always TRUNCATED after merge, so indexes just add overhead
CREATE TABLE detectionsStaging (
    -- Detection class/category (bird species, etc.)
    class INT NOT NULL,
    
    -- Confidence score of the detection (0.0 to 1.0)
    confidence FLOAT NOT NULL,
    
    -- Timestamp when detection occurred
    timestamp DATETIME2 NOT NULL DEFAULT GETUTCDATE(),
    
    -- Unique identifier for the feeder
    feederID UNIQUEIDENTIFIER NOT NULL,
    
    -- Image filename
    imageName NVARCHAR(100) NOT NULL,
    
    -- Bounding box coordinates
    x1 FLOAT NULL,
    y1 FLOAT NULL,
    x2 FLOAT NULL,
    y2 FLOAT NULL,
    
    -- Computed hash matching the main table's formula
    -- This enables fast MERGE ON hash comparison
    detectionHash AS (
        HASHBYTES('SHA2_256', 
            CONCAT(
                imageName, '|',
                CAST(class AS NVARCHAR(10)), '|',
                CAST(ROUND(ISNULL(x1, -1), 2) AS NVARCHAR(20)), '|',
                CAST(ROUND(ISNULL(y1, -1), 2) AS NVARCHAR(20)), '|',
                CAST(ROUND(ISNULL(x2, -1), 2) AS NVARCHAR(20)), '|',
                CAST(ROUND(ISNULL(y2, -1), 2) AS NVARCHAR(20))
            )
        )
    ) PERSISTED
    -- No indexes: staging is always truncated after merge
);
GO

-- Add table description
EXEC sp_addextendedproperty 
    @name = N'MS_Description', 
    @value = N'Staging table for batch processing bird detections before merging to main detections table',
    @level0type = N'SCHEMA', @level0name = 'dbo',
    @level1type = N'TABLE', @level1name = 'detectionsStaging';
GO

PRINT 'detectionsStaging table created successfully';
GO

-- =====================================================================
-- PART 3: Create Detection Classes Lookup Table
-- =====================================================================

PRINT '';
PRINT 'PART 3: Creating detection_classes table...';
GO

IF OBJECT_ID('dbo.detection_classes', 'U') IS NOT NULL
BEGIN
    DROP TABLE dbo.detection_classes;
    PRINT 'Dropped existing detection_classes table';
END
GO

CREATE TABLE detection_classes (
    class_id INT NOT NULL,
    language_code NVARCHAR(10) NOT NULL,   -- 'en', 'fi', 'sv'
    class_name NVARCHAR(200) NOT NULL,

    CONSTRAINT PK_detection_classes
        PRIMARY KEY (class_id, language_code)
);
GO

-- Add table description
EXEC sp_addextendedproperty 
    @name = N'MS_Description', 
    @value = N'Lookup table for detection class names in multiple languages (en, fi, sv)',
    @level0type = N'SCHEMA', @level0name = 'dbo',
    @level1type = N'TABLE', @level1name = 'detection_classes';
GO

PRINT 'detection_classes table created successfully';
GO

-- =====================================================================
-- PART 4: Create Merge Stored Procedure
-- =====================================================================

PRINT '';
PRINT 'PART 4: Creating MergeDetectionsFromStaging stored procedure...';
GO

-- Drop procedure if exists
IF OBJECT_ID('dbo.MergeDetectionsFromStaging', 'P') IS NOT NULL
BEGIN
    DROP PROCEDURE dbo.MergeDetectionsFromStaging;
    PRINT 'Dropped existing procedure';
END
GO

CREATE PROCEDURE dbo.MergeDetectionsFromStaging
AS
BEGIN
    SET NOCOUNT ON;
    
    DECLARE @RowsInserted INT = 0;
    DECLARE @RowsInStaging INT;
    
    -- Count rows in staging before merge
    SELECT @RowsInStaging = COUNT(*) FROM dbo.detectionsStaging;
    
    IF @RowsInStaging = 0
    BEGIN
        PRINT 'No rows in staging table to merge';
        RETURN 0;
    END
    
    -- No BEGIN TRANSACTION here - caller handles transaction
    -- Can be called in same transaction as staging inserts (ownership chaining handles permissions)
    
    -- Use MERGE for idempotent operation (safe to rerun)
    -- Match on detectionHash only - much faster than multi-column float comparison
    -- Hash includes: imageName + class + rounded bbox (2 decimal places)
    MERGE dbo.detections AS target
    USING dbo.detectionsStaging AS src
    ON target.detectionHash = src.detectionHash
    WHEN NOT MATCHED THEN
        INSERT (class, confidence, timestamp, feederID, imageName, x1, y1, x2, y2)
        VALUES (src.class, src.confidence, src.timestamp, src.feederID, src.imageName, 
                src.x1, src.y1, src.x2, src.y2);
    
    SET @RowsInserted = @@ROWCOUNT;
    
    -- Always clear staging table, even if some rows were duplicates
    -- Note: TRUNCATE requires ALTER permission on the table (granted to db-write-user)
    TRUNCATE TABLE dbo.detectionsStaging;
    
    PRINT CONCAT('Processed ', @RowsInStaging, ' rows from staging: ', 
                 @RowsInserted, ' inserted, ', 
                 (@RowsInStaging - @RowsInserted), ' skipped as duplicates');
    
    RETURN @RowsInserted;
END
GO

-- Add procedure description
EXEC sp_addextendedproperty 
    @name = N'MS_Description', 
    @value = N'Idempotently merges records from detectionsStaging to detections using hash-based duplicate detection. Call after staging inserts (same transaction OK). Skips duplicates and always clears staging.',
    @level0type = N'SCHEMA', @level0name = 'dbo',
    @level1type = N'PROCEDURE', @level1name = 'MergeDetectionsFromStaging';
GO

PRINT 'Merge stored procedure created successfully';
GO

-- =====================================================================
-- PART 5: Create Read-Only User
-- =====================================================================

PRINT '';
PRINT 'PART 5: Creating read-only user...';
PRINT 'NOTE: You must first create the login on the master database:';
PRINT '      CREATE LOGIN [db-read-only-user] WITH PASSWORD = ''<password>'';';
GO

-- Create user in the target database (skip if login doesn't exist)
IF EXISTS (SELECT * FROM sys.server_principals WHERE name = 'db-read-only-user')
BEGIN
    IF NOT EXISTS (SELECT * FROM sys.database_principals WHERE name = 'db-read-only-user')
    BEGIN
        CREATE USER [db-read-only-user] FOR LOGIN [db-read-only-user];
        PRINT 'Created user: db-read-only-user';
    END
    ELSE
        PRINT 'User db-read-only-user already exists';
    
    -- Grant read-only permissions
    ALTER ROLE db_datareader ADD MEMBER [db-read-only-user];
    
    -- Grant CONNECT permission
    GRANT CONNECT TO [db-read-only-user];
    
    -- Grant VIEW DEFINITION to see object definitions
    GRANT VIEW DEFINITION TO [db-read-only-user];
    
    PRINT 'Read-only user permissions granted';
END
ELSE
    PRINT 'WARNING: Login db-read-only-user does not exist. Create it on master database first.';
GO

-- =====================================================================
-- PART 6: Create Write User
-- =====================================================================

PRINT '';
PRINT 'PART 6: Creating write user...';
PRINT 'NOTE: You must first create the login on the master database:';
PRINT '      CREATE LOGIN [db-write-user] WITH PASSWORD = ''<password>'';';
GO

-- Create user in the target database (skip if login doesn't exist)
IF EXISTS (SELECT * FROM sys.server_principals WHERE name = 'db-write-user')
BEGIN
    IF NOT EXISTS (SELECT * FROM sys.database_principals WHERE name = 'db-write-user')
    BEGIN
        CREATE USER [db-write-user] FOR LOGIN [db-write-user];
        PRINT 'Created user: db-write-user';
    END
    ELSE
        PRINT 'User db-write-user already exists';
    
    -- Grant read permissions
    ALTER ROLE db_datareader ADD MEMBER [db-write-user];
    
    -- Grant write permissions (INSERT, UPDATE, DELETE)
    ALTER ROLE db_datawriter ADD MEMBER [db-write-user];
    
    -- Grant CONNECT permission
    GRANT CONNECT TO [db-write-user];
    
    -- Grant EXECUTE permission on stored procedures
    GRANT EXECUTE TO [db-write-user];
    
    -- Grant explicit EXECUTE on MergeDetectionsFromStaging
    GRANT EXECUTE ON dbo.MergeDetectionsFromStaging TO [db-write-user];
    
    -- Grant VIEW DEFINITION to see object definitions
    GRANT VIEW DEFINITION TO [db-write-user];
    
    -- Grant explicit permissions on detectionsStaging table
    -- ALTER is required for TRUNCATE TABLE in the merge procedure
    GRANT SELECT, INSERT, UPDATE, DELETE, ALTER ON dbo.detectionsStaging TO [db-write-user];
    
    -- Grant SELECT on detections (for verification queries)
    GRANT SELECT ON dbo.detections TO [db-write-user];
    
    PRINT 'Write user permissions granted';
END
ELSE
    PRINT 'WARNING: Login db-write-user does not exist. Create it on master database first.';
GO

-- =====================================================================
-- PART 7: Create Managed Identity User (Container Apps Job)
-- =====================================================================

PRINT '';
PRINT 'PART 7: Creating managed identity user for <your-container-app-job-name>...';
PRINT 'NOTE: This requires an Azure AD admin connection to the database.';
PRINT '      The Container Apps Job must have a system-assigned managed identity enabled.';
GO

-- Create user from the managed identity (skip if already exists)
-- NOTE: CREATE USER ... FROM EXTERNAL PROVIDER must be run by an Azure AD admin
IF NOT EXISTS (SELECT * FROM sys.database_principals WHERE name = '<your-container-app-job-name>')
BEGIN
    CREATE USER [<your-container-app-job-name>] FROM EXTERNAL PROVIDER;
    PRINT 'Created user: <your-container-app-job-name> (managed identity)';
END
ELSE
    PRINT 'User <your-container-app-job-name> already exists';
GO

-- Grant identical permissions as db-write-user
ALTER ROLE db_datareader ADD MEMBER [<your-container-app-job-name>];
ALTER ROLE db_datawriter ADD MEMBER [<your-container-app-job-name>];

GRANT CONNECT TO [<your-container-app-job-name>];

GRANT EXECUTE TO [<your-container-app-job-name>];
GRANT EXECUTE ON dbo.MergeDetectionsFromStaging TO [<your-container-app-job-name>];

GRANT VIEW DEFINITION TO [<your-container-app-job-name>];

-- ALTER is required for TRUNCATE TABLE in the merge procedure
GRANT SELECT, INSERT, UPDATE, DELETE, ALTER ON dbo.detectionsStaging TO [<your-container-app-job-name>];

GRANT SELECT ON dbo.detections TO [<your-container-app-job-name>];

PRINT 'Managed identity user permissions granted';
GO



-- =====================================================================
-- Summary
-- =====================================================================

PRINT '';
PRINT '========================================';
PRINT 'Database Setup Completed!';
PRINT '========================================';
PRINT '';
PRINT 'Objects created:';
PRINT '  - Table: dbo.detections (main detection storage)';
PRINT '  - Table: dbo.detectionsStaging (batch processing staging)';
PRINT '  - Table: dbo.detection_classes (class name lookup)';
PRINT '  - Procedure: dbo.MergeDetectionsFromStaging';
PRINT '  - User: db-read-only-user (if login exists)';
PRINT '  - User: db-write-user (if login exists)';
PRINT '  - User: <your-container-app-job-name> (managed identity, if Azure AD admin)';
PRINT '';
PRINT 'Usage example:';
PRINT '  -- Insert batch data into staging (detectionHash is auto-computed):';
PRINT '  INSERT INTO detectionsStaging (class, confidence, feederID, imageName, x1, y1, x2, y2)';
PRINT '  VALUES (1, 0.95, NEWID(), ''image.jpg'', 100, 200, 300, 400);';
PRINT '';
PRINT '  -- Merge staging data to main table (same transaction OK):';
PRINT '  EXEC MergeDetectionsFromStaging;';
PRINT '';
PRINT 'Detection identity:';
PRINT '  - Duplicates detected via SHA2_256 hash of: imageName|class|rounded_bbox';
PRINT '  - Bbox coordinates rounded to 2 decimal places for hash stability';
PRINT '  - imageName should be globally unique (e.g., feederGUID_timestamp.jpg)';
PRINT '';
PRINT 'To create logins (run on master database):';
PRINT '  CREATE LOGIN [db-read-only-user] WITH PASSWORD = ''<secure-password>'';';
PRINT '  CREATE LOGIN [db-write-user] WITH PASSWORD = ''<secure-password>'';';
PRINT '';
GO
