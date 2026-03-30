-- Migration Script: Add bounding box columns and create staging table
-- This script updates the existing detections table and creates detectionsStaging

-- =====================================================================
-- PART 1: Add bounding box columns to existing detections table
-- =====================================================================

PRINT 'Adding bounding box columns to detections table...'
GO

-- Check if columns already exist before adding them
IF NOT EXISTS (SELECT * FROM sys.columns WHERE object_id = OBJECT_ID(N'dbo.detections') AND name = 'x1')
BEGIN
    ALTER TABLE detections ADD x1 FLOAT NULL;
    PRINT 'Added column: x1';
END
ELSE
    PRINT 'Column x1 already exists, skipping...';
GO

IF NOT EXISTS (SELECT * FROM sys.columns WHERE object_id = OBJECT_ID(N'dbo.detections') AND name = 'y1')
BEGIN
    ALTER TABLE detections ADD y1 FLOAT NULL;
    PRINT 'Added column: y1';
END
ELSE
    PRINT 'Column y1 already exists, skipping...';
GO

IF NOT EXISTS (SELECT * FROM sys.columns WHERE object_id = OBJECT_ID(N'dbo.detections') AND name = 'x2')
BEGIN
    ALTER TABLE detections ADD x2 FLOAT NULL;
    PRINT 'Added column: x2';
END
ELSE
    PRINT 'Column x2 already exists, skipping...';
GO

IF NOT EXISTS (SELECT * FROM sys.columns WHERE object_id = OBJECT_ID(N'dbo.detections') AND name = 'y2')
BEGIN
    ALTER TABLE detections ADD y2 FLOAT NULL;
    PRINT 'Added column: y2';
END
ELSE
    PRINT 'Column y2 already exists, skipping...';
GO

-- Add descriptions for new columns
EXEC sp_addextendedproperty 
    @name = N'MS_Description', 
    @value = N'Bounding box top-left X coordinate',
    @level0type = N'SCHEMA', @level0name = 'dbo',
    @level1type = N'TABLE', @level1name = 'detections',
    @level2type = N'COLUMN', @level2name = 'x1';
GO

EXEC sp_addextendedproperty 
    @name = N'MS_Description', 
    @value = N'Bounding box top-left Y coordinate',
    @level0type = N'SCHEMA', @level0name = 'dbo',
    @level1type = N'TABLE', @level1name = 'detections',
    @level2type = N'COLUMN', @level2name = 'y1';
GO

EXEC sp_addextendedproperty 
    @name = N'MS_Description', 
    @value = N'Bounding box bottom-right X coordinate',
    @level0type = N'SCHEMA', @level0name = 'dbo',
    @level1type = N'TABLE', @level1name = 'detections',
    @level2type = N'COLUMN', @level2name = 'x2';
GO

EXEC sp_addextendedproperty 
    @name = N'MS_Description', 
    @value = N'Bounding box bottom-right Y coordinate',
    @level0type = N'SCHEMA', @level0name = 'dbo',
    @level1type = N'TABLE', @level1name = 'detections',
    @level2type = N'COLUMN', @level2name = 'y2';
GO

PRINT 'Bounding box columns added successfully to detections table';
GO

-- Add unique constraint to prevent duplicates
IF NOT EXISTS (
    SELECT * FROM sys.indexes 
    WHERE object_id = OBJECT_ID(N'dbo.detections') 
    AND name = N'UQ_Detections'
)
BEGIN
    ALTER TABLE detections ADD CONSTRAINT UQ_Detections UNIQUE (
        imageName, class, x1, y1, x2, y2
    );
    PRINT 'Added unique constraint UQ_Detections';
END
ELSE
    PRINT 'Unique constraint UQ_Detections already exists, skipping...';
GO

-- =====================================================================
-- PART 2: Create detectionsStaging table
-- =====================================================================

PRINT 'Creating detectionsStaging table...'
GO

-- Drop table if it exists (for re-running the script)
IF OBJECT_ID('dbo.detectionsStaging', 'U') IS NOT NULL
BEGIN
    DROP TABLE dbo.detectionsStaging;
    PRINT 'Dropped existing detectionsStaging table';
END
GO

CREATE TABLE detectionsStaging (
    -- Detection class/category (bird species, etc.)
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
    
    -- Bounding box coordinates
    x1 FLOAT NULL,
    y1 FLOAT NULL,
    x2 FLOAT NULL,
    y2 FLOAT NULL,
    
    -- Indexes for common query patterns
    INDEX IX_detectionsStaging_timestamp (timestamp DESC),
    INDEX IX_detectionsStaging_feederID (feederID),
    INDEX IX_detectionsStaging_class (class)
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

-- Grant permissions on staging table to write user if exists
IF EXISTS (SELECT * FROM sys.database_principals WHERE name = 'db-write-user')
BEGIN
    GRANT SELECT, INSERT, UPDATE, DELETE ON dbo.detectionsStaging TO [db-write-user];
    PRINT 'Granted permissions on detectionsStaging to db-write-user';
END
GO

-- =====================================================================
-- PART 3: Create stored procedure for merging staging to main table
-- =====================================================================

PRINT 'Creating merge stored procedure...'
GO

-- Drop procedure if exists
IF OBJECT_ID('dbo.MergeDetectionsFromStaging', 'P') IS NOT NULL
BEGIN
    DROP PROCEDURE dbo.MergeDetectionsFromStaging;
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
    
    -- No BEGIN TRANSACTION here - caller handles staging insert transaction
    -- This procedure should be called AFTER staging inserts are committed
    
    -- Use MERGE for idempotent operation (safe to rerun)
    -- ISNULL handles NULL bbox coordinates properly (NULL = NULL is UNKNOWN, not TRUE)
    MERGE dbo.detections AS target
    USING dbo.detectionsStaging AS src
    ON (
        target.imageName = src.imageName AND
        target.class = src.class AND
        ISNULL(target.x1, -1) = ISNULL(src.x1, -1) AND
        ISNULL(target.y1, -1) = ISNULL(src.y1, -1) AND
        ISNULL(target.x2, -1) = ISNULL(src.x2, -1) AND
        ISNULL(target.y2, -1) = ISNULL(src.y2, -1)
    )
    WHEN NOT MATCHED THEN
        INSERT (class, confidence, timestamp, feederID, imageName, x1, y1, x2, y2)
        VALUES (src.class, src.confidence, src.timestamp, src.feederID, src.imageName, 
                src.x1, src.y1, src.x2, src.y2);
    
    SET @RowsInserted = @@ROWCOUNT;
    
    -- Always clear staging table, even if some rows were duplicates
    -- Note: TRUNCATE runs under procedure owner's (dbo) permissions
    -- Write user doesn't need direct TRUNCATE permission (ownership chaining)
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
    @value = N'Idempotently merges records from detectionsStaging to detections. Call AFTER committing staging inserts. Skips duplicates and always clears staging.',
    @level0type = N'SCHEMA', @level0name = 'dbo',
    @level1type = N'PROCEDURE', @level1name = 'MergeDetectionsFromStaging';
GO

-- Grant EXECUTE permission to write user if it exists
IF EXISTS (SELECT * FROM sys.database_principals WHERE name = 'db-write-user')
BEGIN
    GRANT EXECUTE ON dbo.MergeDetectionsFromStaging TO [db-write-user];
    PRINT 'Granted EXECUTE permission on MergeDetectionsFromStaging to db-write-user';
END
GO

PRINT 'Merge stored procedure created successfully';
GO

-- =====================================================================
-- Summary
-- =====================================================================

PRINT '';
PRINT '========================================';
PRINT 'Migration completed successfully!';
PRINT '========================================';
PRINT '';
PRINT 'Changes applied:';
PRINT '  1. Added bounding box columns (x1, y1, x2, y2) to detections table';
PRINT '  2. Added unique constraint on (imageName, class, x1, y1, x2, y2)';
PRINT '  3. Created detectionsStaging table for batch processing';
PRINT '  4. Created idempotent MergeDetectionsFromStaging stored procedure';
PRINT '';
PRINT 'Usage:';
PRINT '  -- Insert batch data into staging:';
PRINT '  INSERT INTO detectionsStaging (class, confidence, feederID, imageName, x1, y1, x2, y2)';
PRINT '  VALUES (1, 0.95, NEWID(), ''image.jpg'', 100, 200, 300, 400);';
PRINT '';
PRINT '  -- Merge staging data to main table:';
PRINT '  EXEC MergeDetectionsFromStaging;';
PRINT '';
GO
