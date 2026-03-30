-- Fix MergeDetectionsFromStaging Stored Procedure
-- Updated to use detectionHash for fast, reliable duplicate detection

PRINT 'Updating MergeDetectionsFromStaging stored procedure...'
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

-- Grant EXECUTE permission to write user if it exists
IF EXISTS (SELECT * FROM sys.database_principals WHERE name = 'db-write-user')
BEGIN
    GRANT EXECUTE ON dbo.MergeDetectionsFromStaging TO [db-write-user];
    -- ALTER is required for TRUNCATE TABLE inside the procedure
    GRANT ALTER ON dbo.detectionsStaging TO [db-write-user];
    PRINT 'Granted EXECUTE and ALTER permissions to db-write-user';
END
GO

PRINT 'Stored procedure updated successfully!';
PRINT '';
PRINT 'Key features:';
PRINT '  1. MERGE uses detectionHash for fast duplicate detection';
PRINT '  2. Hash = SHA2_256(imageName|class|rounded_bbox)';
PRINT '  3. Bbox rounded to 2 decimals for hash stability';
PRINT '  4. TRUNCATE always clears staging after merge';
PRINT '  5. Reports inserted vs skipped counts';
PRINT '';
PRINT 'The procedure handles:';
PRINT '  - NULL bounding box coordinates (via ISNULL in hash)';
PRINT '  - Duplicate detections (skips via hash match)';
PRINT '  - Float precision issues (via rounding before hash)';
PRINT '';
PRINT 'Usage (same transaction OK):';
PRINT '  1. INSERT INTO detectionsStaging ...';
PRINT '  2. EXEC MergeDetectionsFromStaging;';
PRINT '  3. COMMIT;';
GO
