-- Migration Script: Convert absolute coordinates to normalized coordinates
-- Image dimensions: 1280 x 720
-- 
-- This script normalizes bounding box coordinates that were accidentally
-- stored as absolute pixel values instead of normalized 0-1 values.
--
-- IMPORTANT: Run this script only ONCE. Re-running will corrupt the data.

SET NOCOUNT ON;

PRINT '========================================';
PRINT 'Starting coordinate normalization migration';
PRINT 'Image dimensions: 1280 x 720';
PRINT '========================================';
PRINT '';

-- =====================================================================
-- STEP 1: Check current data state
-- =====================================================================

PRINT 'STEP 1: Analyzing current data...';

DECLARE @TotalRows INT;
DECLARE @AbsoluteCoordRows INT;
DECLARE @AlreadyNormalizedRows INT;

SELECT @TotalRows = COUNT(*) FROM dbo.detections WHERE x1 IS NOT NULL;

-- Count rows that appear to have absolute coordinates (any value > 1)
SELECT @AbsoluteCoordRows = COUNT(*) 
FROM dbo.detections 
WHERE x1 IS NOT NULL 
  AND (x1 > 1 OR y1 > 1 OR x2 > 1 OR y2 > 1);

-- Count rows that appear already normalized (all values between 0 and 1)
SELECT @AlreadyNormalizedRows = COUNT(*) 
FROM dbo.detections 
WHERE x1 IS NOT NULL 
  AND x1 >= 0 AND x1 <= 1
  AND y1 >= 0 AND y1 <= 1
  AND x2 >= 0 AND x2 <= 1
  AND y2 >= 0 AND y2 <= 1;

PRINT CONCAT('Total rows with coordinates: ', @TotalRows);
PRINT CONCAT('Rows with absolute coordinates (>1): ', @AbsoluteCoordRows);
PRINT CONCAT('Rows already normalized (0-1): ', @AlreadyNormalizedRows);
PRINT '';

IF @AbsoluteCoordRows = 0
BEGIN
    PRINT 'WARNING: No rows found with absolute coordinates. Migration may have already been applied.';
    PRINT 'Aborting to prevent double-normalization.';
    RETURN;
END

-- =====================================================================
-- STEP 2: Show sample data before migration
-- =====================================================================

PRINT 'STEP 2: Sample data BEFORE normalization (top 5 rows):';
SELECT TOP 5 
    id,
    imageName,
    class,
    CAST(x1 AS DECIMAL(10,4)) as x1,
    CAST(y1 AS DECIMAL(10,4)) as y1,
    CAST(x2 AS DECIMAL(10,4)) as x2,
    CAST(y2 AS DECIMAL(10,4)) as y2
FROM dbo.detections 
WHERE x1 IS NOT NULL
ORDER BY id;
PRINT '';

-- =====================================================================
-- STEP 3: Drop unique constraint (coordinates are part of it)
-- =====================================================================

PRINT 'STEP 3: Temporarily dropping unique constraint...';

IF EXISTS (
    SELECT * FROM sys.indexes 
    WHERE object_id = OBJECT_ID(N'dbo.detections') 
    AND name = N'UQ_Detections'
)
BEGIN
    ALTER TABLE dbo.detections DROP CONSTRAINT UQ_Detections;
    PRINT 'Dropped constraint UQ_Detections';
END
ELSE
    PRINT 'Constraint UQ_Detections does not exist, skipping...';
GO

-- =====================================================================
-- STEP 4: Normalize coordinates
-- =====================================================================

PRINT '';
PRINT 'STEP 4: Normalizing coordinates...';
PRINT '  x1, x2 divided by 1280';
PRINT '  y1, y2 divided by 720';

-- Only update rows that have absolute coordinates (values > 1)
-- This prevents double-normalization if script is run twice
UPDATE dbo.detections
SET 
    x1 = x1 / 1280.0,
    y1 = y1 / 720.0,
    x2 = x2 / 1280.0,
    y2 = y2 / 720.0
WHERE x1 IS NOT NULL
  AND (x1 > 1 OR y1 > 1 OR x2 > 1 OR y2 > 1);

DECLARE @RowsUpdated INT = @@ROWCOUNT;
PRINT CONCAT('Rows updated: ', @RowsUpdated);
GO

-- =====================================================================
-- STEP 5: Verify normalization
-- =====================================================================

PRINT '';
PRINT 'STEP 5: Verifying normalization...';

DECLARE @OutOfRangeCount INT;
SELECT @OutOfRangeCount = COUNT(*)
FROM dbo.detections
WHERE x1 IS NOT NULL
  AND (x1 < 0 OR x1 > 1 OR y1 < 0 OR y1 > 1 OR x2 < 0 OR x2 > 1 OR y2 < 0 OR y2 > 1);

IF @OutOfRangeCount > 0
BEGIN
    PRINT CONCAT('WARNING: ', @OutOfRangeCount, ' rows have coordinates outside 0-1 range after normalization!');
    PRINT 'This may indicate some coordinates were already normalized or the image dimensions are different.';
    
    -- Show problematic rows
    SELECT TOP 10 
        id, imageName, class,
        CAST(x1 AS DECIMAL(10,6)) as x1,
        CAST(y1 AS DECIMAL(10,6)) as y1,
        CAST(x2 AS DECIMAL(10,6)) as x2,
        CAST(y2 AS DECIMAL(10,6)) as y2
    FROM dbo.detections
    WHERE x1 IS NOT NULL
      AND (x1 < 0 OR x1 > 1 OR y1 < 0 OR y1 > 1 OR x2 < 0 OR x2 > 1 OR y2 < 0 OR y2 > 1);
END
ELSE
    PRINT 'All coordinates are now in valid normalized range (0-1)';
GO

-- Show sample after migration
PRINT '';
PRINT 'Sample data AFTER normalization (top 5 rows):';
SELECT TOP 5 
    id,
    imageName,
    class,
    CAST(x1 AS DECIMAL(10,6)) as x1,
    CAST(y1 AS DECIMAL(10,6)) as y1,
    CAST(x2 AS DECIMAL(10,6)) as x2,
    CAST(y2 AS DECIMAL(10,6)) as y2
FROM dbo.detections 
WHERE x1 IS NOT NULL
ORDER BY id;
GO

-- =====================================================================
-- STEP 6: Check for duplicates before recreating constraint
-- =====================================================================

PRINT '';
PRINT 'STEP 6: Checking for duplicates after normalization...';

DECLARE @DuplicateCount INT;

WITH Duplicates AS (
    SELECT 
        imageName, class, x1, y1, x2, y2,
        COUNT(*) as cnt
    FROM dbo.detections
    GROUP BY imageName, class, x1, y1, x2, y2
    HAVING COUNT(*) > 1
)
SELECT @DuplicateCount = COUNT(*) FROM Duplicates;

IF @DuplicateCount > 0
BEGIN
    PRINT CONCAT('WARNING: Found ', @DuplicateCount, ' duplicate combinations after normalization!');
    PRINT 'These duplicates must be resolved before the unique constraint can be restored.';
    PRINT '';
    PRINT 'Duplicate records (keeping the one with lowest id, deleting others):';
    
    -- Show duplicates
    SELECT TOP 10 
        d.id, d.imageName, d.class,
        CAST(d.x1 AS DECIMAL(10,6)) as x1,
        CAST(d.y1 AS DECIMAL(10,6)) as y1,
        CAST(d.x2 AS DECIMAL(10,6)) as x2,
        CAST(d.y2 AS DECIMAL(10,6)) as y2
    FROM dbo.detections d
    INNER JOIN (
        SELECT imageName, class, x1, y1, x2, y2
        FROM dbo.detections
        GROUP BY imageName, class, x1, y1, x2, y2
        HAVING COUNT(*) > 1
    ) dup ON d.imageName = dup.imageName 
         AND d.class = dup.class
         AND ISNULL(d.x1, -1) = ISNULL(dup.x1, -1)
         AND ISNULL(d.y1, -1) = ISNULL(dup.y1, -1)
         AND ISNULL(d.x2, -1) = ISNULL(dup.x2, -1)
         AND ISNULL(d.y2, -1) = ISNULL(dup.y2, -1)
    ORDER BY d.imageName, d.class, d.id;
    
    -- Remove duplicates (keep lowest id)
    PRINT '';
    PRINT 'Removing duplicate records (keeping record with lowest id)...';
    
    WITH CTE AS (
        SELECT id,
               ROW_NUMBER() OVER (
                   PARTITION BY imageName, class, 
                                ISNULL(x1, -1), ISNULL(y1, -1), 
                                ISNULL(x2, -1), ISNULL(y2, -1)
                   ORDER BY id
               ) as rn
        FROM dbo.detections
    )
    DELETE FROM CTE WHERE rn > 1;
    
    DECLARE @DuplicatesRemoved INT = @@ROWCOUNT;
    PRINT CONCAT('Removed ', @DuplicatesRemoved, ' duplicate records');
END
ELSE
    PRINT 'No duplicates found - safe to recreate unique constraint';
GO

-- =====================================================================
-- STEP 7: Recreate unique constraint
-- =====================================================================

PRINT '';
PRINT 'STEP 7: Recreating unique constraint...';

IF NOT EXISTS (
    SELECT * FROM sys.indexes 
    WHERE object_id = OBJECT_ID(N'dbo.detections') 
    AND name = N'UQ_Detections'
)
BEGIN
    ALTER TABLE dbo.detections ADD CONSTRAINT UQ_Detections UNIQUE (
        imageName, class, x1, y1, x2, y2
    );
    PRINT 'Recreated constraint UQ_Detections';
END
ELSE
    PRINT 'Constraint UQ_Detections already exists';
GO

-- =====================================================================
-- STEP 8: Update staging table procedure if needed
-- =====================================================================

-- The stored procedure MergeDetectionsFromStaging should still work
-- as it matches on the same columns

-- =====================================================================
-- Summary
-- =====================================================================

PRINT '';
PRINT '========================================';
PRINT 'Migration completed successfully!';
PRINT '========================================';
PRINT '';
PRINT 'Summary:';
PRINT '  - Coordinates normalized from absolute pixels to 0-1 range';
PRINT '  - x1, x2 divided by 1280 (image width)';
PRINT '  - y1, y2 divided by 720 (image height)';
PRINT '  - Unique constraint restored';
PRINT '';
PRINT 'IMPORTANT: Future detections should use normalized coordinates!';
PRINT '';
GO
