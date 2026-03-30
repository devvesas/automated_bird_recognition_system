-- =====================================================================
-- Test Script: Verify db-write-user Permissions
-- =====================================================================
-- Run this script connected as db-write-user to verify permissions
-- 
-- Tests:
--   1. INSERT into detectionsStaging
--   2. EXEC MergeDetectionsFromStaging
--   3. COMMIT (implicit via autocommit or explicit)
-- =====================================================================

PRINT '========================================';
PRINT 'Testing db-write-user Permissions';
PRINT '========================================';
PRINT '';

-- Show current user
PRINT 'Connected as: ' + SUSER_NAME();
PRINT 'Database user: ' + USER_NAME();
PRINT '';

-- Step 1: Insert test row into staging
PRINT '1. Testing INSERT into detectionsStaging...';

BEGIN TRY
    INSERT INTO dbo.detectionsStaging (class, confidence, feederID, imageName, x1, y1, x2, y2)
    VALUES (
        0,                                              -- class
        0.95,                                           -- confidence
        '00000000-0000-0000-0000-000000000001',         -- feederID (test GUID)
        'permission_test_' + CONVERT(NVARCHAR(50), GETUTCDATE(), 126) + '.jpg',  -- unique imageName
        10.123,                                         -- x1
        20.456,                                         -- y1
        100.789,                                        -- x2
        200.012                                         -- y2
    );
    PRINT '   OK: INSERT succeeded';
END TRY
BEGIN CATCH
    PRINT '   FAILED: ' + ERROR_MESSAGE();
END CATCH

PRINT '';

-- Step 2: Execute merge procedure
PRINT '2. Testing EXEC MergeDetectionsFromStaging...';

BEGIN TRY
    DECLARE @RowsInserted INT;
    EXEC @RowsInserted = dbo.MergeDetectionsFromStaging;
    PRINT '   OK: Procedure executed, rows inserted: ' + CAST(@RowsInserted AS NVARCHAR(10));
END TRY
BEGIN CATCH
    PRINT '   FAILED: ' + ERROR_MESSAGE();
END CATCH

PRINT '';

-- Step 3: Verify the row was inserted
PRINT '3. Verifying row in detections table...';

BEGIN TRY
    DECLARE @Count INT;
    SELECT @Count = COUNT(*) 
    FROM dbo.detections 
    WHERE imageName LIKE 'permission_test_%';
    
    IF @Count > 0
        PRINT '   OK: Found ' + CAST(@Count AS NVARCHAR(10)) + ' test row(s) in detections';
    ELSE
        PRINT '   WARNING: No test rows found (may have been duplicate)';
END TRY
BEGIN CATCH
    PRINT '   FAILED: ' + ERROR_MESSAGE();
END CATCH

PRINT '';

-- Cleanup (optional - delete test data)
PRINT '4. Cleaning up test data...';

BEGIN TRY
    DELETE FROM dbo.detections WHERE imageName LIKE 'permission_test_%';
    PRINT '   OK: Test data cleaned up';
END TRY
BEGIN CATCH
    PRINT '   FAILED: ' + ERROR_MESSAGE();
END CATCH

PRINT '';
PRINT '========================================';
PRINT 'Permission Test Complete';
PRINT '========================================';
GO
