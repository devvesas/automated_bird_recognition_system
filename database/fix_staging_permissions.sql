-- Quick fix: Grant ALTER permission on detectionsStaging
-- Run this as admin to fix the TRUNCATE permission issue

GRANT ALTER ON dbo.detectionsStaging TO [db-write-user];

PRINT 'Granted ALTER on detectionsStaging to db-write-user';
PRINT 'TRUNCATE TABLE will now work in MergeDetectionsFromStaging';
