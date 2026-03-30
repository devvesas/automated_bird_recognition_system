-- =====================================================================
-- List all database users and their permissions
-- Run this on the target Azure SQL Database with admin privileges
-- =====================================================================

-- 1. All database users with their type and authentication
SELECT 
    dp.name AS [User],
    dp.type_desc AS [Type],
    dp.authentication_type_desc AS [Authentication],
    dp.create_date AS [Created],
    dp.modify_date AS [Modified]
FROM sys.database_principals dp
WHERE dp.type IN ('S', 'U', 'E', 'X')  -- SQL user, Windows user, External user, External group
  AND dp.name NOT IN ('dbo', 'guest', 'INFORMATION_SCHEMA', 'sys')
ORDER BY dp.name;
GO

-- 2. Database role memberships per user
SELECT 
    u.name AS [User],
    r.name AS [Role]
FROM sys.database_role_members rm
JOIN sys.database_principals u ON rm.member_principal_id = u.principal_id
JOIN sys.database_principals r ON rm.role_principal_id = r.principal_id
WHERE u.name NOT IN ('dbo', 'guest', 'INFORMATION_SCHEMA', 'sys')
ORDER BY u.name, r.name;
GO

-- 3. Explicit permissions granted to each user
SELECT 
    dp.name AS [User],
    perm.state_desc AS [State],
    perm.permission_name AS [Permission],
    CASE perm.class
        WHEN 0 THEN 'DATABASE'
        WHEN 1 THEN OBJECT_NAME(perm.major_id)
        WHEN 3 THEN SCHEMA_NAME(perm.major_id)
        ELSE CAST(perm.class_desc AS NVARCHAR(128))
    END AS [Object]
FROM sys.database_permissions perm
JOIN sys.database_principals dp ON perm.grantee_principal_id = dp.principal_id
WHERE dp.name NOT IN ('dbo', 'guest', 'INFORMATION_SCHEMA', 'sys', 'public')
  AND dp.type IN ('S', 'U', 'E', 'X')
ORDER BY dp.name, perm.permission_name;
GO
