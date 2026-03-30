"""
Quick fix: Grant permissions on detectionsStaging to write user
Run this if you get "Cannot find the object detectionsStaging" errors
"""

import sys
from execute_sql import AzureSQLExecutor


def main():
    """Grant permissions on staging table to write user"""
    
    print("=" * 60)
    print("Grant detectionsStaging Permissions to Write User")
    print("=" * 60)
    print()
    
    print("This will grant SELECT, INSERT, UPDATE, DELETE permissions")
    print("on detectionsStaging table to db-write-user")
    print()
    
    # Choose authentication method
    print("Select authentication method:")
    print("  1. SQL Authentication (admin credentials from Key Vault)")
    print("  2. EntraID (Azure AD) Authentication")
    auth_choice = input("Enter choice (1 or 2) [default: 1]: ").strip() or "1"
    
    use_entra_id = (auth_choice == "2")
    
    print()
    print("Connecting to database...")
    
    # Create executor
    executor = AzureSQLExecutor(use_entra_id=use_entra_id)
    
    try:
        # Execute grant permissions script
        print()
        print("Granting permissions...")
        print("-" * 60)
        executor.execute_script_file('grant_writeuser_permissions.sql')
        print("-" * 60)
        print()
        print("✅ Permissions granted successfully!")
        print()
        print("The write user can now:")
        print("  - INSERT into detectionsStaging")
        print("  - Execute MergeDetectionsFromStaging")
        print()
        
    except Exception as e:
        print(f"✗ Failed to grant permissions: {e}")
        print()
        print("Make sure:")
        print("  1. You're using admin credentials")
        print("  2. The detectionsStaging table exists (run migration first)")
        print("  3. The db-write-user exists (run create_writeuser.py first)")
        sys.exit(1)
    finally:
        executor.close()


if __name__ == "__main__":
    main()
