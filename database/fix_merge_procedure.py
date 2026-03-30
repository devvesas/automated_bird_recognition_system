"""
Fix MergeDetectionsFromStaging Stored Procedure
Updates the stored procedure to handle NULL bbox coordinates properly
"""

import sys
from execute_sql import AzureSQLExecutor


def main():
    """Execute the fix script for the stored procedure"""
    
    print("=" * 60)
    print("Fix MergeDetectionsFromStaging Stored Procedure")
    print("=" * 60)
    print()
    
    print("This will update the stored procedure to:")
    print("  - Use ISNULL() for proper NULL handling in MERGE ON clause")
    print("  - Fix transaction management")
    print("  - Improve error handling")
    print()
    
    confirm = input("Continue? (yes/no): ").strip().lower()
    if confirm not in ['yes', 'y']:
        print("Cancelled.")
        sys.exit(0)
    
    print()
    
    # Choose authentication method
    print("Select authentication method:")
    print("  1. SQL Authentication (uses credentials from env vars or Key Vault)")
    print("  2. EntraID (Azure AD) Authentication")
    auth_choice = input("Enter choice (1 or 2) [default: 1]: ").strip() or "1"
    
    use_entra_id = (auth_choice == "2")
    
    print()
    print("Connecting to database...")
    
    # Create executor
    executor = AzureSQLExecutor(use_entra_id=use_entra_id)
    
    try:
        # Execute fix script
        print()
        print("Executing fix script...")
        print("-" * 60)
        executor.execute_script_file('fix_merge_procedure.sql')
        print("-" * 60)
        print()
        print("✓ Stored procedure updated successfully!")
        print()
        print("The procedure now correctly handles NULL bounding boxes.")
        print("You can safely rerun your batch processing job.")
        print()
        
    except Exception as e:
        print(f"✗ Fix failed: {e}")
        sys.exit(1)
    finally:
        executor.close()


if __name__ == "__main__":
    main()
