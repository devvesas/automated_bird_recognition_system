"""
Run Database Migration Script
Executes the migration to add bounding boxes and create staging table
"""

import sys
from execute_sql import AzureSQLExecutor


def main():
    """Execute the migration script"""
    
    print("=" * 60)
    print("Database Migration: Add Bounding Boxes & Staging Table")
    print("=" * 60)
    print()
    
    # Ask for confirmation
    print("This migration will:")
    print("  1. Add bounding box columns (x1, y1, x2, y2) to detections table")
    print("  2. Add unique constraint to prevent duplicate detections")
    print("  3. Create detectionsStaging table for batch processing")
    print("  4. Create MergeDetectionsFromStaging stored procedure (idempotent)")
    print()
    
    confirm = input("Continue with migration? (yes/no): ").strip().lower()
    if confirm not in ['yes', 'y']:
        print("Migration cancelled.")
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
        # Execute migration script
        print()
        print("Executing migration script...")
        print("-" * 60)
        executor.execute_script_file('migrate_add_bounding_boxes.sql')
        print("-" * 60)
        print()
        print("✓ Migration completed successfully!")
        print()
        
        # Show example usage
        print("Example usage:")
        print()
        print("-- Insert to staging table:")
        print("INSERT INTO detectionsStaging")
        print("  (class, confidence, feederID, imageName, x1, y1, x2, y2)")
        print("VALUES")
        print("  (1, 0.95, NEWID(), 'image.jpg', 100.5, 200.5, 300.5, 400.5);")
        print()
        print("-- Merge staging to main table (idempotent - safe to rerun):")
        print("EXEC MergeDetectionsFromStaging;")
        print()
        print("✓ Duplicate detections are automatically prevented")
        print("✓ Safe to rerun if job crashes mid-process")
        print()
        
    except Exception as e:
        print(f"✗ Migration failed: {e}")
        sys.exit(1)
    finally:
        executor.close()


if __name__ == "__main__":
    main()
