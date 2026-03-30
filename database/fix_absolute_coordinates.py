"""
Migration Script: Convert absolute coordinates to normalized coordinates
Image dimensions: 1280 x 720

This script normalizes bounding box coordinates that were accidentally
stored as absolute pixel values instead of normalized 0-1 values.

Usage:
    python fix_absolute_coordinates.py [--dry-run]
    
Options:
    --dry-run    Show what would be changed without making changes
"""

import argparse
import sys
from typing import List, Dict, Any
from execute_sql import AzureSQLExecutor


def analyze_data(executor: AzureSQLExecutor) -> Dict[str, Any]:
    """Analyze current state of coordinate data"""
    
    stats = {}
    
    # Total rows with coordinates
    result = executor.execute_query(
        "SELECT COUNT(*) as cnt FROM dbo.detections WHERE x1 IS NOT NULL"
    )
    stats['total_with_coords'] = result[0]['cnt']
    
    # Rows with absolute coordinates (any value > 1)
    result = executor.execute_query("""
        SELECT COUNT(*) as cnt 
        FROM dbo.detections 
        WHERE x1 IS NOT NULL 
          AND (x1 > 1 OR y1 > 1 OR x2 > 1 OR y2 > 1)
    """)
    stats['absolute_coords'] = result[0]['cnt']
    
    # Rows already normalized
    result = executor.execute_query("""
        SELECT COUNT(*) as cnt 
        FROM dbo.detections 
        WHERE x1 IS NOT NULL 
          AND x1 >= 0 AND x1 <= 1
          AND y1 >= 0 AND y1 <= 1
          AND x2 >= 0 AND x2 <= 1
          AND y2 >= 0 AND y2 <= 1
    """)
    stats['already_normalized'] = result[0]['cnt']
    
    return stats


def get_sample_data(executor: AzureSQLExecutor, limit: int = 5) -> List[Dict]:
    """Get sample rows for display"""
    return executor.execute_query(f"""
        SELECT TOP {limit}
            id, imageName, class, x1, y1, x2, y2
        FROM dbo.detections 
        WHERE x1 IS NOT NULL
        ORDER BY id
    """)


def check_duplicates_after_normalization(executor: AzureSQLExecutor) -> int:
    """Check for potential duplicates after normalization"""
    result = executor.execute_query("""
        WITH NormalizedCoords AS (
            SELECT 
                imageName, 
                class,
                ROUND(x1 / 1280.0, 10) as norm_x1,
                ROUND(y1 / 720.0, 10) as norm_y1,
                ROUND(x2 / 1280.0, 10) as norm_x2,
                ROUND(y2 / 720.0, 10) as norm_y2
            FROM dbo.detections
            WHERE x1 IS NOT NULL
              AND (x1 > 1 OR y1 > 1 OR x2 > 1 OR y2 > 1)
        )
        SELECT COUNT(*) as cnt
        FROM (
            SELECT imageName, class, norm_x1, norm_y1, norm_x2, norm_y2
            FROM NormalizedCoords
            GROUP BY imageName, class, norm_x1, norm_y1, norm_x2, norm_y2
            HAVING COUNT(*) > 1
        ) dups
    """)
    return result[0]['cnt']


def run_migration(executor: AzureSQLExecutor, dry_run: bool = False) -> None:
    """
    Run the coordinate normalization migration
    
    Args:
        executor: Database executor instance
        dry_run: If True, only show what would be done
    """
    
    IMAGE_WIDTH = 1280
    IMAGE_HEIGHT = 720
    
    print("=" * 60)
    print("Coordinate Normalization Migration")
    print(f"Image dimensions: {IMAGE_WIDTH} x {IMAGE_HEIGHT}")
    if dry_run:
        print("MODE: DRY RUN (no changes will be made)")
    print("=" * 60)
    print()
    
    # Step 1: Analyze
    print("Step 1: Analyzing current data...")
    stats = analyze_data(executor)
    print(f"  Total rows with coordinates: {stats['total_with_coords']}")
    print(f"  Rows with absolute coordinates (>1): {stats['absolute_coords']}")
    print(f"  Rows already normalized (0-1): {stats['already_normalized']}")
    print()
    
    if stats['absolute_coords'] == 0:
        print("WARNING: No rows found with absolute coordinates!")
        print("Migration may have already been applied. Aborting.")
        return
    
    # Step 2: Show sample before
    print("Step 2: Sample data BEFORE normalization:")
    samples = get_sample_data(executor, 5)
    for row in samples:
        print(f"  id={row['id']}: ({row['x1']:.4f}, {row['y1']:.4f}) -> ({row['x2']:.4f}, {row['y2']:.4f})")
    print()
    
    # Step 3: Check for potential duplicates
    print("Step 3: Checking for potential duplicates after normalization...")
    dup_count = check_duplicates_after_normalization(executor)
    if dup_count > 0:
        print(f"  WARNING: {dup_count} duplicate combinations will be created!")
        print("  The migration will remove duplicates (keeping lowest id)")
    else:
        print("  No duplicates will be created")
    print()
    
    if dry_run:
        print("DRY RUN: Would normalize coordinates as follows:")
        print(f"  x1_new = x1 / {IMAGE_WIDTH}")
        print(f"  y1_new = y1 / {IMAGE_HEIGHT}")
        print(f"  x2_new = x2 / {IMAGE_WIDTH}")
        print(f"  y2_new = y2 / {IMAGE_HEIGHT}")
        print()
        print("Sample after normalization (calculated, not applied):")
        for row in samples:
            print(f"  id={row['id']}: ({row['x1']/IMAGE_WIDTH:.6f}, {row['y1']/IMAGE_HEIGHT:.6f}) -> ({row['x2']/IMAGE_WIDTH:.6f}, {row['y2']/IMAGE_HEIGHT:.6f})")
        print()
        print("DRY RUN complete. No changes made.")
        return
    
    # Step 4: Drop unique constraint
    print("Step 4: Dropping unique constraint...")
    try:
        executor.execute_non_query("""
            IF EXISTS (
                SELECT * FROM sys.indexes 
                WHERE object_id = OBJECT_ID(N'dbo.detections') 
                AND name = N'UQ_Detections'
            )
            ALTER TABLE dbo.detections DROP CONSTRAINT UQ_Detections
        """)
        print("  Constraint dropped")
    except Exception as e:
        print(f"  Note: {e}")
    print()
    
    # Step 5: Normalize coordinates
    print("Step 5: Normalizing coordinates...")
    rows_updated = executor.execute_non_query(f"""
        UPDATE dbo.detections
        SET 
            x1 = x1 / {IMAGE_WIDTH}.0,
            y1 = y1 / {IMAGE_HEIGHT}.0,
            x2 = x2 / {IMAGE_WIDTH}.0,
            y2 = y2 / {IMAGE_HEIGHT}.0
        WHERE x1 IS NOT NULL
          AND (x1 > 1 OR y1 > 1 OR x2 > 1 OR y2 > 1)
    """)
    print(f"  Updated {rows_updated} rows")
    print()
    
    # Step 6: Remove duplicates
    print("Step 6: Removing any duplicates...")
    dups_removed = executor.execute_non_query("""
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
        DELETE FROM CTE WHERE rn > 1
    """)
    print(f"  Removed {dups_removed} duplicate rows")
    print()
    
    # Step 7: Verify
    print("Step 7: Verifying normalization...")
    stats_after = analyze_data(executor)
    print(f"  Rows now normalized: {stats_after['already_normalized']}")
    print(f"  Rows still absolute (should be 0): {stats_after['absolute_coords']}")
    
    if stats_after['absolute_coords'] > 0:
        print("  WARNING: Some rows still have absolute coordinates!")
    print()
    
    # Step 8: Show sample after
    print("Step 8: Sample data AFTER normalization:")
    samples_after = get_sample_data(executor, 5)
    for row in samples_after:
        print(f"  id={row['id']}: ({row['x1']:.6f}, {row['y1']:.6f}) -> ({row['x2']:.6f}, {row['y2']:.6f})")
    print()
    
    # Step 9: Recreate constraint
    print("Step 9: Recreating unique constraint...")
    try:
        executor.execute_non_query("""
            IF NOT EXISTS (
                SELECT * FROM sys.indexes 
                WHERE object_id = OBJECT_ID(N'dbo.detections') 
                AND name = N'UQ_Detections'
            )
            ALTER TABLE dbo.detections ADD CONSTRAINT UQ_Detections UNIQUE (
                imageName, class, x1, y1, x2, y2
            )
        """)
        print("  Constraint recreated")
    except Exception as e:
        print(f"  ERROR: Failed to recreate constraint: {e}")
        print("  This may indicate duplicate combinations still exist")
        raise
    print()
    
    print("=" * 60)
    print("Migration completed successfully!")
    print("=" * 60)
    print()
    print("Summary:")
    print(f"  - {rows_updated} rows normalized")
    print(f"  - {dups_removed} duplicates removed")
    print(f"  - Coordinates divided by ({IMAGE_WIDTH}, {IMAGE_HEIGHT})")
    print()
    print("IMPORTANT: Future detections should use normalized coordinates!")


def main():
    parser = argparse.ArgumentParser(
        description='Convert absolute bounding box coordinates to normalized (0-1) values'
    )
    parser.add_argument(
        '--dry-run', 
        action='store_true',
        help='Show what would be changed without making changes'
    )
    
    args = parser.parse_args()
    
    executor = AzureSQLExecutor(use_entra_id=False)
    
    try:
        print("Connecting to database...")
        executor.connect()
        print()
        
        run_migration(executor, dry_run=args.dry_run)
        
    except Exception as e:
        print(f"\nERROR: Migration failed: {e}")
        sys.exit(1)
    finally:
        executor.close()


if __name__ == "__main__":
    main()
