"""
Reimport Detections Script
Clears existing detections and reimports from label files using
the staging table + merge procedure to avoid duplicates on failures.

Label files: D:\workspace\blobDownload\labels\
Format: class x1 y1 x2 y2 confidence (space-separated, one detection per line)
Filename: {feederID}_{YYYYMMDD}_{HHMMSS}.txt

Environment variables for DB connection:
    DB_SERVER, DB_NAME, DB_USERNAME, DB_PASSWORD
"""

import os
import sys
import glob
from datetime import datetime
from pathlib import Path

# Add workspace to path so we can import the executor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from execute_sql import AzureSQLExecutor

LABELS_DIR = r"D:\workspace\blobDownload\labels"
BATCH_SIZE = 5000  # Rows per staging batch (not files)


def parse_filename(filename: str):
    """
    Parse feeder ID, timestamp, and image name from label filename.

    Example: 93bcc3a3-9014-40ed-bc29-f79ab7fceeee_20260228_164310.txt
    Returns: (feeder_id, timestamp, image_name)
    """
    stem = Path(filename).stem  # without .txt
    # GUID is first 36 chars (8-4-4-4-12)
    feeder_id = stem[:36]
    # Rest after the GUID underscore is YYYYMMDD_HHMMSS
    date_time_str = stem[37:]  # skip the underscore after GUID
    timestamp = datetime.strptime(date_time_str, "%Y%m%d_%H%M%S")
    image_name = stem + ".jpg"
    return feeder_id, timestamp, image_name


def parse_label_file(filepath: str):
    """
    Parse a YOLO-format label file.
    Returns list of (class, x1, y1, x2, y2, confidence) tuples.
    Empty file = no detections = empty list.
    """
    detections = []
    with open(filepath, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 6:
                print(f"  WARNING: Unexpected format in {filepath}: {line}")
                continue
            cls = int(parts[0])
            x1 = float(parts[1])
            y1 = float(parts[2])
            x2 = float(parts[3])
            y2 = float(parts[4])
            confidence = float(parts[5])
            detections.append((cls, x1, y1, x2, y2, confidence))
    return detections


def main():
    # Collect all label files
    label_files = glob.glob(os.path.join(LABELS_DIR, "*.txt"))
    total_files = len(label_files)
    print(f"Found {total_files} label files in {LABELS_DIR}")

    if total_files == 0:
        print("No label files found. Exiting.")
        return

    # Connect to database
    db = AzureSQLExecutor(use_entra_id=False)
    db.connect()

    # Step 1: Clear existing data from both tables
    print("\n--- Clearing existing data ---")
    db.cursor.execute("TRUNCATE TABLE dbo.detectionsStaging")
    db.connection.commit()
    print("Staging table cleared.")

    db.cursor.execute("DELETE FROM dbo.detections")
    db.connection.commit()
    deleted = db.cursor.rowcount
    print(f"Detections table cleared ({deleted} rows deleted).")

    # Reset identity seed so IDs start fresh
    db.cursor.execute("DBCC CHECKIDENT ('dbo.detections', RESEED, 0)")
    db.connection.commit()
    print("Identity seed reset.")

    # Step 2: Parse files and insert via staging + merge in batches
    print(f"\n--- Importing detections (batch size: {BATCH_SIZE} rows) ---")

    insert_sql = (
        "INSERT INTO dbo.detectionsStaging "
        "(class, confidence, timestamp, feederID, imageName, x1, y1, x2, y2) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)"
    )

    total_inserted = 0
    total_skipped_empty = 0
    total_detections_parsed = 0
    batch_rows = []
    files_processed = 0
    last_pct = -1

    for filepath in label_files:
        filename = os.path.basename(filepath)
        try:
            feeder_id, timestamp, image_name = parse_filename(filename)
        except (ValueError, IndexError) as e:
            print(f"  WARNING: Could not parse filename {filename}: {e}")
            continue

        detections = parse_label_file(filepath)
        if not detections:
            total_skipped_empty += 1
            files_processed += 1
        else:
            for cls, x1, y1, x2, y2, confidence in detections:
                batch_rows.append((cls, confidence, timestamp, feeder_id, image_name, x1, y1, x2, y2))
                total_detections_parsed += 1

            files_processed += 1

            # Flush batch when it reaches BATCH_SIZE
            if len(batch_rows) >= BATCH_SIZE:
                inserted = flush_batch(db, insert_sql, batch_rows)
                total_inserted += inserted
                batch_rows = []

        # Print progress on every whole percent change
        pct = (files_processed * 100) // total_files
        if pct != last_pct:
            last_pct = pct
            print(
                f"  {pct}% of files processed "
                f"({files_processed}/{total_files}) | "
                f"{total_inserted} rows inserted"
            )

    # Flush remaining rows
    if batch_rows:
        inserted = flush_batch(db, insert_sql, batch_rows)
        total_inserted += inserted

    print(f"\n--- Import Complete ---")
    print(f"  Files processed:  {files_processed}")
    print(f"  Files with detections: {files_processed - total_skipped_empty}")
    print(f"  Empty files (skipped): {total_skipped_empty}")
    print(f"  Detections parsed:     {total_detections_parsed}")
    print(f"  Rows inserted to DB:   {total_inserted}")

    db.close()


def flush_batch(db: AzureSQLExecutor, insert_sql: str, rows: list) -> int:
    """Insert deduplicated rows into staging, run merge, return rows inserted."""
    # Deduplicate using the same key the DB hash uses:
    # imageName (idx 4) + class (idx 0) + rounded bbox (idx 5-8)
    seen = set()
    unique_rows = []
    for row in rows:
        key = (row[4], row[0], round(row[5], 2), round(row[6], 2), round(row[7], 2), round(row[8], 2))
        if key not in seen:
            seen.add(key)
            unique_rows.append(row)

    db.cursor.fast_executemany = True
    db.cursor.executemany(insert_sql, unique_rows)
    db.connection.commit()

    db.cursor.execute("EXEC dbo.MergeDetectionsFromStaging")
    db.connection.commit()

    return len(unique_rows)


if __name__ == "__main__":
    main()
