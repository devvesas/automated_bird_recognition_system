"""
Fetch detections from Azure SQL Database and save as CSV.

Usage:
    python fetch_detections.py                           # all rows
    python fetch_detections.py --class 8                 # filter by class
    python fetch_detections.py --feeder-id 93bcc3a3-...  # filter by feeder
    python fetch_detections.py --from 2026-01-01         # from date
    python fetch_detections.py --to 2026-02-28           # to date
    python fetch_detections.py -o my_export.csv          # custom output file

Filters can be combined. Dates accept YYYY-MM-DD or YYYY-MM-DD HH:MM:SS.

Environment variables for DB connection:
    DB_SERVER, DB_NAME, DB_USERNAME, DB_PASSWORD
"""

import argparse
import csv
import os
import sys
from datetime import datetime

import pyodbc


def connect():
    server = os.environ["DB_SERVER"]
    database = os.environ["DB_NAME"]
    username = os.environ["DB_USERNAME"]
    password = os.environ["DB_PASSWORD"]

    conn_str = (
        f"Driver={{ODBC Driver 18 for SQL Server}};"
        f"Server=tcp:{server},1433;"
        f"Database={database};"
        f"Uid={username};"
        f"Pwd={password};"
        f"Encrypt=yes;"
        f"TrustServerCertificate=no;"
        f"Connection Timeout=30;"
    )
    return pyodbc.connect(conn_str)


def build_query(args):
    query = (
        "SELECT id, class, confidence, timestamp, feederID, "
        "imageName, x1, y1, x2, y2 FROM dbo.detections"
    )
    conditions = []
    params = []

    if args.cls is not None:
        conditions.append("class = ?")
        params.append(args.cls)

    if args.feeder_id:
        conditions.append("feederID = ?")
        params.append(args.feeder_id)

    if args.ts_from:
        conditions.append("timestamp >= ?")
        params.append(args.ts_from)

    if args.ts_to:
        conditions.append("timestamp <= ?")
        params.append(args.ts_to)

    if conditions:
        query += " WHERE " + " AND ".join(conditions)

    query += " ORDER BY timestamp"
    return query, params


def parse_datetime(value):
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
        try:
            return datetime.strptime(value, fmt)
        except ValueError:
            continue
    raise argparse.ArgumentTypeError(
        f"Invalid date format: '{value}'. Use YYYY-MM-DD or YYYY-MM-DD HH:MM:SS"
    )


def main():
    parser = argparse.ArgumentParser(
        description="Fetch detections from Azure SQL and save as CSV"
    )
    parser.add_argument(
        "--class", dest="cls", type=int, default=None,
        help="Filter by detection class (0-28)"
    )
    parser.add_argument(
        "--feeder-id", type=str, default=None,
        help="Filter by feeder GUID"
    )
    parser.add_argument(
        "--from", dest="ts_from", type=parse_datetime, default=None,
        help="Filter: timestamp >= (YYYY-MM-DD or YYYY-MM-DD HH:MM:SS)"
    )
    parser.add_argument(
        "--to", dest="ts_to", type=parse_datetime, default=None,
        help="Filter: timestamp <= (YYYY-MM-DD or YYYY-MM-DD HH:MM:SS)"
    )
    parser.add_argument(
        "-o", "--output", type=str, default="detections.csv",
        help="Output CSV filename (default: detections.csv)"
    )
    args = parser.parse_args()

    query, params = build_query(args)

    # Show what we're fetching
    filters = []
    if args.cls is not None:
        filters.append(f"class={args.cls}")
    if args.feeder_id:
        filters.append(f"feederID={args.feeder_id}")
    if args.ts_from:
        filters.append(f"from={args.ts_from}")
    if args.ts_to:
        filters.append(f"to={args.ts_to}")
    print(f"Fetching detections{' (' + ', '.join(filters) + ')' if filters else ''}...")

    conn = connect()
    cursor = conn.cursor()
    cursor.execute(query, params)

    columns = [col[0] for col in cursor.description]
    row_count = 0

    output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), args.output)
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        for row in cursor:
            writer.writerow(row)
            row_count += 1

    cursor.close()
    conn.close()

    print(f"Saved {row_count} rows to {output_path}")


if __name__ == "__main__":
    main()
