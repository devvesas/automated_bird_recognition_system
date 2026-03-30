"""
Find the image with the largest bounding box for a given class.

Bounding box size = width * height (normalized area).

Usage:
    python largest_bbox.py --class 8
    python largest_bbox.py --class 8 -i my_data.csv
"""

import argparse
import csv
import os


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def main():
    parser = argparse.ArgumentParser(
        description="Find image with the largest bounding box for a class"
    )
    parser.add_argument(
        "--class", dest="cls", type=int, required=True,
        help="Detection class to search"
    )
    parser.add_argument(
        "-i", "--input", type=str, default="detections.csv",
        help="Input CSV file (default: detections.csv)"
    )
    args = parser.parse_args()

    csv_path = os.path.join(SCRIPT_DIR, args.input)

    best_area = -1
    best_image = None
    best_row = None

    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if int(row["class"]) != args.cls:
                continue
            # x2/y2 columns hold width/height in YOLO format
            w = float(row["x2"])
            h = float(row["y2"])
            area = w * h
            if area > best_area:
                best_area = area
                best_image = row["imageName"]
                best_row = row

    if best_row is None:
        print(f"No detections found for class {args.cls}.")
        return

    print(f"Class {args.cls} — largest bounding box:")
    print(f"  Image:      {best_image}")
    print(f"  Confidence: {best_row['confidence']}")
    print(f"  Center:     ({best_row['x1']}, {best_row['y1']})")
    print(f"  Size (w×h): {best_row['x2']} × {best_row['y2']}")
    print(f"  Area:       {best_area:.6f}")


if __name__ == "__main__":
    main()
