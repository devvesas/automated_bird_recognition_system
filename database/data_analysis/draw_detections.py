"""
Draw detection bounding boxes from CSV onto a background image.

Usage:
    python draw_detections.py --class 8
    python draw_detections.py --class 8 -i my_data.csv -b my_bg.jpg

Reads YOLO-format coordinates (center_x, center_y, width, height, normalized)
from the CSV and draws them as rectangles on the background image.
"""

import argparse
import csv
import os

import cv2


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BOX_COLOR = (0, 255, 0)  # Bright green (BGR)
BOX_THICKNESS = 1


def main():
    parser = argparse.ArgumentParser(
        description="Draw detection boxes from CSV onto background image"
    )
    parser.add_argument(
        "--class", dest="cls", type=int, required=True,
        help="Detection class to draw (0-28)"
    )
    parser.add_argument(
        "-i", "--input", type=str, default="detections.csv",
        help="Input CSV file (default: detections.csv)"
    )
    parser.add_argument(
        "-b", "--background", type=str, default="background.jpg",
        help="Background image (default: background.jpg)"
    )
    args = parser.parse_args()

    csv_path = os.path.join(SCRIPT_DIR, args.input)
    bg_path = os.path.join(SCRIPT_DIR, args.background)

    img = cv2.imread(bg_path)
    if img is None:
        print(f"Error: could not load background image: {bg_path}")
        return
    img_h, img_w = img.shape[:2]

    box_count = 0
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if int(row["class"]) != args.cls:
                continue

            # YOLO format: center_x, center_y, width, height (normalized)
            cx = float(row["x1"])
            cy = float(row["y1"])
            w = float(row["x2"])
            h = float(row["y2"])

            # Convert to pixel corner coordinates
            x_min = int((cx - w / 2) * img_w)
            y_min = int((cy - h / 2) * img_h)
            x_max = int((cx + w / 2) * img_w)
            y_max = int((cy + h / 2) * img_h)

            cv2.rectangle(img, (x_min, y_min), (x_max, y_max), BOX_COLOR, BOX_THICKNESS)
            box_count += 1

    out_dir = os.path.join(SCRIPT_DIR, "out")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"detections_{args.cls}.jpg")
    cv2.imwrite(out_path, img)

    print(f"Drew {box_count} boxes for class {args.cls} -> {out_path}")


if __name__ == "__main__":
    main()
