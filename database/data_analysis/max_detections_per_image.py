"""
Find the highest number of detections per class in a single image
and plot a pie chart.

For each class, finds the image with the most detections of that class
and uses that count as the value.

Usage:
    python max_detections_per_image.py
    python max_detections_per_image.py -i my_data.csv
"""

import argparse
import csv
import os
from collections import defaultdict

import matplotlib.pyplot as plt

from class_names import load_class_names, class_label


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def main():
    parser = argparse.ArgumentParser(
        description="Pie chart of max detections per image by class"
    )
    parser.add_argument(
        "-i", "--input", type=str, default="detections.csv",
        help="Input CSV file (default: detections.csv)"
    )
    args = parser.parse_args()

    csv_path = os.path.join(SCRIPT_DIR, args.input)

    # Count detections per (class, imageName)
    counts = defaultdict(lambda: defaultdict(int))
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cls = int(row["class"])
            img = row["imageName"]
            counts[cls][img] += 1

    if not counts:
        print("No detections found.")
        return

    # Find max per class
    max_per_class = {}
    max_image = {}
    for cls in sorted(counts.keys()):
        best_img = max(counts[cls], key=counts[cls].get)
        max_per_class[cls] = counts[cls][best_img]
        max_image[cls] = best_img

    names = load_class_names()

    # Sort by max count descending
    classes = sorted(max_per_class.keys(), key=lambda c: max_per_class[c], reverse=True)
    values = [max_per_class[c] for c in classes]
    total = sum(values)
    labels = [f"{class_label(c, names)} ({max_per_class[c]})" for c in classes]

    # Label slices >= 2% of total
    #pie_labels = [class_label(c, names) if max_per_class[c] / total >= 0.02 else "" for c in classes]
    pie_labels = [class_label(c) if max_per_class[c] / total >= 0.02 else "" for c in classes]

    fig, ax = plt.subplots(figsize=(14, 8))
    wedges, _ = ax.pie(values, labels=pie_labels, startangle=90)
    ax.legend(wedges, labels, title="Class", loc="center left",
              bbox_to_anchor=(1.15, 0.5))
    ax.set_title("Max Detections in a Single Image by Class")

    out_dir = os.path.join(SCRIPT_DIR, "out")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "max_detections_per_image.png")
    fig.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close(fig)

    print(f"Saved pie chart to {out_path}")
    for c in classes:
        print(f"  Class {c}: {max_per_class[c]} detections in {max_image[c]}")


if __name__ == "__main__":
    main()
