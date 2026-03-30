"""
Count detections by class from CSV and plot a pie chart.

Usage:
    python detection_summary.py
    python detection_summary.py -i my_data.csv
"""

import argparse
import csv
import os
from collections import Counter

import matplotlib.pyplot as plt

from class_names import load_class_names, class_label


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def main():
    parser = argparse.ArgumentParser(
        description="Pie chart of detections by class"
    )
    parser.add_argument(
        "-i", "--input", type=str, default="detections.csv",
        help="Input CSV file (default: detections.csv)"
    )
    args = parser.parse_args()

    csv_path = os.path.join(SCRIPT_DIR, args.input)

    counts = Counter()
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            counts[int(row["class"])] += 1

    if not counts:
        print("No detections found.")
        return

    names = load_class_names()

    # Sort by count descending (largest slice first)
    classes = sorted(counts.keys(), key=lambda c: counts[c], reverse=True)
    values = [counts[c] for c in classes]
    total = sum(values)
    labels = [f"{class_label(c, names)} ({counts[c]}, {counts[c]/total*100:.1f}%)" for c in classes]

    # Only label slices that are large enough to read (>= 2% of total)
    #pie_labels = [class_label(c, names) if counts[c] / total >= 0.02 else "" for c in classes]
    pie_labels = [class_label(c) if counts[c] / total >= 0.02 else "" for c in classes]

    fig, ax = plt.subplots(figsize=(10, 8))
    wedges, texts = ax.pie(values, labels=pie_labels, startangle=90)
    ax.legend(wedges, labels, title="Class", loc="center left",
              bbox_to_anchor=(1, 0.5))
    ax.set_title(f"Detections by Class (total: {total})")

    out_dir = os.path.join(SCRIPT_DIR, "out")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "detections_summary.png")
    fig.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close(fig)

    print(f"Saved pie chart to {out_path}")
    for c in classes:
        print(f"  Class {c}: {counts[c]}")
    print(f"  Total: {sum(values)}")


if __name__ == "__main__":
    main()
