"""
Bar chart showing max, mean, and median detections per image by class.

Saves two charts:
  - out/detection_stats_all.png   (all classes)
  - out/detection_stats_top10.png (top 10 classes by max)

Usage:
    python detection_stats_bar.py
    python detection_stats_bar.py -i my_data.csv
"""

import argparse
import csv
import os
import statistics
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
from math import ceil

from class_names import load_class_names, class_label

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def main():
    parser = argparse.ArgumentParser(
        description="Bar chart of max/mean/median detections per image by class"
    )
    parser.add_argument(
        "-i", "--input", type=str, default="detections.csv",
        help="Input CSV file (default: detections.csv)",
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

    # Compute stats per class
    stats = {}
    for cls in sorted(counts.keys()):
        per_image = list(counts[cls].values())
        sorted_vals = sorted(per_image)
        # 80th percentile using nearest-rank method
        p80_idx = min(ceil(0.8 * len(sorted_vals)) - 1, len(sorted_vals) - 1)
        stats[cls] = {
            "max": max(per_image),
            "mean": statistics.mean(per_image),
            "median": statistics.median(per_image),
            "p80": sorted_vals[p80_idx],
        }

    names = load_class_names()

    # Sort by max descending
    classes_sorted = sorted(stats.keys(), key=lambda c: stats[c]["max"], reverse=True)

    def save_chart(classes, out_name):
        labels = [class_label(c, names) for c in classes]
        max_vals = [stats[c]["max"] for c in classes]
        p80_vals = [stats[c]["p80"] for c in classes]
        mean_vals = [stats[c]["mean"] for c in classes]
        median_vals = [stats[c]["median"] for c in classes]

        x = np.arange(len(classes))
        bar_width = 0.2

        fig_width = max(10, len(classes) * 1.0)
        fig, ax = plt.subplots(figsize=(fig_width, 7))

        ax.bar(x - 1.5 * bar_width, max_vals, bar_width, label="Max")
        ax.bar(x - 0.5 * bar_width, p80_vals, bar_width, label="80th Percentile")
        ax.bar(x + 0.5 * bar_width, mean_vals, bar_width, label="Mean")
        ax.bar(x + 1.5 * bar_width, median_vals, bar_width, label="Median")

        ax.set_xlabel("Class")
        ax.set_ylabel("Detections per Image")
        ax.set_title("Detections per Image by Class (Max / Mean / Median)")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
        ax.legend()

        out_dir = os.path.join(SCRIPT_DIR, "out")
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, out_name)
        fig.savefig(out_path, bbox_inches="tight", dpi=150)
        plt.close(fig)
        print(f"Saved {out_path}")

    # All classes
    save_chart(classes_sorted, "detection_stats_all.png")

    # Top 10
    save_chart(classes_sorted[:10], "detection_stats_top10.png")

    # Print summary
    for c in classes_sorted:
        s = stats[c]
        print(f"  {class_label(c, names)}: max={s['max']}, p80={s['p80']}, mean={s['mean']:.2f}, median={s['median']:.1f}")


if __name__ == "__main__":
    main()
