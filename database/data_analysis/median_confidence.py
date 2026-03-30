"""
Plot median confidence per class as bar charts.

Produces two charts:
  1. All classes
  2. Top 10 classes by detection count

Usage:
    python median_confidence.py
    python median_confidence.py -i my_data.csv
"""

import argparse
import csv
import os
from collections import defaultdict
from statistics import median, quantiles

import matplotlib.pyplot as plt

from class_names import load_class_names, class_label


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def main():
    parser = argparse.ArgumentParser(
        description="Bar chart of median confidence per class"
    )
    parser.add_argument(
        "-i", "--input", type=str, default="detections.csv",
        help="Input CSV file (default: detections.csv)"
    )
    args = parser.parse_args()

    csv_path = os.path.join(SCRIPT_DIR, args.input)

    confidences = defaultdict(list)
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cls = int(row["class"])
            confidences[cls].append(float(row["confidence"]))

    if not confidences:
        print("No detections found.")
        return

    # Compute median, p10 and count per class
    medians = {cls: median(vals) for cls, vals in confidences.items()}
    p10s = {cls: quantiles(vals, n=10)[0] if len(vals) >= 2 else vals[0]
            for cls, vals in confidences.items()}
    counts = {cls: len(vals) for cls, vals in confidences.items()}

    names = load_class_names()

    out_dir = os.path.join(SCRIPT_DIR, "out")
    os.makedirs(out_dir, exist_ok=True)

    # --- Chart 1: All classes (sorted by median confidence descending) ---
    all_classes = sorted(medians.keys(), key=lambda c: medians[c], reverse=True)
    plot_bar(
        classes=all_classes,
        medians=medians,
        p10s=p10s,
        counts=counts,
        names=names,
        title="Median Confidence per Class (All)",
        out_path=os.path.join(out_dir, "median_confidence_all.png"),
    )

    # --- Chart 2: Top 10 by detection count ---
    top10 = sorted(counts.keys(), key=lambda c: counts[c], reverse=True)[:10]
    top10_sorted = sorted(top10, key=lambda c: medians[c], reverse=True)
    plot_bar(
        classes=top10_sorted,
        medians=medians,
        p10s=p10s,
        counts=counts,
        names=names,
        title="Median Confidence per Class (Top 10 by Count)",
        out_path=os.path.join(out_dir, "median_confidence_top10.png"),
    )


def plot_bar(classes, medians, p10s, counts, names, title, out_path):
    labels = [class_label(c, names) for c in classes]
    values = [medians[c] for c in classes]
    p10_values = [p10s[c] for c in classes]
    det_counts = [f"n={counts[c]:,}" for c in classes]

    fig, ax = plt.subplots(figsize=(max(10, len(classes) * 1.2), 7))
    bars = ax.bar(labels, values, color="steelblue", width=0.6)

    # Add median value above bar, p10 and count inside bar
    for bar, val, p10, n in zip(bars, values, p10_values, det_counts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.008,
                f"{val:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 0.6,
                n, ha="center", va="center", fontsize=8, color="white")
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 0.35,
                f"p10={p10:.3f}", ha="center", va="center", fontsize=8, color="white")

    ax.set_xlabel("Class", fontsize=11)
    ax.set_ylabel("Median Confidence", fontsize=11)
    ax.set_title(title, fontsize=13, pad=12)
    ax.set_ylim(0, 1.08)
    ax.grid(axis="y", alpha=0.3)
    plt.xticks(rotation=0)
    fig.tight_layout()

    fig.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
