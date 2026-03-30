"""
Plot detection feeding patterns over time by class.

Groups detections into 15-minute slots and plots a line chart.
Multiple classes can be overlaid for comparison.

Usage:
    python feeding_patterns.py --class 8
    python feeding_patterns.py --class 8 20 6
    python feeding_patterns.py --class 8 20 -i my_data.csv
"""

import argparse
import csv
import os
from collections import defaultdict
from datetime import datetime, timedelta

import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from class_names import load_class_names, class_label


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SLOT_MINUTES = 15


def floor_to_slot(dt):
    """Round a datetime down to the nearest 15-minute slot."""
    minute = (dt.minute // SLOT_MINUTES) * SLOT_MINUTES
    return dt.replace(minute=minute, second=0, microsecond=0)


def main():
    parser = argparse.ArgumentParser(
        description="Plot feeding patterns by class over 15-min time slots"
    )
    parser.add_argument(
        "--class", dest="classes", type=int, nargs="+", required=True,
        help="One or more detection classes to plot"
    )
    parser.add_argument(
        "-i", "--input", type=str, default="detections.csv",
        help="Input CSV file (default: detections.csv)"
    )
    args = parser.parse_args()

    csv_path = os.path.join(SCRIPT_DIR, args.input)
    target_classes = set(args.classes)
    names = load_class_names()

    # Count detections per (class, slot)
    slot_counts = defaultdict(lambda: defaultdict(int))  # {cls: {slot: count}}
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cls = int(row["class"])
            if cls not in target_classes:
                continue
            ts = datetime.strptime(row["timestamp"], "%Y-%m-%d %H:%M:%S")
            slot = floor_to_slot(ts)
            slot_counts[cls][slot] += 1

    if not slot_counts:
        print("No detections found for the given classes.")
        return

    # Build continuous slot range per class (from first to last detection)
    fig, ax = plt.subplots(figsize=(16, 6))

    for cls in sorted(target_classes):
        if cls not in slot_counts:
            print(f"  Class {cls}: no detections found, skipping")
            continue

        slots = slot_counts[cls]
        start = min(slots.keys())
        end = max(slots.keys())

        # Fill in all 15-min slots between start and end (0 for missing)
        times = []
        values = []
        current = start
        while current <= end:
            times.append(current)
            values.append(slots.get(current, 0))
            current += timedelta(minutes=SLOT_MINUTES)

        ax.plot(times, values, label=f"{class_label(cls, names)} ({sum(values)} total)")

    ax.set_xlabel("Time")
    ax.set_ylabel("Detections per 15-min slot")
    ax.set_title("Feeding Patterns by Class")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Format x-axis dates
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d %H:%M"))
    fig.autofmt_xdate(rotation=45)

    out_dir = os.path.join(SCRIPT_DIR, "out")
    os.makedirs(out_dir, exist_ok=True)
    class_str = "_".join(str(c) for c in sorted(target_classes))
    out_path = os.path.join(out_dir, f"feeding_patterns_{class_str}.png")
    fig.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close(fig)

    print(f"Saved plot to {out_path}")


if __name__ == "__main__":
    main()
