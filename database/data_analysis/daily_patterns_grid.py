"""
Plot daily feeding patterns as 4 subplots — one per class.

Groups detections into time-of-day slots and plots each class in its own
subplot. X-axis is trimmed to the range where detections actually occur.

Usage:
    python daily_patterns_grid.py
    python daily_patterns_grid.py --class 6 8 16 20
    python daily_patterns_grid.py --class 1 3 7 14 -i my_data.csv
"""

import argparse
import csv
import os
from collections import defaultdict
from datetime import datetime, time, timedelta

import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from class_names import load_class_names, class_label


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SLOT_MINUTES = 15


def time_slot(dt):
    """Return a time-of-day rounded down to the nearest slot."""
    minute = (dt.minute // SLOT_MINUTES) * SLOT_MINUTES
    return time(dt.hour, minute)


def main():
    parser = argparse.ArgumentParser(
        description="Plot daily feeding patterns as a 2x2 grid of subplots"
    )
    parser.add_argument(
        "--class", dest="classes", type=int, nargs="+",
        default=[6, 8, 16, 20],
        help="Exactly 4 detection classes to plot (default: 6 8 16 20)"
    )
    parser.add_argument(
        "-i", "--input", type=str, default="detections.csv",
        help="Input CSV file (default: detections.csv)"
    )
    args = parser.parse_args()

    if len(args.classes) != 4:
        print("Error: exactly 4 classes are required.")
        return

    csv_path = os.path.join(SCRIPT_DIR, args.input)
    target_classes = args.classes
    names = load_class_names()

    # Count detections per (class, time-of-day slot)
    slot_counts = defaultdict(lambda: defaultdict(int))
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cls = int(row["class"])
            if cls not in target_classes:
                continue
            ts = datetime.strptime(row["timestamp"], "%Y-%m-%d %H:%M:%S")
            slot = time_slot(ts)
            slot_counts[cls][slot] += 1

    if not slot_counts:
        print("No detections found for the given classes.")
        return

    # Build all slots for the full 24h range
    all_slots = []
    current = time(0, 0)
    while True:
        all_slots.append(current)
        dt = datetime.combine(datetime.today(), current) + timedelta(minutes=SLOT_MINUTES)
        if dt.date() != datetime.today().date():
            break
        current = dt.time()

    # Find the global time range with detections (across all requested classes)
    global_min = None
    global_max = None
    for cls in target_classes:
        for slot in slot_counts[cls]:
            if global_min is None or slot < global_min:
                global_min = slot
            if global_max is None or slot > global_max:
                global_max = slot

    if global_min is None:
        print("No detections found.")
        return

    # Add one-slot padding on each side
    min_dt = datetime.combine(datetime.today(), global_min) - timedelta(minutes=SLOT_MINUTES)
    max_dt = datetime.combine(datetime.today(), global_max) + timedelta(minutes=SLOT_MINUTES)
    trimmed_slots = [s for s in all_slots if min_dt.time() <= s <= max_dt.time()]

    dummy_date = datetime(2000, 1, 1)
    x_datetimes = [datetime.combine(dummy_date, s) for s in trimmed_slots]
    x_min = datetime.combine(dummy_date, min_dt.time())
    x_max = datetime.combine(dummy_date, max_dt.time())

    # Determine a consistent color per subplot position
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    axes_flat = axes.flatten()

    for idx, cls in enumerate(target_classes):
        ax = axes_flat[idx]
        slots = slot_counts.get(cls, {})
        values = [slots.get(s, 0) for s in trimmed_slots]
        total = sum(values)

        ax.plot(x_datetimes, values, color=colors[idx], linewidth=1.2)
        ax.fill_between(x_datetimes, values, alpha=0.15, color=colors[idx])
        ax.set_title(f"{class_label(cls, names)} ({total} total)", fontsize=11)
        ax.set_ylabel("Detections")
        ax.grid(True, alpha=0.3)
        ax.set_xlim(x_min, x_max)

    # Format x-axis on bottom row
    for ax in axes_flat[2:]:
        ax.set_xlabel("Time of Day")
    for ax in axes_flat:
        ax.xaxis.set_major_locator(mdates.HourLocator(interval=1))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")

    fig.suptitle("Daily Feeding Patterns by Class", fontsize=14, y=1.01)
    fig.tight_layout()

    out_dir = os.path.join(SCRIPT_DIR, "out")
    os.makedirs(out_dir, exist_ok=True)
    class_str = "_".join(str(c) for c in target_classes)
    out_path = os.path.join(out_dir, f"daily_patterns_grid_{class_str}.png")
    fig.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close(fig)

    print(f"Saved plot to {out_path}")


if __name__ == "__main__":
    main()
