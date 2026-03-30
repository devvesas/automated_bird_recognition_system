"""
Plot daily feeding patterns — detections distributed over time of day.

Groups detections into 15-minute time-of-day slots (ignoring date) and
plots a line chart showing activity patterns throughout the day.

Usage:
    python daily_patterns.py --class 8
    python daily_patterns.py --class 8 20 6
    python daily_patterns.py --class 8 20 -i my_data.csv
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
SLOT_MINUTES = 5


def time_slot(dt):
    """Return a time-of-day rounded down to the nearest 15-minute slot."""
    minute = (dt.minute // SLOT_MINUTES) * SLOT_MINUTES
    return time(dt.hour, minute)


def main():
    parser = argparse.ArgumentParser(
        description="Plot daily feeding patterns by class (time of day)"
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

    # Build all 15-min slots for the full 24h range
    all_slots = []
    current = time(0, 0)
    while True:
        all_slots.append(current)
        dt = datetime.combine(datetime.today(), current) + timedelta(minutes=SLOT_MINUTES)
        if dt.date() != datetime.today().date():
            break
        current = dt.time()

    # Use a dummy date so matplotlib can handle the x-axis
    dummy_date = datetime(2000, 1, 1)
    x_datetimes = [datetime.combine(dummy_date, s) for s in all_slots]

    fig, ax = plt.subplots(figsize=(14, 6))

    for cls in sorted(target_classes):
        if cls not in slot_counts:
            print(f"  Class {cls}: no detections found, skipping")
            continue

        slots = slot_counts[cls]
        values = [slots.get(s, 0) for s in all_slots]
        ax.plot(x_datetimes, values, label=f"{class_label(cls, names)} ({sum(values)} total)")

    ax.set_xlabel("Time of Day")
    ax.set_ylabel("Total detections per 15-min slot")
    ax.set_title("Daily Feeding Patterns by Class")
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax.xaxis.set_major_locator(mdates.HourLocator(interval=1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    fig.autofmt_xdate(rotation=45)

    out_dir = os.path.join(SCRIPT_DIR, "out")
    os.makedirs(out_dir, exist_ok=True)
    class_str = "_".join(str(c) for c in sorted(target_classes))
    out_path = os.path.join(out_dir, f"daily_patterns_{class_str}.png")
    fig.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close(fig)

    print(f"Saved plot to {out_path}")


if __name__ == "__main__":
    main()
