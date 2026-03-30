import sys
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

# Reuse functions from existing results_counter.py
from results_counter import calculate_metrics_for_confidence

BASE_DIR = Path(r"D:\workspace\bird_detection\data\test_results")
GT_LABELS_DIR = BASE_DIR / "labels"

MODELS = [
    ("Baseline",   "Faster_R-CNN"),
    ("Strategy 1", "Faster_R-CNN_Strategy1"),
    ("Strategy 2", "Faster_R-CNN_Strategy2"),
    ("Strategy 3", "Faster_R-CNN_Strategy3"),
    ("Strategy 4", "Faster_R-CNN_Strategy4"),
    ("Strategy 5", "Faster_R-CNN_Strategy5"),
    ("Strategy 6", "Faster_R-CNN_Strategy6"),
    ("Strategy 7", "Faster_R-CNN_Strategy7"),
]

CONFIDENCE_LEVELS = [
    "0.01", "0.02", "0.05", "0.1", "0.15", "0.2", "0.25", "0.3",
    "0.35", "0.4", "0.45", "0.5", "0.55", "0.6", "0.65", "0.7",
    "0.75", "0.8", "0.85", "0.9"
]

COLUMNS = ["Peak F1", "Conf@Peak", "Precision", "Recall", "FP/img", "Median IoU", "IoU≥0.75 %"]

# higher is better for all except FP/img (lower is better)
# Conf@Peak is uncolored
HIGHER_BETTER = {
    "Peak F1": True,
    "Conf@Peak": None,   # no coloring
    "Precision": True,
    "Recall": True,
    "FP/img": False,     # lower is better
    "Median IoU": True,
    "IoU≥0.75 %": True,
}


def collect_peak_metrics(model_dir: Path):
    """Sweep all confidence levels, find peak F1, return summary row."""
    best_f1 = -1
    best_metrics = None

    for conf in CONFIDENCE_LEVELS:
        m = calculate_metrics_for_confidence(model_dir, conf, GT_LABELS_DIR, iou_threshold=0.5)
        if m is None:
            continue
        # Compute F1
        p = m["precision"]
        r = m["recall"]
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best_metrics = m

    if best_metrics is None:
        return None

    tp_ious = best_metrics["tp_ious"]
    iou_ge_75_pct = (
        100.0 * sum(1 for v in tp_ious if v >= 0.75) / len(tp_ious)
        if tp_ious else 0.0
    )

    return {
        "Peak F1":     round(best_metrics["f1_score"] if "f1_score" in best_metrics else best_f1, 4),
        "Conf@Peak":   best_metrics["confidence_level"],
        "Precision":   round(best_metrics["precision"], 4),
        "Recall":      round(best_metrics["recall"], 4),
        "FP/img":      round(best_metrics["fp_per_image"], 2),
        "Median IoU":  round(best_metrics["median_iou"], 4),
        "IoU≥0.75 %":  round(iou_ge_75_pct, 1),
    }


def build_table():
    rows = []
    for label, folder in MODELS:
        model_dir = BASE_DIR / folder
        print(f"Processing {label} ({folder}) ...")
        metrics = collect_peak_metrics(model_dir)
        if metrics is None:
            print(f"  WARNING: no data for {folder}")
            metrics = {c: float("nan") for c in COLUMNS}
        rows.append((label, metrics))
        print(f"  Peak F1={metrics['Peak F1']}, Conf={metrics['Conf@Peak']}")
    return rows


def render_table_to_png(rows, output_path):
    n_rows = len(rows)
    n_cols = len(COLUMNS)

    # Collect column values for best/worst determination
    col_vals = {c: [] for c in COLUMNS}
    for _, m in rows:
        for c in COLUMNS:
            col_vals[c].append(m[c])

    fig, ax = plt.subplots(figsize=(14, 0.45 * n_rows + 0.6))
    ax.axis("off")
    ax.set_title("Faster R-CNN Fine-Tuning Strategy Comparison (at Peak F1)",
                 fontsize=15, fontweight="bold", pad=6)

    cell_text = []
    row_labels = []
    for label, m in rows:
        row_labels.append(label)
        row = []
        for c in COLUMNS:
            v = m[c]
            if c == "Conf@Peak":
                row.append(f"{v:.2f}")
            elif c == "IoU≥0.75 %":
                row.append(f"{v:.1f}%")
            elif c == "FP/img":
                row.append(f"{v:.2f}")
            else:
                row.append(f"{v:.4f}")
        cell_text.append(row)

    table = ax.table(
        cellText=cell_text,
        rowLabels=row_labels,
        colLabels=COLUMNS,
        cellLoc="center",
        rowLoc="center",
        bbox=[0.02, 0.02, 0.96, 0.86],  # left, bottom, width, height
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.0, 1.8)

    # Style header row
    for j in range(n_cols):
        cell = table[0, j]
        cell.set_text_props(fontweight="bold", color="white")
        cell.set_facecolor("#4472C4")
        cell.set_edgecolor("#BFBFBF")
        cell.set_linewidth(1.2)

    # Style row labels
    for i in range(n_rows):
        cell = table[i + 1, -1]  # row label column index is -1
        cell.set_text_props(fontweight="bold")
        cell.set_facecolor("#D9E2F3")
        cell.set_edgecolor("#BFBFBF")
        cell.set_linewidth(1.2)

    # Color best (green) and worst (red) per column, skip Conf@Peak
    green = "#C6EFCE"
    red = "#FFC7CE"

    for j, c in enumerate(COLUMNS):
        direction = HIGHER_BETTER[c]
        if direction is None:
            # Uncolored column – just set neutral background
            for i in range(n_rows):
                table[i + 1, j].set_facecolor("#F2F2F2")
                table[i + 1, j].set_edgecolor("#BFBFBF")
                table[i + 1, j].set_linewidth(1.2)
            continue

        vals = [col_vals[c][i] for i in range(n_rows)]
        numeric_vals = [v for v in vals if not (isinstance(v, float) and np.isnan(v))]
        if not numeric_vals:
            continue

        if direction:  # higher is better
            best_val = max(numeric_vals)
            worst_val = min(numeric_vals)
        else:  # lower is better
            best_val = min(numeric_vals)
            worst_val = max(numeric_vals)

        for i in range(n_rows):
            cell = table[i + 1, j]
            cell.set_edgecolor("#BFBFBF")
            cell.set_linewidth(1.2)
            v = vals[i]
            if isinstance(v, float) and np.isnan(v):
                continue
            if v == best_val and best_val != worst_val:
                cell.set_facecolor(green)
            elif v == worst_val and best_val != worst_val:
                cell.set_facecolor(red)
            else:
                cell.set_facecolor("white")

    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight", pad_inches=0.02)
    plt.close()
    print(f"\nTable saved to: {output_path}")


if __name__ == "__main__":
    rows = build_table()
    out = str(BASE_DIR / "strategy_comparison_table.png")
    render_table_to_png(rows, out)
