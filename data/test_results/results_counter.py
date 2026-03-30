import os
from pathlib import Path
from typing import List, Tuple, Dict
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend


def parse_yolo_label(label_path: str) -> List[Tuple[int, float, float, float, float, float]]:
    """
    Parse YOLO format label file.
    
    Args:
        label_path: Path to label file
        
    Returns:
        List of tuples (class_id, x_center, y_center, width, height, confidence)
        confidence is 1.0 if not present in file (for GT labels)
    """
    boxes = []
    if not os.path.exists(label_path):
        return boxes
    
    with open(label_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) >= 5:
                class_id = int(parts[0])
                x_center = float(parts[1])
                y_center = float(parts[2])
                width = float(parts[3])
                height = float(parts[4])
                # Parse confidence if available (6th field), default to 1.0 for GT
                confidence = float(parts[5]) if len(parts) > 5 else 1.0
                boxes.append((class_id, x_center, y_center, width, height, confidence))
    
    return boxes


def calculate_iou(box1: Tuple[float, float, float, float], 
                  box2: Tuple[float, float, float, float]) -> float:
    """
    Calculate IoU between two boxes in YOLO format (x_center, y_center, width, height).
    
    Args:
        box1: First box (x_center, y_center, width, height)
        box2: Second box (x_center, y_center, width, height)
        
    Returns:
        IoU value between 0 and 1
    """
    # Convert from center format to corner format
    x1_min = box1[0] - box1[2] / 2
    y1_min = box1[1] - box1[3] / 2
    x1_max = box1[0] + box1[2] / 2
    y1_max = box1[1] + box1[3] / 2
    
    x2_min = box2[0] - box2[2] / 2
    y2_min = box2[1] - box2[3] / 2
    x2_max = box2[0] + box2[2] / 2
    y2_max = box2[1] + box2[3] / 2
    
    # Calculate intersection
    inter_x_min = max(x1_min, x2_min)
    inter_y_min = max(y1_min, y2_min)
    inter_x_max = min(x1_max, x2_max)
    inter_y_max = min(y1_max, y2_max)
    
    if inter_x_max < inter_x_min or inter_y_max < inter_y_min:
        return 0.0
    
    inter_area = (inter_x_max - inter_x_min) * (inter_y_max - inter_y_min)
    
    # Calculate union
    box1_area = box1[2] * box1[3]
    box2_area = box2[2] * box2[3]
    union_area = box1_area + box2_area - inter_area
    
    if union_area == 0:
        return 0.0
    
    return inter_area / union_area


def evaluate_predictions(pred_boxes: List[Tuple[int, float, float, float, float, float]],
                         gt_boxes: List[Tuple[int, float, float, float, float, float]],
                         iou_threshold: float = 0.5) -> Dict:
    """
    Evaluate predictions against ground truth.
    
    Args:
        pred_boxes: List of predicted boxes (class_id, x_center, y_center, width, height, confidence)
        gt_boxes: List of ground truth boxes (class_id, x_center, y_center, width, height, confidence)
        iou_threshold: IoU threshold for matching (default 0.5)
        
    Returns:
        Dictionary with metrics:
        - tp: True Positives
        - fp: False Positives
        - fn: False Negatives
        - fp_background: FP due to background detection
        - fp_misclass: FP due to misclassification
        - fp_duplicate: FP due to duplicate detection
        - tp_ious: List of IoU values for matched TPs (for localization quality)
        - confusion_pairs: List of (gt_class, pred_class) tuples for confusion matrix
    """
    metrics = {
        'tp': 0,
        'fp': 0,
        'fn': 0,
        'fp_background': 0,
        'fp_misclass': 0,
        'fp_duplicate': 0,
        'tp_ious': [],  # IoU values for matched TPs
        'confusion_pairs': []  # (gt_class, pred_class) for confusion matrix
    }
    
    # Track which GT boxes have been matched
    gt_matched = [False] * len(gt_boxes)
    
    # CRITICAL: Sort predictions by confidence descending
    # This ensures highest-confidence predictions are matched first
    # Standard practice in COCO, VOC, and all detection benchmarks
    pred_boxes_sorted = sorted(pred_boxes, key=lambda x: x[5], reverse=True)
    
    # Process each prediction
    for pred in pred_boxes_sorted:
        pred_class = pred[0]
        pred_box = pred[1:5]  # (x_center, y_center, width, height)
        
        # STEP 1: Find best matching GT box of the SAME CLASS (standard practice)
        best_same_class_iou = 0.0
        best_same_class_idx = -1
        
        for gt_idx, gt in enumerate(gt_boxes):
            gt_class = gt[0]
            if gt_class != pred_class:
                continue  # Skip different classes
            
            gt_box = gt[1:5]  # (x_center, y_center, width, height)
            iou = calculate_iou(pred_box, gt_box)
            
            if iou > best_same_class_iou:
                best_same_class_iou = iou
                best_same_class_idx = gt_idx
        
        # STEP 2: Check if same-class match is valid
        if best_same_class_iou >= iou_threshold and best_same_class_idx != -1:
            # Valid same-class match
            if not gt_matched[best_same_class_idx]:
                # GT not matched yet -> True Positive
                metrics['tp'] += 1
                metrics['tp_ious'].append(best_same_class_iou)  # Track IoU for localization quality
                metrics['confusion_pairs'].append((pred_class, pred_class))  # Correct prediction
                gt_matched[best_same_class_idx] = True
            else:
                # GT already matched -> Duplicate FP
                metrics['fp'] += 1
                metrics['fp_duplicate'] += 1
        else:
            # STEP 3: No valid same-class match -> check for FP categorization
            # Find best IoU with ANY GT (for FP subtype analysis)
            best_any_iou = 0.0
            best_any_class = -1
            best_any_idx = -1
            
            for gt_idx, gt in enumerate(gt_boxes):
                gt_box = gt[1:5]
                iou = calculate_iou(pred_box, gt_box)
                
                if iou > best_any_iou:
                    best_any_iou = iou
                    best_any_class = gt[0]
                    best_any_idx = gt_idx
            
            # Categorize the FP
            if best_any_iou >= iou_threshold:
                # Overlaps with a GT but wrong class -> Misclassification FP
                metrics['fp'] += 1
                metrics['fp_misclass'] += 1
                # Track misclassification for confusion matrix
                metrics['confusion_pairs'].append((best_any_class, pred_class))
            else:
                # No sufficient overlap with any GT -> Background FP
                metrics['fp'] += 1
                metrics['fp_background'] += 1
    
    # Count False Negatives (unmatched GT boxes) and track them for confusion
    for gt_idx, matched in enumerate(gt_matched):
        if not matched:
            metrics['fn'] += 1
            # FN: GT class with no prediction (predict as -1 meaning "missed")
            metrics['confusion_pairs'].append((gt_boxes[gt_idx][0], -1))
    
    return metrics


def calculate_metrics_for_confidence(results_dir: Path, 
                                     confidence_level: str,
                                     gt_labels_dir: Path,
                                     iou_threshold: float = 0.5) -> Dict[str, float]:
    """
    Calculate metrics for a specific confidence level.
    
    Args:
        results_dir: Root directory containing confidence level folders
        confidence_level: Confidence level folder name (e.g., "0.5")
        gt_labels_dir: Directory containing ground truth labels
        iou_threshold: IoU threshold for matching
        
    Returns:
        Dictionary with aggregated metrics
    """
    pred_labels_dir = results_dir / confidence_level / "labels"
    
    if not pred_labels_dir.exists():
        print(f"Warning: {pred_labels_dir} does not exist")
        return None
    
    # Aggregate metrics across all images
    total_tp = 0
    total_fp = 0
    total_fn = 0
    total_fp_background = 0
    total_fp_misclass = 0
    total_fp_duplicate = 0
    num_images = 0
    all_tp_ious = []  # Collect all TP IoU values for localization quality
    all_confusion_pairs = []  # Collect all confusion pairs
    
    # Get all GT label files
    gt_label_files = list(gt_labels_dir.glob("*.txt"))
    
    for gt_label_file in gt_label_files:
        # Corresponding prediction file
        pred_label_file = pred_labels_dir / gt_label_file.name
        
        # Parse ground truth and predictions
        gt_boxes = parse_yolo_label(str(gt_label_file))
        pred_boxes = parse_yolo_label(str(pred_label_file))
        
        # Evaluate this image
        metrics = evaluate_predictions(pred_boxes, gt_boxes, iou_threshold)
        
        # Accumulate metrics
        total_tp += metrics['tp']
        total_fp += metrics['fp']
        total_fn += metrics['fn']
        total_fp_background += metrics['fp_background']
        total_fp_misclass += metrics['fp_misclass']
        total_fp_duplicate += metrics['fp_duplicate']
        all_tp_ious.extend(metrics['tp_ious'])
        all_confusion_pairs.extend(metrics['confusion_pairs'])
        num_images += 1
    
    # Calculate final metrics
    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    fp_per_image = total_fp / num_images if num_images > 0 else 0.0
    
    # Calculate localization quality metrics
    mean_iou = np.mean(all_tp_ious) if all_tp_ious else 0.0
    median_iou = np.median(all_tp_ious) if all_tp_ious else 0.0
    std_iou = np.std(all_tp_ious) if all_tp_ious else 0.0
    
    return {
        'confidence_level': float(confidence_level),
        'precision': precision,
        'recall': recall,
        'f1_score': f1_score,
        'fp_per_image': fp_per_image,
        'tp': total_tp,
        'fp': total_fp,
        'fn': total_fn,
        'fp_background': total_fp_background,
        'fp_misclass': total_fp_misclass,
        'fp_duplicate': total_fp_duplicate,
        'num_images': num_images,
        'mean_iou': mean_iou,
        'median_iou': median_iou,
        'std_iou': std_iou,
        'tp_ious': all_tp_ious,
        'confusion_pairs': all_confusion_pairs
    }


def calculate_results(results_root_dir: str, 
                     gt_labels_dir: str = r"D:\workspace\bird_detection\data\test_results\labels",
                     iou_threshold: float = 0.5,
                     output_csv: str = None,
                     title: str = None,
                     output_plot: str = None,
                     class_names: Dict[int, str] = None,
                     selected_confidence: float = None) -> pd.DataFrame:
    """
    Calculate detection metrics for all confidence levels.
    
    Args:
        results_root_dir: Root directory containing confidence level folders
        gt_labels_dir: Directory containing ground truth labels
        iou_threshold: IoU threshold for matching (default 0.5)
        output_csv: Optional path to save results as CSV
        title: Optional title for the plot and output
        output_plot: Optional path to save the plot image
        class_names: Optional dict mapping class IDs to names
        selected_confidence: Confidence level for confusion matrix (default: peak F1)
        
    Returns:
        DataFrame with results for all confidence levels
    """
    results_dir = Path(results_root_dir)
    gt_dir = Path(gt_labels_dir)
    
    if not results_dir.exists():
        raise ValueError(f"Results directory does not exist: {results_root_dir}")
    
    if not gt_dir.exists():
        raise ValueError(f"Ground truth directory does not exist: {gt_labels_dir}")
    
    # Define confidence levels
    confidence_levels = [
        "0.01", "0.02", "0.05", "0.1", "0.15", "0.2", "0.25", "0.3", "0.35", "0.4",
        "0.45", "0.5", "0.55", "0.6", "0.65", "0.7", "0.75", "0.8", "0.85", "0.9"
    ]
    
    results = []
    all_results_raw = []  # Keep raw results with IoU data
    
    print(f"Evaluating model: {results_dir.name}")
    print(f"Ground truth labels: {gt_dir}")
    print(f"IoU threshold: {iou_threshold}\n")
    
    for conf_level in confidence_levels:
        conf_dir = results_dir / conf_level
        
        if not conf_dir.exists():
            print(f"Warning: Skipping {conf_level} (directory not found)")
            continue
        
        print(f"Processing confidence level: {conf_level}...", end=" ")
        
        metrics = calculate_metrics_for_confidence(
            results_dir, conf_level, gt_dir, iou_threshold
        )
        
        if metrics:
            # Store raw results (with lists for IoU and confusion data)
            all_results_raw.append(metrics)
            
            # Create a copy for DataFrame (without list fields)
            metrics_for_df = {k: v for k, v in metrics.items() if k not in ['tp_ious', 'confusion_pairs']}
            results.append(metrics_for_df)
            
            print(f"✓ (P: {metrics['precision']:.3f}, R: {metrics['recall']:.3f}, "
                  f"F1: {metrics['f1_score']:.3f}, Mean IoU: {metrics['mean_iou']:.3f})")
        else:
            print("✗ (no data)")
    
    # Create DataFrame
    df = pd.DataFrame(results)
    
    # Reorder columns for display
    display_columns = ['confidence_level', 'precision', 'recall', 'f1_score', 'fp_per_image', 
                       'mean_iou', 'median_iou', 'std_iou']
    detail_columns = ['tp', 'fp', 'fn', 'fp_background', 'fp_misclass', 'fp_duplicate', 'num_images']
    df = df[display_columns + detail_columns]
    
    # Save to CSV if requested
    if output_csv:
        df.to_csv(output_csv, index=False)
        print(f"\nResults saved to: {output_csv}")
    
    # Determine selected confidence for confusion matrix
    plot_title = title if title else results_dir.name
    
    if all_results_raw:
        # Find the result at selected confidence or peak F1
        if selected_confidence is not None:
            selected_result = next((r for r in all_results_raw 
                                   if abs(r['confidence_level'] - selected_confidence) < 0.001), None)
        else:
            # Use peak F1 confidence
            best_f1_idx = df['f1_score'].idxmax()
            selected_conf = df.loc[best_f1_idx, 'confidence_level']
            selected_result = next((r for r in all_results_raw 
                                   if abs(r['confidence_level'] - selected_conf) < 0.001), None)
        
        # Collect GT classes from all confusion pairs
        gt_classes = set()
        if selected_result:
            for gt_cls, pred_cls in selected_result['confusion_pairs']:
                gt_classes.add(gt_cls)
            gt_classes.discard(-1)
        
        # Generate combined 3x2 plot
        plot_results_combined(df, all_results_raw, selected_result, gt_classes, 
                              class_names=class_names, title=plot_title, output_path=output_plot)
        
        # Also generate separate localization quality plots
        plot_localization_quality(all_results_raw, title=plot_title, output_path=output_plot)
    else:
        # Fallback to basic plot if no raw results
        plot_results(df, title=plot_title, output_path=output_plot)
    
    return df


def build_feeder_confusion_matrix(confusion_pairs: List[Tuple[int, int]], 
                                   gt_classes: set,
                                   class_names: Dict[int, str] = None) -> Tuple[np.ndarray, List[str]]:
    """
    Build confusion matrix restricted to GT classes present in the feeder set.
    
    Args:
        confusion_pairs: List of (gt_class, pred_class) tuples
        gt_classes: Set of GT class IDs present in the feeder
        class_names: Optional dict mapping class IDs to names
        
    Returns:
        Tuple of (confusion_matrix, labels) where:
        - confusion_matrix: 2D numpy array with shape (n_gt_classes, n_gt_classes + 2)
        - labels: List of label names for columns (including "Other" and "Missed")
    """
    # Sort GT classes for consistent ordering
    sorted_gt_classes = sorted(gt_classes)
    n_classes = len(sorted_gt_classes)
    
    # Create class index mapping
    class_to_idx = {cls: idx for idx, cls in enumerate(sorted_gt_classes)}
    
    # Initialize confusion matrix: rows=GT classes, cols=GT classes + "Other" + "Missed"
    # Columns: [class_0, class_1, ..., class_n, Other, Missed]
    cm = np.zeros((n_classes, n_classes + 2), dtype=int)
    
    for gt_class, pred_class in confusion_pairs:
        if gt_class not in class_to_idx:
            # GT class not in feeder set, skip
            continue
        
        gt_idx = class_to_idx[gt_class]
        
        if pred_class == -1:
            # Missed (False Negative)
            cm[gt_idx, n_classes + 1] += 1
        elif pred_class in class_to_idx:
            # Prediction matches a feeder class
            pred_idx = class_to_idx[pred_class]
            cm[gt_idx, pred_idx] += 1
        else:
            # Prediction is a class NOT in feeder -> "Other"
            cm[gt_idx, n_classes] += 1
    
    # Create labels
    if class_names:
        labels = [class_names.get(cls, f"Class {cls}") for cls in sorted_gt_classes]
    else:
        labels = [f"Class {cls}" for cls in sorted_gt_classes]
    
    labels.extend(["Other", "Missed"])
    
    return cm, labels, sorted_gt_classes


def plot_feeder_confusion_matrix(confusion_pairs: List[Tuple[int, int]],
                                  gt_classes: set,
                                  title: str = "Confusion Matrix",
                                  class_names: Dict[int, str] = None,
                                  output_path: str = None):
    """
    Plot confusion matrix restricted to feeder GT classes.
    
    Args:
        confusion_pairs: List of (gt_class, pred_class) tuples
        gt_classes: Set of GT class IDs present in the feeder
        title: Title for the plot
        class_names: Optional dict mapping class IDs to names
        output_path: Path to save the plot image
    """
    cm, labels, sorted_classes = build_feeder_confusion_matrix(
        confusion_pairs, gt_classes, class_names
    )
    
    n_gt = len(sorted_classes)
    
    # Create figure
    fig, ax = plt.subplots(figsize=(max(10, n_gt + 4), max(8, n_gt + 2)))
    
    # Create colormap - use different colors for "Other" and "Missed" columns
    # Main matrix uses Blues, Other/Missed columns use different colors
    row_labels = labels[:n_gt]  # GT class names
    col_labels = labels  # All column names
    
    # Plot heatmap
    im = ax.imshow(cm, cmap='Blues', aspect='auto')
    
    # Highlight "Other" and "Missed" columns with different background
    for i in range(n_gt):
        # "Other" column
        ax.add_patch(plt.Rectangle((n_gt - 0.5, i - 0.5), 1, 1, 
                                    fill=False, edgecolor='orange', linewidth=2))
        # "Missed" column
        ax.add_patch(plt.Rectangle((n_gt + 0.5, i - 0.5), 1, 1, 
                                    fill=False, edgecolor='red', linewidth=2))
    
    # Add colorbar
    cbar = ax.figure.colorbar(im, ax=ax)
    cbar.ax.set_ylabel("Count", rotation=-90, va="bottom")
    
    # Set ticks and labels
    ax.set_xticks(np.arange(len(col_labels)))
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_xticklabels(col_labels, rotation=45, ha="right")
    ax.set_yticklabels(row_labels)
    
    # Add text annotations
    thresh = cm.max() / 2
    for i in range(n_gt):
        for j in range(len(col_labels)):
            color = "white" if cm[i, j] > thresh else "black"
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", color=color, fontsize=10)
    
    ax.set_xlabel('Predicted Class', fontsize=12)
    ax.set_ylabel('Ground Truth Class', fontsize=12)
    ax.set_title(f'{title}\n(Rows: GT classes in feeder | Cols: Same + Other + Missed)', fontsize=14, fontweight='bold')
    
    # Add legend
    legend_text = (f"Orange border: 'Other' (predicted class not in feeder set)\n"
                   f"Red border: 'Missed' (False Negatives)")
    ax.text(0.5, -0.15, legend_text, transform=ax.transAxes, fontsize=9,
            ha='center', va='top', style='italic')
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Confusion matrix saved to: {output_path}")
    else:
        auto_path = f"{title.replace(' ', '_').lower()}_confusion_matrix.png"
        plt.savefig(auto_path, dpi=300, bbox_inches='tight')
        print(f"Confusion matrix saved to: {auto_path}")
    
    plt.close()
    
    return cm, labels


def plot_results_combined(df: pd.DataFrame, 
                          all_results_raw: List[Dict],
                          selected_result: Dict,
                          gt_classes: set,
                          class_names: Dict[int, str] = None,
                          title: str = "Detection Metrics", 
                          output_path: str = None):
    """
    Create combined 3x2 visualization with detection metrics, IoU histogram, and confusion matrix.
    
    Args:
        df: DataFrame with results
        all_results_raw: List of raw result dictionaries with IoU data
        selected_result: Result dict for selected confidence level (for histogram and confusion matrix)
        gt_classes: Set of GT class IDs present in the feeder
        class_names: Optional dict mapping class IDs to names
        title: Title for the plots
        output_path: Path to save the plot image (optional)
    """
    # Create 3x2 subplot layout
    fig, axes = plt.subplots(3, 2, figsize=(14, 15))
    fig.suptitle(f"{title}\nDETECTION METRICS SUMMARY", fontsize=16, fontweight='bold')
    
    conf_levels = df['confidence_level'].values
    
    # Find peak F1 score
    max_f1_idx = df['f1_score'].idxmax()
    max_f1_conf = df.loc[max_f1_idx, 'confidence_level']
    max_f1_value = df.loc[max_f1_idx, 'f1_score']
    
    # =====================================================================
    # Plot 1 (Row 0, Col 0): Precision, Recall, and F1 Score
    # =====================================================================
    ax1 = axes[0, 0]
    ax1.plot(conf_levels, df['precision'], 'b-o', label='Precision', linewidth=2, markersize=6)
    ax1.plot(conf_levels, df['recall'], 'r-s', label='Recall', linewidth=2, markersize=6)
    ax1.plot(conf_levels, df['f1_score'], 'g-^', label='F1 Score', linewidth=2, markersize=6)
    ax1.axvline(x=max_f1_conf, color='purple', linestyle='--', linewidth=2, alpha=0.7, 
                label=f'Peak F1={max_f1_value:.3f} @ {max_f1_conf:.2f}')
    ax1.set_xlabel('Confidence Threshold', fontsize=11)
    ax1.set_ylabel('Score', fontsize=11)
    ax1.set_title('Precision, Recall & F1 Score vs Confidence', fontsize=12, fontweight='bold')
    ax1.legend(loc='best', fontsize=9)
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim([0, 1.05])
    
    # =====================================================================
    # Plot 2 (Row 0, Col 1): FP per Image - exclude low thresholds that skew the scale
    # =====================================================================
    ax2 = axes[0, 1]
    excluded_thresholds = [0.01, 0.02, 0.05]
    mask_fp = ~df['confidence_level'].isin(excluded_thresholds)
    df_filtered_fp = df[mask_fp]
    ax2.plot(df_filtered_fp['confidence_level'], df_filtered_fp['fp_per_image'], 'm-d', linewidth=2, markersize=6)
    ax2.axvline(x=max_f1_conf, color='purple', linestyle='--', linewidth=2, alpha=0.7)
    ax2.set_xlabel('Confidence Threshold', fontsize=11)
    ax2.set_ylabel('FP per Image', fontsize=11)
    ax2.set_title('False Positives per Image', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    # Add text annotation for excluded low thresholds
    excluded_fp_data = df[df['confidence_level'].isin(excluded_thresholds)]
    if not excluded_fp_data.empty:
        text_lines_fp = ["Excluded (high values):"]
        for _, row in excluded_fp_data.iterrows():
            text_lines_fp.append(f"  {row['confidence_level']:.2f}: {row['fp_per_image']:.2f} FP/img")
        annotation_text_fp = "\n".join(text_lines_fp)
        ax2.text(0.98, 0.98, annotation_text_fp, transform=ax2.transAxes, fontsize=8,
                verticalalignment='top', horizontalalignment='right', fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8, edgecolor='gray'))
    
    # =====================================================================
    # Plot 3 (Row 1, Col 0): FP Breakdown (Stacked Bar)
    # =====================================================================
    ax3 = axes[1, 0]
    excluded_thresholds = [0.01, 0.02, 0.05]
    
    # Filter out low thresholds for the bar chart
    mask = ~df['confidence_level'].isin(excluded_thresholds)
    df_filtered = df[mask]
    conf_levels_filtered = df_filtered['confidence_level'].values
    
    width = 0.03
    ax3.bar(conf_levels_filtered, df_filtered['fp_background'], width, label='FP-Background', color='#ff6b6b')
    ax3.bar(conf_levels_filtered, df_filtered['fp_misclass'], width, bottom=df_filtered['fp_background'].values, 
            label='FP-Misclassification', color='#ffa500')
    ax3.bar(conf_levels_filtered, df_filtered['fp_duplicate'], width, 
            bottom=df_filtered['fp_background'].values + df_filtered['fp_misclass'].values,
            label='FP-Duplicate', color='#4effed')
    ax3.axvline(x=max_f1_conf, color='purple', linestyle='--', linewidth=2, alpha=0.7)
    ax3.set_xlabel('Confidence Threshold', fontsize=11)
    ax3.set_ylabel('Count', fontsize=11)
    ax3.set_title('False Positive Breakdown', fontsize=12, fontweight='bold')
    ax3.legend(loc='upper right', fontsize=9)
    ax3.grid(True, alpha=0.3, axis='y')
    
    # Add text annotation for excluded low thresholds
    excluded_data = df[df['confidence_level'].isin(excluded_thresholds)]
    if not excluded_data.empty:
        text_lines = ["Excluded (high counts):"]
        for _, row in excluded_data.iterrows():
            total = int(row['fp_background'] + row['fp_misclass'] + row['fp_duplicate'])
            text_lines.append(f"  {row['confidence_level']:.2f}: BG={int(row['fp_background'])}, "
                            f"Misc={int(row['fp_misclass'])}, Dup={int(row['fp_duplicate'])} (Total={total})")
        annotation_text = "\n".join(text_lines)
        ax3.text(0.02, 0.98, annotation_text, transform=ax3.transAxes, fontsize=8,
                verticalalignment='top', fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8, edgecolor='gray'))
    
    # =====================================================================
    # Plot 4 (Row 1, Col 1): TP and FN
    # =====================================================================
    ax4 = axes[1, 1]
    ax4.plot(conf_levels, df['tp'], 'b-o', label='True Positives', linewidth=2, markersize=6)
    ax4.plot(conf_levels, df['fn'], 'r-s', label='False Negatives', linewidth=2, markersize=6)
    ax4.axvline(x=max_f1_conf, color='purple', linestyle='--', linewidth=2, alpha=0.7)
    ax4.set_xlabel('Confidence Threshold', fontsize=11)
    ax4.set_ylabel('Count', fontsize=11)
    ax4.set_title('True Positives & False Negatives', fontsize=12, fontweight='bold')
    ax4.legend(loc='best', fontsize=10)
    ax4.grid(True, alpha=0.3)
    
    # =====================================================================
    # Plot 5 (Row 2, Col 0): IoU Distribution Histogram
    # =====================================================================
    ax5 = axes[2, 0]
    if selected_result and selected_result.get('tp_ious'):
        tp_ious = selected_result['tp_ious']
        selected_conf = selected_result['confidence_level']
        ax5.hist(tp_ious, bins=20, range=(0.5, 1.0), color='steelblue', edgecolor='black', alpha=0.7)
        ax5.axvline(x=np.mean(tp_ious), color='red', linestyle='-', linewidth=2, 
                    label=f'Mean = {np.mean(tp_ious):.3f}')
        ax5.axvline(x=np.median(tp_ious), color='green', linestyle='--', linewidth=2,
                    label=f'Median = {np.median(tp_ious):.3f}')
        ax5.set_title(f'IoU Distribution of TPs @ conf={selected_conf:.2f}', fontsize=12, fontweight='bold')
    else:
        ax5.set_title('IoU Distribution of TPs (No data)', fontsize=12, fontweight='bold')
    ax5.set_xlabel('IoU', fontsize=11)
    ax5.set_ylabel('Count', fontsize=11)
    ax5.legend(loc='upper left', fontsize=10)
    ax5.grid(True, alpha=0.3)
    
    # =====================================================================
    # Plot 6 (Row 2, Col 1): Focused Confusion Matrix
    # =====================================================================
    ax6 = axes[2, 1]
    if selected_result and gt_classes:
        cm, labels, sorted_classes = build_feeder_confusion_matrix(
            selected_result['confusion_pairs'], gt_classes, class_names
        )
        n_gt = len(sorted_classes)
        
        row_labels = labels[:n_gt]  # GT class names
        col_labels = labels  # All column names
        
        # Plot heatmap
        im = ax6.imshow(cm, cmap='Blues', aspect='auto')
        
        # Highlight "Other" and "Missed" columns
        for i in range(n_gt):
            ax6.add_patch(plt.Rectangle((n_gt - 0.5, i - 0.5), 1, 1, 
                                        fill=False, edgecolor='orange', linewidth=2))
            ax6.add_patch(plt.Rectangle((n_gt + 0.5, i - 0.5), 1, 1, 
                                        fill=False, edgecolor='red', linewidth=2))
        
        # Add colorbar
        cbar = ax6.figure.colorbar(im, ax=ax6)
        cbar.ax.set_ylabel("Count", rotation=-90, va="bottom", fontsize=9)
        
        # Set ticks and labels
        ax6.set_xticks(np.arange(len(col_labels)))
        ax6.set_yticks(np.arange(len(row_labels)))
        ax6.set_xticklabels(col_labels, rotation=45, ha="right", fontsize=8)
        ax6.set_yticklabels(row_labels, fontsize=8)
        
        # Add text annotations
        thresh = cm.max() / 2 if cm.max() > 0 else 1
        for i in range(n_gt):
            for j in range(len(col_labels)):
                color = "white" if cm[i, j] > thresh else "black"
                ax6.text(j, i, f"{cm[i, j]}", ha="center", va="center", color=color, fontsize=8)
        
        ax6.set_xlabel('Predicted Class', fontsize=10)
        ax6.set_ylabel('Ground Truth Class', fontsize=10)
        selected_conf = selected_result['confidence_level']
        ax6.set_title(f'{title} @ conf={selected_conf:.2f}\n(Rows: GT classes in feeder | Cols: Same + Other + Missed)', 
                     fontsize=10, fontweight='bold')
    else:
        ax6.text(0.5, 0.5, 'No confusion data available', ha='center', va='center', fontsize=12)
        ax6.set_title('Confusion Matrix', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"\nCombined plot saved to: {output_path}")
    else:
        # Auto-generate filename if not provided
        auto_path = f"{title.replace(' ', '_').lower()}_metrics.png"
        plt.savefig(auto_path, dpi=300, bbox_inches='tight')
        print(f"\nCombined plot saved to: {auto_path}")
    
    plt.close()


def plot_localization_quality(all_results: List[Dict], 
                               title: str = "Localization Quality",
                               output_path: str = None):
    """
    Plot localization quality metrics (IoU distribution of matched TPs).
    
    Args:
        all_results: List of result dictionaries containing 'tp_ious' and 'confidence_level'
        title: Title for the plot
        output_path: Path to save the plot image
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f"{title}\nLOCALIZATION QUALITY (Box Tightness)", fontsize=16, fontweight='bold')
    
    # Extract data
    conf_levels = [r['confidence_level'] for r in all_results]
    mean_ious = [r['mean_iou'] for r in all_results]
    median_ious = [r['median_iou'] for r in all_results]
    std_ious = [r['std_iou'] for r in all_results]
    
    # Find best confidence based on peak F1 (use the result with metrics)
    f1_scores = [r.get('f1_score', 0) for r in all_results]
    best_idx = np.argmax(f1_scores) if f1_scores else 0
    best_conf = conf_levels[best_idx] if conf_levels else 0
    
    # Plot 1: Mean and Median IoU vs Confidence
    ax1 = axes[0, 0]
    ax1.plot(conf_levels, mean_ious, 'b-o', label='Mean IoU', linewidth=2, markersize=6)
    ax1.plot(conf_levels, median_ious, 'g-s', label='Median IoU', linewidth=2, markersize=6)
    ax1.fill_between(conf_levels, 
                     np.array(mean_ious) - np.array(std_ious),
                     np.array(mean_ious) + np.array(std_ious),
                     alpha=0.2, color='blue', label='±1 Std')
    ax1.axvline(x=best_conf, color='purple', linestyle='--', linewidth=2, alpha=0.7,
                label=f'Peak F1 @ {best_conf:.2f}')
    ax1.axhline(y=0.5, color='red', linestyle=':', linewidth=1, alpha=0.5, label='IoU threshold (0.5)')
    ax1.set_xlabel('Confidence Threshold', fontsize=11)
    ax1.set_ylabel('IoU', fontsize=11)
    ax1.set_title('Mean/Median IoU of TPs vs Confidence', fontsize=12, fontweight='bold')
    ax1.legend(loc='best', fontsize=9)
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim([0.4, 1.0])
    
    # Plot 2: IoU distribution histogram (combined from all confidence levels at best threshold)
    ax2 = axes[0, 1]
    best_tp_ious = all_results[best_idx]['tp_ious'] if all_results else []
    if best_tp_ious:
        ax2.hist(best_tp_ious, bins=20, range=(0.5, 1.0), color='steelblue', edgecolor='black', alpha=0.7)
        ax2.axvline(x=np.mean(best_tp_ious), color='red', linestyle='-', linewidth=2, 
                    label=f'Mean = {np.mean(best_tp_ious):.3f}')
        ax2.axvline(x=np.median(best_tp_ious), color='green', linestyle='--', linewidth=2,
                    label=f'Median = {np.median(best_tp_ious):.3f}')
    ax2.set_xlabel('IoU', fontsize=11)
    ax2.set_ylabel('Count', fontsize=11)
    ax2.set_title(f'IoU Distribution of TPs @ conf={best_conf:.2f}', fontsize=12, fontweight='bold')
    ax2.legend(loc='best', fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Box plot of IoU distribution across confidence levels
    ax3 = axes[1, 0]
    # Select a subset of confidence levels for readability
    selected_indices = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18]  # Every other or so
    selected_indices = [i for i in selected_indices if i < len(all_results)]
    
    box_data = [all_results[i]['tp_ious'] for i in selected_indices if all_results[i]['tp_ious']]
    box_labels = [f"{all_results[i]['confidence_level']:.2f}" for i in selected_indices if all_results[i]['tp_ious']]
    
    if box_data:
        bp = ax3.boxplot(box_data, labels=box_labels, patch_artist=True)
        for patch in bp['boxes']:
            patch.set_facecolor('lightblue')
    ax3.axhline(y=0.5, color='red', linestyle=':', linewidth=1, alpha=0.5, label='IoU threshold')
    ax3.set_xlabel('Confidence Threshold', fontsize=11)
    ax3.set_ylabel('IoU', fontsize=11)
    ax3.set_title('IoU Distribution Box Plot (Selected Thresholds)', fontsize=12, fontweight='bold')
    ax3.grid(True, alpha=0.3, axis='y')
    ax3.set_ylim([0.4, 1.0])
    
    # Plot 4: IoU percentiles vs confidence
    ax4 = axes[1, 1]
    p25_ious = []
    p75_ious = []
    p90_ious = []
    for r in all_results:
        if r['tp_ious']:
            p25_ious.append(np.percentile(r['tp_ious'], 25))
            p75_ious.append(np.percentile(r['tp_ious'], 75))
            p90_ious.append(np.percentile(r['tp_ious'], 90))
        else:
            p25_ious.append(0)
            p75_ious.append(0)
            p90_ious.append(0)
    
    ax4.plot(conf_levels, p25_ious, 'c-^', label='25th percentile', linewidth=2, markersize=5)
    ax4.plot(conf_levels, median_ious, 'g-s', label='50th (Median)', linewidth=2, markersize=5)
    ax4.plot(conf_levels, p75_ious, 'orange', marker='d', linestyle='-', label='75th percentile', linewidth=2, markersize=5)
    ax4.plot(conf_levels, p90_ious, 'r-o', label='90th percentile', linewidth=2, markersize=5)
    ax4.axvline(x=best_conf, color='purple', linestyle='--', linewidth=2, alpha=0.7)
    ax4.set_xlabel('Confidence Threshold', fontsize=11)
    ax4.set_ylabel('IoU', fontsize=11)
    ax4.set_title('IoU Percentiles vs Confidence', fontsize=12, fontweight='bold')
    ax4.legend(loc='best', fontsize=9)
    ax4.grid(True, alpha=0.3)
    ax4.set_ylim([0.4, 1.0])
    
    plt.tight_layout()
    
    if output_path:
        base, ext = os.path.splitext(output_path)
        loc_path = f"{base}_localization{ext}"
        plt.savefig(loc_path, dpi=300, bbox_inches='tight')
        print(f"Localization quality plot saved to: {loc_path}")
    else:
        auto_path = f"{title.replace(' ', '_').lower()}_localization.png"
        plt.savefig(auto_path, dpi=300, bbox_inches='tight')
        print(f"Localization quality plot saved to: {auto_path}")
    
    plt.close()


def plot_results(df: pd.DataFrame, title: str = "Detection Metrics", output_path: str = None):
    """
    Create visualization plots of detection metrics.
    
    Args:
        df: DataFrame with results
        title: Title for the plots
        output_path: Path to save the plot image (optional)
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f"{title}\nDETECTION METRICS SUMMARY", fontsize=16, fontweight='bold')
    
    conf_levels = df['confidence_level'].values
    
    # Find peak F1 score
    max_f1_idx = df['f1_score'].idxmax()
    max_f1_conf = df.loc[max_f1_idx, 'confidence_level']
    max_f1_value = df.loc[max_f1_idx, 'f1_score']
    
    # Plot 1: Precision, Recall, and F1 Score
    ax1 = axes[0, 0]
    ax1.plot(conf_levels, df['precision'], 'b-o', label='Precision', linewidth=2, markersize=6)
    ax1.plot(conf_levels, df['recall'], 'r-s', label='Recall', linewidth=2, markersize=6)
    ax1.plot(conf_levels, df['f1_score'], 'g-^', label='F1 Score', linewidth=2, markersize=6)
    ax1.axvline(x=max_f1_conf, color='purple', linestyle='--', linewidth=2, alpha=0.7, 
                label=f'Peak F1={max_f1_value:.3f} @ {max_f1_conf:.2f}')
    ax1.set_xlabel('Confidence Threshold', fontsize=11)
    ax1.set_ylabel('Score', fontsize=11)
    ax1.set_title('Precision, Recall & F1 Score vs Confidence', fontsize=12, fontweight='bold')
    ax1.legend(loc='best', fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim([0, 1.05])
    
    # Plot 2: FP per Image - exclude low thresholds that skew the scale
    ax2 = axes[0, 1]
    mask_fp = ~df['confidence_level'].isin(excluded_thresholds)
    df_filtered_fp = df[mask_fp]
    ax2.plot(df_filtered_fp['confidence_level'], df_filtered_fp['fp_per_image'], 'm-d', linewidth=2, markersize=6)
    ax2.axvline(x=max_f1_conf, color='purple', linestyle='--', linewidth=2, alpha=0.7)
    ax2.set_xlabel('Confidence Threshold', fontsize=11)
    ax2.set_ylabel('FP per Image', fontsize=11)
    ax2.set_title('False Positives per Image', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    # Add text annotation for excluded low thresholds
    excluded_fp_data = df[df['confidence_level'].isin(excluded_thresholds)]
    if not excluded_fp_data.empty:
        text_lines_fp = ["Excluded (high values):"]
        for _, row in excluded_fp_data.iterrows():
            text_lines_fp.append(f"  {row['confidence_level']:.2f}: {row['fp_per_image']:.2f} FP/img")
        annotation_text_fp = "\n".join(text_lines_fp)
        ax2.text(0.98, 0.98, annotation_text_fp, transform=ax2.transAxes, fontsize=8,
                verticalalignment='top', horizontalalignment='right', fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8, edgecolor='gray'))
    
    # Plot 3: FP Breakdown (Stacked Bar) - exclude low thresholds that skew the scale
    ax3 = axes[1, 0]
    excluded_thresholds = [0.01, 0.02, 0.05]
    
    # Filter out low thresholds for the bar chart
    mask = ~df['confidence_level'].isin(excluded_thresholds)
    df_filtered = df[mask]
    conf_levels_filtered = df_filtered['confidence_level'].values
    
    width = 0.03
    ax3.bar(conf_levels_filtered, df_filtered['fp_background'], width, label='FP-Background', color='#ff6b6b')
    ax3.bar(conf_levels_filtered, df_filtered['fp_misclass'], width, bottom=df_filtered['fp_background'].values, 
            label='FP-Misclassification', color='#ffa500')
    ax3.bar(conf_levels_filtered, df_filtered['fp_duplicate'], width, 
            bottom=df_filtered['fp_background'].values + df_filtered['fp_misclass'].values,
            label='FP-Duplicate', color='#4effed')
    ax3.axvline(x=max_f1_conf, color='purple', linestyle='--', linewidth=2, alpha=0.7)
    ax3.set_xlabel('Confidence Threshold', fontsize=11)
    ax3.set_ylabel('Count', fontsize=11)
    ax3.set_title('False Positive Breakdown', fontsize=12, fontweight='bold')
    ax3.legend(loc='upper right', fontsize=9)
    ax3.grid(True, alpha=0.3, axis='y')
    
    # Add text annotation for excluded low thresholds
    excluded_data = df[df['confidence_level'].isin(excluded_thresholds)]
    if not excluded_data.empty:
        text_lines = ["Excluded (high counts):"]
        for _, row in excluded_data.iterrows():
            total = int(row['fp_background'] + row['fp_misclass'] + row['fp_duplicate'])
            text_lines.append(f"  {row['confidence_level']:.2f}: BG={int(row['fp_background'])}, "
                            f"Misc={int(row['fp_misclass'])}, Dup={int(row['fp_duplicate'])} (Total={total})")
        annotation_text = "\n".join(text_lines)
        ax3.text(0.02, 0.98, annotation_text, transform=ax3.transAxes, fontsize=8,
                verticalalignment='top', fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8, edgecolor='gray'))
    
    # Plot 4: TP and FN
    ax4 = axes[1, 1]
    ax4.plot(conf_levels, df['tp'], 'b-o', label='True Positives', linewidth=2, markersize=6)
    ax4.plot(conf_levels, df['fn'], 'r-s', label='False Negatives', linewidth=2, markersize=6)
    ax4.axvline(x=max_f1_conf, color='purple', linestyle='--', linewidth=2, alpha=0.7)
    ax4.set_xlabel('Confidence Threshold', fontsize=11)
    ax4.set_ylabel('Count', fontsize=11)
    ax4.set_title('True Positives & False Negatives', fontsize=12, fontweight='bold')
    ax4.legend(loc='best', fontsize=10)
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"\nPlot saved to: {output_path}")
    else:
        # Auto-generate filename if not provided
        auto_path = f"{title.replace(' ', '_').lower()}_metrics.png"
        plt.savefig(auto_path, dpi=300, bbox_inches='tight')
        print(f"\nPlot saved to: {auto_path}")
    
    plt.close()


def print_results_table(df: pd.DataFrame, title: str = ""):
    """
    Print results in a nicely formatted table.
    
    Args:
        df: DataFrame with results
        title: Optional title to display above the table
    """
    if title:
        print("\n" + "="*100)
        print(title.center(100))
    print("\n" + "="*100)
    print("DETECTION METRICS SUMMARY")
    print("="*100)
    
    # Main metrics table
    print(f"\n{'Conf':<8} {'Precision':<11} {'Recall':<11} {'F1 Score':<11} {'FP/Img':<10} {'Mean IoU':<11} {'Median IoU':<11}")
    print("-"*100)
    
    for _, row in df.iterrows():
        print(f"{row['confidence_level']:<8.2f} {row['precision']:<11.4f} {row['recall']:<11.4f} "
              f"{row['f1_score']:<11.4f} {row['fp_per_image']:<10.2f} {row['mean_iou']:<11.4f} {row['median_iou']:<11.4f}")
    
    # Detailed FP breakdown
    print("\n" + "="*100)
    print("FALSE POSITIVE BREAKDOWN")
    print("="*100)
    print(f"\n{'Conf':<8} {'Total FP':<10} {'FP-BG':<10} {'FP-Misc':<10} {'FP-Dup':<10} {'TP':<10} {'FN':<10}")
    print("-"*100)
    
    for _, row in df.iterrows():
        print(f"{row['confidence_level']:<8.2f} {int(row['fp']):<10d} {int(row['fp_background']):<10d} "
              f"{int(row['fp_misclass']):<10d} {int(row['fp_duplicate']):<10d} {int(row['tp']):<10d} {int(row['fn']):<10d}")
    
    # Localization quality summary
    print("\n" + "="*100)
    print("LOCALIZATION QUALITY (Box Tightness)")
    print("="*100)
    print(f"\n{'Conf':<8} {'Mean IoU':<11} {'Median IoU':<11} {'Std IoU':<11} {'TP Count':<11}")
    print("-"*100)
    
    for _, row in df.iterrows():
        print(f"{row['confidence_level']:<8.2f} {row['mean_iou']:<11.4f} {row['median_iou']:<11.4f} "
              f"{row['std_iou']:<11.4f} {int(row['tp']):<11d}")
    
    print("\nLegend:")
    print("  FP-BG:      False Positives - Background (IoU < 0.5 with any GT)")
    print("  FP-Misc:    False Positives - Misclassification (IoU ≥ 0.5, wrong class)")
    print("  FP-Dup:     False Positives - Duplicate (IoU ≥ 0.5, GT already matched)")
    print("  Mean IoU:   Average IoU of matched True Positives (localization quality)")
    print("  Median IoU: Median IoU of matched True Positives")
    print("  Std IoU:    Standard deviation of TP IoU values")
    print("\n" + "="*100)


if __name__ == "__main__":
    import argparse
    import json
    
    parser = argparse.ArgumentParser(
        description='Calculate object detection metrics for different confidence thresholds',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
Examples:
  python results_counter.py --results-dir D-DETR
  python results_counter.py --results-dir Faster_R-CNN --title "Faster R-CNN Results"
  python results_counter.py --results-dir Faster_R-CNN_round3 --title "Faster R-CNN Round 3Results"
  python results_counter.py --results-dir YOLOV7 --output-csv yolo.csv --output-plot yolo.png
  python results_counter.py --results-dir D-DETR --gt-labels custom_labels/ --iou 0.6
  python results_counter.py --results-dir D-DETR --class-names '{"0": "cat", "1": "dog"}'
  python results_counter.py --results-dir D-DETR --confusion-conf 0.5
        '''
    )
    
    parser.add_argument('--results-dir', '-r', required=True,
                       help='Root directory containing confidence level folders')
    parser.add_argument('--gt-labels', '-g', 
                       default=r'D:\workspace\bird_detection\data\test_results\labels',
                       help='Directory containing ground truth labels (default: %(default)s)')
    parser.add_argument('--output-csv', '-c',
                       help='Path to save results as CSV')
    parser.add_argument('--output-plot', '-p',
                       help='Path to save the plot image')
    parser.add_argument('--title', '-t',
                       help='Title for the plot and output')
    parser.add_argument('--iou', '-i', type=float, default=0.5,
                       help='IoU threshold for matching (default: 0.5)')
    parser.add_argument('--class-names', '-n',
                       help='JSON string mapping class IDs to names, e.g., \'{"0": "cat", "1": "dog"}\'')
    parser.add_argument('--confusion-conf', '-cc', type=float, default=None,
                       help='Confidence level for confusion matrix (default: peak F1 threshold)')
    
    args = parser.parse_args()
    
    # Parse class names if provided
    class_names = None
    if args.class_names:
        try:
            class_names_raw = json.loads(args.class_names)
            class_names = {int(k): v for k, v in class_names_raw.items()}
        except json.JSONDecodeError as e:
            print(f"Warning: Could not parse class-names JSON: {e}")
    
    # Calculate results
    df = calculate_results(
        results_root_dir=args.results_dir,
        gt_labels_dir=args.gt_labels,
        iou_threshold=args.iou,
        output_csv=args.output_csv,
        title=args.title,
        output_plot=args.output_plot,
        class_names=class_names,
        selected_confidence=args.confusion_conf
    )
    
    # Print results
    print_results_table(df, title=args.title if args.title else "")
