"""
Plotting utilities for Faster R-CNN
Contains all plotting and visualization functions for model evaluation

This module provides:
- Confusion matrix computation and visualization
- Precision-Recall curves
- mAP calculations and visualizations
- F1/Precision/Recall vs confidence curves
- YOLO-style metric plots

Configuration:
- Confidence threshold: 0.001 (matches COCO evaluation standard)
- This ensures mAP calculations align with Detectron2's COCOEvaluator results
"""

import os
import sys
import json
from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict

from detectron2.config import get_cfg
from detectron2 import model_zoo
from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.engine import DefaultPredictor
from detectron2.utils.logger import setup_logger

import logging

# Setup logger
setup_logger()
logger = logging.getLogger("detectron2")


# ================================================================================================
# UTILITY FUNCTIONS
# ================================================================================================

def compute_iou(box1, box2):
    """Compute IoU between two boxes in [x1,y1,x2,y2] format"""
    x1_inter = max(box1[0], box2[0])
    y1_inter = max(box1[1], box2[1])
    x2_inter = min(box1[2], box2[2])
    y2_inter = min(box1[3], box2[3])
    
    if x2_inter < x1_inter or y2_inter < y1_inter:
        return 0.0
    
    inter_area = (x2_inter - x1_inter) * (y2_inter - y1_inter)
    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union_area = box1_area + box2_area - inter_area
    
    return inter_area / union_area if union_area > 0 else 0.0


def load_coco_json(json_file, image_root, dataset_name):
    """Load COCO format annotations"""
    from detectron2.data.datasets import load_coco_json as detectron2_load_coco_json
    return detectron2_load_coco_json(json_file, image_root, dataset_name)


def register_custom_dataset(dataset_root):
    """Register custom COCO dataset"""
    # Register training dataset
    DatasetCatalog.register(
        "birds_train",
        lambda: load_coco_json(
            os.path.join(dataset_root, "annotations", "instances_train.json"),
            os.path.join(dataset_root, "train"),
            "birds_train"
        )
    )
    
    # Register validation dataset
    DatasetCatalog.register(
        "birds_val",
        lambda: load_coco_json(
            os.path.join(dataset_root, "annotations", "instances_val.json"),
            os.path.join(dataset_root, "val"),
            "birds_val"
        )
    )
    
    # Load categories from the annotation file
    with open(os.path.join(dataset_root, "annotations", "instances_train.json"), 'r') as f:
        coco_data = json.load(f)
        # Sort categories by ID to ensure correct ordering
        categories_sorted = sorted(coco_data['categories'], key=lambda x: x['id'])
        categories = [cat['name'] for cat in categories_sorted]
        num_classes = len(categories)
    
    # Set metadata
    MetadataCatalog.get("birds_train").set(thing_classes=categories)
    MetadataCatalog.get("birds_val").set(thing_classes=categories)
    
    logger.info(f"Registered dataset with {num_classes} classes")
    logger.info(f"Class names: {categories}")
    return num_classes, categories


# ================================================================================================
# CONFUSION MATRIX FUNCTIONS
# ================================================================================================

def compute_confusion_matrix(predictor, dataset_dicts, num_classes, class_names, iou_threshold=0.5):
    """
    Compute confusion matrix for object detection
    
    Args:
        predictor: Detectron2 predictor
        dataset_dicts: List of dataset dictionaries
        num_classes: Number of classes
        class_names: List of class names
        iou_threshold: IoU threshold for matching predictions to ground truth
    
    Returns:
        confusion_matrix: numpy array of shape (num_classes+1, num_classes+1)
                         Last row/col is for background/FP/FN
    """
    # Confusion matrix: rows=true, cols=predicted, +1 for background
    confusion = np.zeros((num_classes + 1, num_classes + 1), dtype=np.int64)
    
    logger.info(f"Computing confusion matrix on {len(dataset_dicts)} images...")
    
    for idx, dataset_dict in enumerate(dataset_dicts):
        if idx % 100 == 0:
            logger.info(f"Processing image {idx}/{len(dataset_dicts)}")
        
        # Get predictions
        img = cv2.imread(dataset_dict["file_name"])
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # Convert BGR to RGB
        outputs = predictor(img)
        instances = outputs["instances"].to("cpu")
        
        pred_boxes = instances.pred_boxes.tensor.numpy()
        pred_classes = instances.pred_classes.numpy()
        pred_scores = instances.scores.numpy()
        
        # Get ground truth
        gt_boxes = np.array([ann["bbox"] for ann in dataset_dict["annotations"]])
        gt_classes = np.array([ann["category_id"] for ann in dataset_dict["annotations"]])
        
        # Convert COCO format [x,y,w,h] to [x1,y1,x2,y2]
        if len(gt_boxes) > 0:
            gt_boxes[:, 2] = gt_boxes[:, 0] + gt_boxes[:, 2]
            gt_boxes[:, 3] = gt_boxes[:, 1] + gt_boxes[:, 3]
        
        # Track which GT boxes have been matched
        matched_gt = set()
        
        # Match predictions to ground truth
        for pred_box, pred_class in zip(pred_boxes, pred_classes):
            best_iou = 0
            best_gt_idx = -1
            
            for gt_idx, gt_box in enumerate(gt_boxes):
                if gt_idx in matched_gt:
                    continue
                
                iou = compute_iou(pred_box, gt_box)
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = gt_idx
            
            if best_iou >= iou_threshold and best_gt_idx >= 0:
                # True positive - matched to ground truth
                gt_class = gt_classes[best_gt_idx]
                confusion[gt_class, pred_class] += 1
                matched_gt.add(best_gt_idx)
            else:
                # False positive - predicted but no matching ground truth
                confusion[num_classes, pred_class] += 1  # Background row
        
        # Count false negatives - GT boxes that weren't matched
        for gt_idx, gt_class in enumerate(gt_classes):
            if gt_idx not in matched_gt:
                confusion[gt_class, num_classes] += 1  # Background column
    
    logger.info("Confusion matrix computation complete")
    return confusion


def plot_confusion_matrix(confusion, class_names, save_path):
    """Plot and save confusion matrix - both raw counts and normalized versions"""
    # Add background label
    labels = class_names + ["Background"]
    
    # Get base path without extension
    base_path = os.path.splitext(save_path)[0]
    
    # 1. Plot raw counts (original)
    plt.figure(figsize=(max(10, len(labels)), max(8, len(labels) * 0.8)))
    sns.heatmap(confusion, annot=True, fmt='d', cmap='Blues', 
                xticklabels=labels, yticklabels=labels,
                cbar_kws={'label': 'Count'})
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix (Raw Counts)')
    plt.tight_layout()
    raw_path = f"{base_path}_raw.png"
    plt.savefig(raw_path, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Saved raw confusion matrix to {raw_path}")
    
    # 2. Plot normalized by row (true class) - shows what % of each true class was predicted as each class
    confusion_norm_row = confusion.astype('float') / (confusion.sum(axis=1, keepdims=True) + 1e-10)
    plt.figure(figsize=(max(10, len(labels)), max(8, len(labels) * 0.8)))
    sns.heatmap(confusion_norm_row, annot=True, fmt='.2f', cmap='Blues', 
                xticklabels=labels, yticklabels=labels,
                cbar_kws={'label': 'Proportion'}, vmin=0, vmax=1)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix (Normalized by True Class)')
    plt.tight_layout()
    norm_row_path = f"{base_path}_normalized.png"
    plt.savefig(norm_row_path, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Saved normalized confusion matrix to {norm_row_path}")
    
    # 3. Also save the original path for backward compatibility
    plt.figure(figsize=(max(10, len(labels)), max(8, len(labels) * 0.8)))
    sns.heatmap(confusion_norm_row, annot=True, fmt='.2f', cmap='Blues', 
                xticklabels=labels, yticklabels=labels,
                cbar_kws={'label': 'Proportion'}, vmin=0, vmax=1)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix (Normalized)')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Saved confusion matrix to {save_path}")
    
    # 4. Save confusion matrix data to text files
    # Save raw counts
    raw_txt_path = f"{base_path}_raw.txt"
    with open(raw_txt_path, 'w') as f:
        f.write("Confusion Matrix (Raw Counts)\n")
        f.write("=" * 80 + "\n\n")
        f.write("True\\Predicted\t" + "\t".join(labels) + "\n")
        f.write("-" * (15 * len(labels)) + "\n")
        for i, true_label in enumerate(labels):
            f.write(f"{true_label:15s}\t")
            f.write("\t".join(f"{int(confusion[i, j])}" for j in range(len(labels))))
            f.write("\n")
    logger.info(f"Saved raw confusion matrix data to {raw_txt_path}")
    
    # Save normalized version
    norm_txt_path = f"{base_path}_normalized.txt"
    with open(norm_txt_path, 'w') as f:
        f.write("Confusion Matrix (Normalized by True Class)\n")
        f.write("=" * 80 + "\n\n")
        f.write("True\\Predicted\t" + "\t".join(labels) + "\n")
        f.write("-" * (15 * len(labels)) + "\n")
        for i, true_label in enumerate(labels):
            f.write(f"{true_label:15s}\t")
            f.write("\t".join(f"{confusion_norm_row[i, j]:.4f}" for j in range(len(labels))))
            f.write("\n")
    logger.info(f"Saved normalized confusion matrix data to {norm_txt_path}")


# ================================================================================================
# PRECISION-RECALL CURVE FUNCTIONS
# ================================================================================================

def plot_pr_curves(predictor, dataset_dicts, num_classes, class_names, save_dir):
    """
    Compute and plot Precision-Recall curves for each class
    """
    logger.info("Computing Precision-Recall curves...")
    
    # Collect all predictions and ground truths per class
    all_scores = defaultdict(list)
    all_matched = defaultdict(list)
    all_gt_count = defaultdict(int)
    
    for idx, dataset_dict in enumerate(dataset_dicts):
        if idx % 100 == 0:
            logger.info(f"Processing image {idx}/{len(dataset_dicts)} for PR curves")
        
        # Get predictions
        img = cv2.imread(dataset_dict["file_name"])
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # Convert BGR to RGB
        outputs = predictor(img)
        instances = outputs["instances"].to("cpu")
        
        pred_boxes = instances.pred_boxes.tensor.numpy()
        pred_classes = instances.pred_classes.numpy()
        pred_scores = instances.scores.numpy()
        
        # Debug: Log predictions for first image
        if idx == 0 and len(pred_classes) > 0:
            logger.info(f"First image predictions:")
            for i in range(min(3, len(pred_classes))):
                logger.info(f"  Pred {i}: class={pred_classes[i]}, score={pred_scores[i]:.3f}, class_name={class_names[pred_classes[i]]}")
        
        # Get ground truth - use the correct field name
        # Detectron2 stores the contiguous class ID in "category_id" after remapping
        gt_boxes = []
        gt_classes = []
        for ann in dataset_dict["annotations"]:
            gt_boxes.append(ann["bbox"])
            gt_classes.append(ann["category_id"])
        gt_boxes = np.array(gt_boxes) if gt_boxes else np.array([]).reshape(0, 4)
        gt_classes = np.array(gt_classes, dtype=np.int32) if gt_classes else np.array([], dtype=np.int32)
        
        # Debug: Log ground truth for first image
        if idx == 0 and len(gt_classes) > 0:
            logger.info(f"First image ground truth:")
            for i in range(min(3, len(gt_classes))):
                logger.info(f"  GT {i}: class={gt_classes[i]}, class_name={class_names[gt_classes[i]]}")
        
        # Convert COCO format to [x1,y1,x2,y2]
        if len(gt_boxes) > 0:
            gt_boxes[:, 2] = gt_boxes[:, 0] + gt_boxes[:, 2]
            gt_boxes[:, 3] = gt_boxes[:, 1] + gt_boxes[:, 3]
        
        # Count ground truth per class
        for gt_class in gt_classes:
            all_gt_count[gt_class] += 1
        
        # Track matched GT per class
        matched_gt_per_class = defaultdict(set)
        
        # For each prediction, check if it matches GT
        for pred_box, pred_class, pred_score in zip(pred_boxes, pred_classes, pred_scores):
            best_iou = 0
            best_gt_idx = -1
            
            for gt_idx, (gt_box, gt_class) in enumerate(zip(gt_boxes, gt_classes)):
                if gt_class != pred_class:
                    continue
                if gt_idx in matched_gt_per_class[pred_class]:
                    continue
                
                iou = compute_iou(pred_box, gt_box)
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = gt_idx
            
            all_scores[pred_class].append(pred_score)
            
            if best_iou >= 0.5 and best_gt_idx >= 0:
                all_matched[pred_class].append(1)
                matched_gt_per_class[pred_class].add(best_gt_idx)
            else:
                all_matched[pred_class].append(0)
    
    # Compute PR curves for each class
    plt.figure(figsize=(10, 8))
    
    for class_id in range(num_classes):
        if class_id not in all_scores or len(all_scores[class_id]) == 0:
            continue
        
        scores = np.array(all_scores[class_id])
        matched = np.array(all_matched[class_id])
        gt_count = all_gt_count[class_id]
        
        # Sort by score descending
        sorted_indices = np.argsort(-scores)
        matched = matched[sorted_indices]
        
        # Compute precision and recall at each threshold
        tp_cumsum = np.cumsum(matched)
        fp_cumsum = np.cumsum(1 - matched)
        
        precisions = tp_cumsum / (tp_cumsum + fp_cumsum)
        recalls = tp_cumsum / gt_count if gt_count > 0 else tp_cumsum
        
        # Plot
        plt.plot(recalls, precisions, label=f'{class_names[class_id]}')
    
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curves')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True)
    plt.tight_layout()
    pr_curve_path = os.path.join(save_dir, 'PR_curve.png')
    plt.savefig(pr_curve_path, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Saved PR curves to {pr_curve_path}")
    
    # Also compute and return mAP for each class
    ap_per_class = {}
    for class_id in range(num_classes):
        if class_id not in all_scores or len(all_scores[class_id]) == 0:
            ap_per_class[class_names[class_id]] = 0.0
            continue
        
        scores = np.array(all_scores[class_id])
        matched = np.array(all_matched[class_id])
        gt_count = all_gt_count[class_id]
        
        # Sort by score descending
        sorted_indices = np.argsort(-scores)
        matched = matched[sorted_indices]
        
        # Compute precision and recall
        tp_cumsum = np.cumsum(matched)
        fp_cumsum = np.cumsum(1 - matched)
        
        precisions = tp_cumsum / (tp_cumsum + fp_cumsum)
        recalls = tp_cumsum / gt_count if gt_count > 0 else tp_cumsum
        
        # Compute AP using all-point interpolation (VOC2010+/COCO style)
        # Add sentinel values at the beginning and end
        mrec = np.concatenate(([0.], recalls, [1.]))
        mpre = np.concatenate(([0.], precisions, [0.]))
        
        # Compute the precision envelope (monotonically decreasing)
        for i in range(mpre.size - 1, 0, -1):
            mpre[i - 1] = np.maximum(mpre[i - 1], mpre[i])
        
        # Integrate area under curve (where recall changes)
        i = np.where(mrec[1:] != mrec[:-1])[0]
        ap = np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1])
        
        ap_per_class[class_names[class_id]] = ap
    
    return ap_per_class


def plot_precision_recall_bars(ap_per_class, save_dir):
    """
    Plot individual precision (AP) and recall bars for each class
    """
    logger.info("Plotting individual precision/recall bars...")
    
    class_names = list(ap_per_class.keys())
    ap_values = list(ap_per_class.values())
    
    # Sort by AP for better visualization
    sorted_indices = np.argsort(ap_values)[::-1]
    class_names_sorted = [class_names[i] for i in sorted_indices]
    ap_values_sorted = [ap_values[i] for i in sorted_indices]
    
    # Plot AP (Average Precision) per class
    plt.figure(figsize=(12, max(8, len(class_names) * 0.3)))
    bars = plt.barh(class_names_sorted, ap_values_sorted, color='steelblue')
    
    # Color code: green for high AP, yellow for medium, red for low
    for i, (bar, ap) in enumerate(zip(bars, ap_values_sorted)):
        if ap >= 0.7:
            bar.set_color('green')
        elif ap >= 0.4:
            bar.set_color('orange')
        else:
            bar.set_color('red')
    
    plt.xlabel('Average Precision (AP)')
    plt.ylabel('Class')
    plt.title('Per-Class Average Precision (AP@0.5)')
    plt.xlim(0, 1.0)
    plt.grid(axis='x', alpha=0.3)
    
    # Add value labels on bars
    for i, (name, ap) in enumerate(zip(class_names_sorted, ap_values_sorted)):
        plt.text(ap + 0.01, i, f'{ap:.3f}', va='center')
    
    plt.tight_layout()
    ap_bar_path = os.path.join(save_dir, 'AP_per_class.png')
    plt.savefig(ap_bar_path, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Saved AP per class to {ap_bar_path}")


def plot_map_summary(ap_per_class, save_dir):
    """
    Plot mAP summary with overall statistics
    """
    logger.info("Plotting mAP summary...")
    
    ap_values = list(ap_per_class.values())
    mAP = np.mean(ap_values)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Left: Overall mAP gauge
    ax1.text(0.5, 0.6, f'{mAP:.3f}', 
             ha='center', va='center', fontsize=72, fontweight='bold',
             color='green' if mAP >= 0.7 else 'orange' if mAP >= 0.4 else 'red')
    ax1.text(0.5, 0.35, 'mAP@0.5', ha='center', va='center', fontsize=24)
    ax1.text(0.5, 0.25, f'({len(ap_per_class)} classes)', ha='center', va='center', fontsize=16, style='italic')
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)
    ax1.axis('off')
    
    # Right: Distribution histogram
    ax2.hist(ap_values, bins=20, range=(0, 1), color='steelblue', edgecolor='black', alpha=0.7)
    ax2.axvline(mAP, color='red', linestyle='--', linewidth=2, label=f'mAP = {mAP:.3f}')
    ax2.set_xlabel('Average Precision (AP)')
    ax2.set_ylabel('Number of Classes')
    ax2.set_title('Distribution of Per-Class AP')
    ax2.legend()
    ax2.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    map_summary_path = os.path.join(save_dir, 'mAP_summary.png')
    plt.savefig(map_summary_path, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Saved mAP summary to {map_summary_path}")
    
    # Also save mAP to text file
    map_txt_path = os.path.join(save_dir, 'mAP_results.txt')
    with open(map_txt_path, 'w') as f:
        f.write(f"Mean Average Precision (mAP@0.5): {mAP:.4f}\n\n")
        f.write("Per-Class Average Precision:\n")
        f.write("-" * 50 + "\n")
        for class_name, ap in sorted(ap_per_class.items(), key=lambda x: x[1], reverse=True):
            f.write(f"{class_name:30s}: {ap:.4f}\n")
    logger.info(f"Saved mAP results to {map_txt_path}")


# ================================================================================================
# CONFIDENCE CURVE FUNCTIONS
# ================================================================================================

def plot_precision_recall_confidence_curves(predictor, dataset_dicts, num_classes, class_names, save_dir):
    """
    Compute and plot Precision, Recall, and F1 score vs confidence threshold
    Generates: F1_curve.png, P_curve.png, R_curve.png (matching YOLO output)
    """
    logger.info("Computing Precision/Recall/F1 curves vs confidence...")
    
    # Collect all predictions
    all_predictions = []
    
    for idx, dataset_dict in enumerate(dataset_dicts):
        if idx % 100 == 0:
            logger.info(f"Processing image {idx}/{len(dataset_dicts)} for P/R/F1 curves")
        
        img = cv2.imread(dataset_dict["file_name"])
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        outputs = predictor(img)
        instances = outputs["instances"].to("cpu")
        
        pred_boxes = instances.pred_boxes.tensor.numpy()
        pred_classes = instances.pred_classes.numpy()
        pred_scores = instances.scores.numpy()
        
        gt_boxes = np.array([ann["bbox"] for ann in dataset_dict["annotations"]])
        gt_classes = np.array([ann["category_id"] for ann in dataset_dict["annotations"]])
        
        if len(gt_boxes) > 0:
            gt_boxes[:, 2] = gt_boxes[:, 0] + gt_boxes[:, 2]
            gt_boxes[:, 3] = gt_boxes[:, 1] + gt_boxes[:, 3]
        
        all_predictions.append({
            'pred_boxes': pred_boxes,
            'pred_classes': pred_classes,
            'pred_scores': pred_scores,
            'gt_boxes': gt_boxes,
            'gt_classes': gt_classes
        })
    
    # Test different confidence thresholds
    thresholds = np.linspace(0.0, 1.0, 101)
    precision_scores = []
    recall_scores = []
    f1_scores = []
    
    for conf_thresh in thresholds:
        tp = 0
        fp = 0
        fn = 0
        
        for pred_data in all_predictions:
            # Filter predictions by confidence
            mask = pred_data['pred_scores'] >= conf_thresh
            pred_boxes = pred_data['pred_boxes'][mask]
            pred_classes = pred_data['pred_classes'][mask]
            
            gt_boxes = pred_data['gt_boxes']
            gt_classes = pred_data['gt_classes']
            
            matched_gt = set()
            
            for pred_box, pred_class in zip(pred_boxes, pred_classes):
                best_iou = 0
                best_gt_idx = -1
                
                for gt_idx, (gt_box, gt_class) in enumerate(zip(gt_boxes, gt_classes)):
                    if gt_class != pred_class or gt_idx in matched_gt:
                        continue
                    
                    iou = compute_iou(pred_box, gt_box)
                    if iou > best_iou:
                        best_iou = iou
                        best_gt_idx = gt_idx
                
                if best_iou >= 0.5 and best_gt_idx >= 0:
                    tp += 1
                    matched_gt.add(best_gt_idx)
                else:
                    fp += 1
            
            fn += len(gt_boxes) - len(matched_gt)
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        precision_scores.append(precision)
        recall_scores.append(recall)
        f1_scores.append(f1)
    
    # 1. Plot F1 curve
    plt.figure(figsize=(10, 6))
    plt.plot(thresholds, f1_scores, linewidth=2, color='blue')
    plt.xlabel('Confidence')
    plt.ylabel('F1')
    plt.title('F1-Confidence Curve')
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.grid(True, alpha=0.3)
    
    best_f1 = max(f1_scores)
    best_f1_thresh = thresholds[f1_scores.index(best_f1)]
    plt.axvline(x=best_f1_thresh, color='red', linestyle='--', linewidth=1)
    plt.text(best_f1_thresh, best_f1, f' {best_f1:.3f} at {best_f1_thresh:.3f}', 
             verticalalignment='bottom')
    
    plt.tight_layout()
    f1_curve_path = os.path.join(save_dir, 'F1_curve.png')
    plt.savefig(f1_curve_path, dpi=250)
    plt.close()
    logger.info(f"Saved F1 curve to {f1_curve_path}")
    
    # 2. Plot Precision curve
    plt.figure(figsize=(10, 6))
    plt.plot(thresholds, precision_scores, linewidth=2, color='blue')
    plt.xlabel('Confidence')
    plt.ylabel('Precision')
    plt.title('Precision-Confidence Curve')
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    p_curve_path = os.path.join(save_dir, 'P_curve.png')
    plt.savefig(p_curve_path, dpi=250)
    plt.close()
    logger.info(f"Saved Precision curve to {p_curve_path}")
    
    # 3. Plot Recall curve
    plt.figure(figsize=(10, 6))
    plt.plot(thresholds, recall_scores, linewidth=2, color='blue')
    plt.xlabel('Confidence')
    plt.ylabel('Recall')
    plt.title('Recall-Confidence Curve')
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    r_curve_path = os.path.join(save_dir, 'R_curve.png')
    plt.savefig(r_curve_path, dpi=250)
    plt.close()
    logger.info(f"Saved Recall curve to {r_curve_path}")
    
    logger.info(f"Best F1 score: {best_f1:.4f} at confidence threshold: {best_f1_thresh:.3f}")


# ================================================================================================
# MAIN EVALUATION FUNCTION
# ================================================================================================

def generate_yolo_style_metrics(cfg, output_dir, dataset_root):
    """
    Generate YOLO-style visualizations: confusion matrix, PR curves, F1 curve
    
    Args:
        cfg: Detectron2 config
        output_dir: Output directory for saving metrics
        dataset_root: Root directory of the COCO dataset
    """
    logger.info("")
    logger.info("=" * 80)
    logger.info("Generating YOLO-style evaluation metrics...")
    logger.info("=" * 80)
    
    # Update config to use trained model instead of pretrained COCO weights
    model_final = os.path.join(output_dir, "model_final.pth")
    if os.path.exists(model_final):
        cfg.MODEL.WEIGHTS = model_final
        logger.info(f"Using trained model: {model_final}")
    else:
        logger.warning(f"model_final.pth not found at {model_final}, using current weights")
    
    # Create predictor
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.001  # COCO standard: very low threshold for detection
    predictor = DefaultPredictor(cfg)
    
    # Get validation dataset
    val_dataset = DatasetCatalog.get("birds_val")
    metadata = MetadataCatalog.get("birds_val")
    class_names = metadata.thing_classes
    num_classes = len(class_names)
    
    logger.info(f"Evaluating on {len(val_dataset)} validation images")
    logger.info(f"Classes: {class_names}")
    
    # Debug: Check a sample image to verify class alignment
    if len(val_dataset) > 0 and len(val_dataset[0].get("annotations", [])) > 0:
        sample_anns = val_dataset[0]["annotations"]
        logger.info(f"Sample image has {len(sample_anns)} annotations")
        for i, ann in enumerate(sample_anns[:3]):  # Show first 3
            cat_id = ann["category_id"]
            logger.info(f"  Annotation {i}: category_id={cat_id}, class_name={class_names[cat_id] if cat_id < len(class_names) else 'OUT_OF_RANGE'}")
    
    # Create metrics directory
    metrics_dir = os.path.join(output_dir, "metrics")
    os.makedirs(metrics_dir, exist_ok=True)
    
    # 1. Confusion Matrix
    logger.info("Step 1/5: Computing confusion matrix...")
    confusion = compute_confusion_matrix(predictor, val_dataset, num_classes, class_names)
    confusion_matrix_path = os.path.join(metrics_dir, 'confusion_matrix.png')
    plot_confusion_matrix(confusion, class_names, confusion_matrix_path)
    
    # 2. Precision-Recall Curves (also returns AP per class)
    logger.info("Step 2/5: Computing precision-recall curves...")
    ap_per_class = plot_pr_curves(predictor, val_dataset, num_classes, class_names, metrics_dir)
    
    # 3. Individual AP bars
    logger.info("Step 3/5: Plotting per-class AP bars...")
    plot_precision_recall_bars(ap_per_class, metrics_dir)
    
    # 4. mAP summary
    logger.info("Step 4/5: Plotting mAP summary...")
    plot_map_summary(ap_per_class, metrics_dir)
    
    # 5. Precision/Recall/F1 Curves
    logger.info("Step 5/5: Computing Precision/Recall/F1 curves...")
    plot_precision_recall_confidence_curves(predictor, val_dataset, num_classes, class_names, metrics_dir)
    
    logger.info("=" * 80)
    logger.info(f"All metrics saved to: {metrics_dir}")
    logger.info("=" * 80)
    logger.info("")


# ================================================================================================
# STANDALONE PLOTTING FUNCTIONS (for plots.py script)
# ================================================================================================

def setup_predictor_from_checkpoint(checkpoint_path=None, num_classes=None, img_size_min=800, img_size_max=1333, output_dir="./runs/faster_rcnn_birds"):
    """
    Setup predictor from a trained checkpoint
    
    Args:
        checkpoint_path: Path to checkpoint file. If None, uses latest from OUTPUT_DIR
        num_classes: Number of classes. If None, gets from dataset
    
    Returns:
        predictor: Detectron2 predictor
        cfg: Configuration
    """
    logger.info("Setting up predictor from checkpoint...")
    
    # Setup config
    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file("COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml"))
    
    # Model configuration
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = num_classes
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.001  # COCO standard: very low threshold for detection
    
    # Image size
    cfg.INPUT.MIN_SIZE_TEST = img_size_min
    cfg.INPUT.MAX_SIZE_TEST = img_size_max
    
    # Find checkpoint if not specified
    if checkpoint_path is None:
        # Look for model_final.pth or latest checkpoint
        final_model = os.path.join(output_dir, "model_final.pth")
        last_checkpoint_file = os.path.join(output_dir, "last_checkpoint")
        
        if os.path.exists(final_model):
            checkpoint_path = final_model
            logger.info(f"Using final model: {checkpoint_path}")
        elif os.path.exists(last_checkpoint_file):
            with open(last_checkpoint_file, 'r') as f:
                checkpoint_path = f.read().strip()
            logger.info(f"Using last checkpoint: {checkpoint_path}")
        else:
            logger.warning("No checkpoint found! Using pretrained COCO weights for testing.")
            checkpoint_path = model_zoo.get_checkpoint_url("COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml")
    
    cfg.MODEL.WEIGHTS = checkpoint_path
    cfg.MODEL.DEVICE = "cuda:0"  # Use GPU if available
    
    # Create predictor
    predictor = DefaultPredictor(cfg)
    
    logger.info(f"Predictor created successfully with checkpoint: {checkpoint_path}")
    return predictor, cfg


def compute_confusion_matrix_from_cache(all_predictions, num_classes, conf_threshold=0.05):
    """Compute confusion matrix from cached predictions"""
    logger.info("Computing confusion matrix from cached predictions...")
    
    # Initialize confusion matrix (add 1 for background)
    confusion = np.zeros((num_classes + 1, num_classes + 1), dtype=np.int64)
    
    for pred_data in all_predictions:
        # Filter predictions by confidence
        mask = pred_data['pred_scores'] >= conf_threshold
        pred_boxes = pred_data['pred_boxes'][mask]
        pred_classes = pred_data['pred_classes'][mask]
        
        gt_boxes = pred_data['gt_boxes']
        gt_classes = pred_data['gt_classes']
        
        # Track which GT boxes have been matched
        matched_gt = set()
        
        # Match predictions to ground truth
        for pred_box, pred_class in zip(pred_boxes, pred_classes):
            best_iou = 0
            best_gt_idx = -1
            best_gt_class = -1
            
            for gt_idx, (gt_box, gt_class) in enumerate(zip(gt_boxes, gt_classes)):
                if gt_idx in matched_gt:
                    continue
                
                iou = compute_iou(pred_box, gt_box)
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = gt_idx
                    best_gt_class = gt_class
            
            if best_iou >= 0.5:
                # Correct detection or misclassification
                confusion[int(best_gt_class), int(pred_class)] += 1
                matched_gt.add(best_gt_idx)
            else:
                # False positive (background classified as object)
                confusion[num_classes, int(pred_class)] += 1
        
        # Unmatched GT boxes are false negatives (object classified as background)
        for gt_idx, gt_class in enumerate(gt_classes):
            if gt_idx not in matched_gt:
                confusion[int(gt_class), num_classes] += 1
    
    return confusion


def compute_pr_curves_from_cache(all_predictions, num_classes, class_names, save_dir, conf_threshold=0.001):
    """Compute and plot Precision-Recall curves from cached predictions
    
    Args:
        conf_threshold: Minimum confidence threshold (default 0.001 matches COCO evaluation)
    """
    logger.info(f"Computing Precision-Recall curves from cached predictions (conf_threshold={conf_threshold})...")
    
    # Collect all predictions and ground truths per class
    all_scores = defaultdict(list)
    all_matched = defaultdict(list)
    all_gt_count = defaultdict(int)
    
    for pred_data in all_predictions:
        pred_boxes = pred_data['pred_boxes']
        pred_classes = pred_data['pred_classes']
        pred_scores = pred_data['pred_scores']
        gt_boxes = pred_data['gt_boxes']
        gt_classes = pred_data['gt_classes']
        
        # Count ground truth per class
        for gt_class in gt_classes:
            all_gt_count[gt_class] += 1
        
        # Track matched GT per class
        matched_gt_per_class = defaultdict(set)
        
        # For each prediction, check if it matches GT
        for pred_box, pred_class, pred_score in zip(pred_boxes, pred_classes, pred_scores):
            # Filter by confidence threshold (COCO standard)
            if pred_score < conf_threshold:
                continue
            
            best_iou = 0
            best_gt_idx = -1
            
            for gt_idx, (gt_box, gt_class) in enumerate(zip(gt_boxes, gt_classes)):
                if gt_class != pred_class:
                    continue
                if gt_idx in matched_gt_per_class[pred_class]:
                    continue
                
                iou = compute_iou(pred_box, gt_box)
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = gt_idx
            
            all_scores[pred_class].append(pred_score)
            
            if best_iou >= 0.5 and best_gt_idx >= 0:
                all_matched[pred_class].append(1)
                matched_gt_per_class[pred_class].add(best_gt_idx)
            else:
                all_matched[pred_class].append(0)
    
    # Compute PR curves for each class
    plt.figure(figsize=(10, 8))
    ap_per_class = {}
    
    for class_id in range(num_classes):
        if class_id not in all_scores or len(all_scores[class_id]) == 0:
            ap_per_class[class_names[class_id]] = 0.0
            continue
        
        scores = np.array(all_scores[class_id])
        matched = np.array(all_matched[class_id])
        gt_count = all_gt_count[class_id]
        
        # Sort by score descending
        sorted_indices = np.argsort(-scores)
        matched = matched[sorted_indices]
        
        # Compute precision and recall at each threshold
        tp_cumsum = np.cumsum(matched)
        fp_cumsum = np.cumsum(1 - matched)
        
        precisions = tp_cumsum / (tp_cumsum + fp_cumsum)
        recalls = tp_cumsum / gt_count if gt_count > 0 else tp_cumsum
        
        # Compute AP using all-point interpolation (VOC2010+/COCO style)
        # Add sentinel values at the beginning and end
        mrec = np.concatenate(([0.], recalls, [1.]))
        mpre = np.concatenate(([0.], precisions, [0.]))
        
        # Compute the precision envelope (monotonically decreasing)
        for i in range(mpre.size - 1, 0, -1):
            mpre[i - 1] = np.maximum(mpre[i - 1], mpre[i])
        
        # Integrate area under curve (where recall changes)
        i = np.where(mrec[1:] != mrec[:-1])[0]
        ap = np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1])
        
        ap_per_class[class_names[class_id]] = ap
        
        # Plot
        plt.plot(recalls, precisions, label=f'{class_names[class_id]}')
    
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curves')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True)
    plt.tight_layout()
    pr_curve_path = os.path.join(save_dir, 'PR_curve.png')
    plt.savefig(pr_curve_path, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Saved PR curves to {pr_curve_path}")
    
    # Save PR curve data to text file
    pr_data_path = os.path.join(save_dir, 'PR_curve_data.txt')
    with open(pr_data_path, 'w') as f:
        f.write("Per-Class Precision-Recall Curve Data\n")
        f.write("=" * 80 + "\n\n")
        
        for class_id in range(num_classes):
            if class_id not in all_scores or len(all_scores[class_id]) == 0:
                f.write(f"Class: {class_names[class_id]}\n")
                f.write(f"AP: 0.0000\n")
                f.write(f"No detections\n\n")
                continue
            
            scores = np.array(all_scores[class_id])
            matched = np.array(all_matched[class_id])
            gt_count = all_gt_count[class_id]
            
            sorted_indices = np.argsort(-scores)
            matched = matched[sorted_indices]
            
            tp_cumsum = np.cumsum(matched)
            fp_cumsum = np.cumsum(1 - matched)
            
            precisions = tp_cumsum / (tp_cumsum + fp_cumsum)
            recalls = tp_cumsum / gt_count if gt_count > 0 else tp_cumsum
            
            f.write(f"Class: {class_names[class_id]}\n")
            f.write(f"AP: {ap_per_class[class_names[class_id]]:.4f}\n")
            f.write(f"GT Count: {gt_count}\n")
            f.write(f"Detections: {len(scores)}\n")
            f.write("Recall\tPrecision\n")
            
            # Sample every 10th point to keep file size reasonable
            step = max(1, len(recalls) // 100)
            for r, p in zip(recalls[::step], precisions[::step]):
                f.write(f"{r:.4f}\t{p:.4f}\n")
            f.write("\n")
    
    logger.info(f"Saved PR curve data to {pr_data_path}")
    
    return ap_per_class


def compute_prf_curves_from_cache(all_predictions, num_classes, class_names, save_dir):
    """Compute and plot Precision, Recall, and F1 curves from cached predictions"""
    logger.info("Computing Precision/Recall/F1 curves from cached predictions...")
    
    # Test different confidence thresholds
    thresholds = np.linspace(0.0, 1.0, 101)
    precision_scores = []
    recall_scores = []
    f1_scores = []
    
    for conf_thresh in thresholds:
        tp = 0
        fp = 0
        fn = 0
        
        for pred_data in all_predictions:
            # Filter predictions by confidence
            mask = pred_data['pred_scores'] >= conf_thresh
            pred_boxes = pred_data['pred_boxes'][mask]
            pred_classes = pred_data['pred_classes'][mask]
            
            gt_boxes = pred_data['gt_boxes']
            gt_classes = pred_data['gt_classes']
            
            matched_gt = set()
            
            for pred_box, pred_class in zip(pred_boxes, pred_classes):
                best_iou = 0
                best_gt_idx = -1
                
                for gt_idx, (gt_box, gt_class) in enumerate(zip(gt_boxes, gt_classes)):
                    if gt_class != pred_class or gt_idx in matched_gt:
                        continue
                    
                    iou = compute_iou(pred_box, gt_box)
                    if iou > best_iou:
                        best_iou = iou
                        best_gt_idx = gt_idx
                
                if best_iou >= 0.5 and best_gt_idx >= 0:
                    tp += 1
                    matched_gt.add(best_gt_idx)
                else:
                    fp += 1
            
            fn += len(gt_boxes) - len(matched_gt)
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        precision_scores.append(precision)
        recall_scores.append(recall)
        f1_scores.append(f1)
    
    # 1. Plot F1 curve
    plt.figure(figsize=(10, 6))
    plt.plot(thresholds, f1_scores, linewidth=2, color='blue')
    plt.xlabel('Confidence')
    plt.ylabel('F1')
    plt.title('F1-Confidence Curve')
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.grid(True, alpha=0.3)
    
    best_f1 = max(f1_scores) if f1_scores else 0
    best_f1_thresh = thresholds[f1_scores.index(best_f1)] if f1_scores else 0
    plt.axvline(x=best_f1_thresh, color='red', linestyle='--', linewidth=1)
    plt.text(best_f1_thresh, best_f1, f' {best_f1:.3f} at {best_f1_thresh:.3f}', 
             verticalalignment='bottom')
    
    plt.tight_layout()
    f1_curve_path = os.path.join(save_dir, 'F1_curve.png')
    plt.savefig(f1_curve_path, dpi=250)
    plt.close()
    logger.info(f"Saved F1 curve to {f1_curve_path}")
    
    # 2. Plot Precision curve
    plt.figure(figsize=(10, 6))
    plt.plot(thresholds, precision_scores, linewidth=2, color='blue')
    plt.xlabel('Confidence')
    plt.ylabel('Precision')
    plt.title('Precision-Confidence Curve')
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    p_curve_path = os.path.join(save_dir, 'P_curve.png')
    plt.savefig(p_curve_path, dpi=250)
    plt.close()
    logger.info(f"Saved Precision curve to {p_curve_path}")
    
    # 3. Plot Recall curve
    plt.figure(figsize=(10, 6))
    plt.plot(thresholds, recall_scores, linewidth=2, color='blue')
    plt.xlabel('Confidence')
    plt.ylabel('Recall')
    plt.title('Recall-Confidence Curve')
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    r_curve_path = os.path.join(save_dir, 'R_curve.png')
    plt.savefig(r_curve_path, dpi=250)
    plt.close()
    logger.info(f"Saved Recall curve to {r_curve_path}")
    
    # Save P/R/F1 curve data to text file
    prf_data_path = os.path.join(save_dir, 'PRF_curves_data.txt')
    with open(prf_data_path, 'w') as f:
        f.write("Precision/Recall/F1 vs Confidence Threshold\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Best F1 Score: {best_f1:.4f} at confidence threshold: {best_f1_thresh:.3f}\n\n")
        f.write("Confidence\tPrecision\tRecall\t\tF1\n")
        f.write("-" * 60 + "\n")
        
        for thresh, prec, rec, f1 in zip(thresholds, precision_scores, recall_scores, f1_scores):
            f.write(f"{thresh:.3f}\t\t{prec:.4f}\t\t{rec:.4f}\t\t{f1:.4f}\n")
    
    logger.info(f"Saved P/R/F1 curve data to {prf_data_path}")
    
    logger.info(f"Best F1 score: {best_f1:.4f} at confidence threshold: {best_f1_thresh:.3f}")


def generate_all_plots(checkpoint_path=None, output_dir_plots=None, sample_size=None, 
                       dataset_root="D:/workspace/bird_detection/data/dataset_COCO",
                       model_output_dir="./runs/faster_rcnn_birds",
                       img_size_min=800, img_size_max=1333):
    """
    Generate all YOLO-style plots
    
    Args:
        checkpoint_path: Path to model checkpoint (optional)
        output_dir_plots: Where to save plots (default: model_output_dir/test_plots)
        sample_size: Number of images to use for testing (None = use all)
        dataset_root: Root directory of COCO dataset
        model_output_dir: Directory where model was trained
        img_size_min: Minimum image size for testing
        img_size_max: Maximum image size for testing
    """
    logger.info("=" * 80)
    logger.info("Generating plots for Faster R-CNN")
    logger.info("=" * 80)
    
    # Register dataset
    num_classes, categories = register_custom_dataset(dataset_root)
    
    # Setup output directory
    if output_dir_plots is None:
        output_dir_plots = os.path.join(model_output_dir, "test_plots")
    os.makedirs(output_dir_plots, exist_ok=True)
    
    logger.info(f"Output directory: {output_dir_plots}")
    logger.info(f"Number of classes: {num_classes}")
    logger.info(f"Classes: {categories}")
    
    # Setup predictor
    predictor, cfg = setup_predictor_from_checkpoint(checkpoint_path, num_classes, img_size_min, img_size_max, model_output_dir)
    
    # Get validation dataset
    val_dataset = DatasetCatalog.get("birds_val")
    metadata = MetadataCatalog.get("birds_val")
    class_names = metadata.thing_classes
    
    # Use sample if specified
    if sample_size is not None and sample_size < len(val_dataset):
        logger.info(f"Using sample of {sample_size} images for faster testing")
        import random
        val_dataset = random.sample(val_dataset, sample_size)
    
    logger.info(f"Evaluating on {len(val_dataset)} validation images")
    logger.info("")
    
    # ============================================================================
    # STEP 1: Run inference ONCE and cache all predictions
    # ============================================================================
    logger.info("=" * 80)
    logger.info("Running inference on validation set (this will take a while)...")
    logger.info("=" * 80)
    
    all_predictions = []
    for idx, dataset_dict in enumerate(val_dataset):
        if idx % 100 == 0:
            logger.info(f"Processing image {idx}/{len(val_dataset)}")
        
        # Get predictions
        img = cv2.imread(dataset_dict["file_name"])
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        outputs = predictor(img)
        instances = outputs["instances"].to("cpu")
        
        pred_boxes = instances.pred_boxes.tensor.numpy()
        pred_classes = instances.pred_classes.numpy()
        pred_scores = instances.scores.numpy()
        
        # Get ground truth
        gt_boxes = np.array([ann["bbox"] for ann in dataset_dict["annotations"]])
        gt_classes = np.array([ann["category_id"] for ann in dataset_dict["annotations"]])
        
        # Convert COCO format [x,y,w,h] to [x1,y1,x2,y2]
        if len(gt_boxes) > 0:
            gt_boxes[:, 2] = gt_boxes[:, 0] + gt_boxes[:, 2]
            gt_boxes[:, 3] = gt_boxes[:, 1] + gt_boxes[:, 3]
        
        all_predictions.append({
            'pred_boxes': pred_boxes,
            'pred_classes': pred_classes,
            'pred_scores': pred_scores,
            'gt_boxes': gt_boxes,
            'gt_classes': gt_classes
        })
    
    logger.info(f"Inference complete! Collected predictions for {len(all_predictions)} images")
    logger.info("")
    
    # ============================================================================
    # STEP 2: Compute all metrics from cached predictions
    # ============================================================================
    
    # 2.1. Confusion Matrix
    logger.info("=" * 80)
    logger.info("Step 1/5: Computing confusion matrix from cached predictions...")
    logger.info("=" * 80)
    confusion = compute_confusion_matrix_from_cache(all_predictions, num_classes, conf_threshold=0.05)
    confusion_matrix_path = os.path.join(output_dir_plots, 'confusion_matrix.png')
    plot_confusion_matrix(confusion, class_names, confusion_matrix_path)
    logger.info("")
    
    # 2.2. Precision-Recall Curves (also returns AP per class)
    logger.info("=" * 80)
    logger.info("Step 2/5: Computing precision-recall curves from cached predictions...")
    logger.info("=" * 80)
    # Use COCO standard confidence threshold of 0.001
    ap_per_class = compute_pr_curves_from_cache(all_predictions, num_classes, class_names, output_dir_plots, conf_threshold=0.001)
    logger.info("")
    
    # 2.3. Individual AP bars
    logger.info("=" * 80)
    logger.info("Step 3/5: Plotting per-class AP bars...")
    logger.info("=" * 80)
    plot_precision_recall_bars(ap_per_class, output_dir_plots)
    logger.info("")
    
    # 2.4. mAP summary
    logger.info("=" * 80)
    logger.info("Step 4/5: Plotting mAP summary...")
    logger.info("=" * 80)
    plot_map_summary(ap_per_class, output_dir_plots)
    logger.info("")
    
    # 2.5. Precision/Recall/F1 Curves
    logger.info("=" * 80)
    logger.info("Step 5/5: Computing Precision/Recall/F1 curves from cached predictions...")
    logger.info("=" * 80)
    compute_prf_curves_from_cache(all_predictions, num_classes, class_names, output_dir_plots)
    logger.info("")
    
    logger.info("=" * 80)
    logger.info("All plots generated successfully!")
    logger.info(f"Saved to: {output_dir_plots}")
    logger.info("=" * 80)


def main():
    """Main function with command line options"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Generate plots for Faster R-CNN model")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to model checkpoint (default: auto-detect from model output dir)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output directory for plots (default: model_output_dir/test_plots)"
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=None,
        help="Use only N random images for faster testing (default: use all)"
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Quick test mode: use only 100 random images"
    )
    parser.add_argument(
        "--dataset-root",
        type=str,
        default="D:/workspace/bird_detection/data/dataset_COCO",
        help="Root directory of COCO dataset"
    )
    parser.add_argument(
        "--model-output-dir",
        type=str,
        default="./runs/faster_rcnn_birds",
        help="Directory where model was trained"
    )
    
    args = parser.parse_args()
    
    # Set sample size for quick mode
    sample_size = args.sample
    if args.quick and sample_size is None:
        sample_size = 100
        logger.info("Quick mode: Using 100 random images")
    
    # Generate plots
    try:
        generate_all_plots(
            checkpoint_path=args.checkpoint,
            output_dir_plots=args.output,
            sample_size=sample_size,
            dataset_root=args.dataset_root,
            model_output_dir=args.model_output_dir
        )
    except Exception as e:
        logger.error(f"Failed to generate plots: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
