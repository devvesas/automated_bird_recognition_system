"""
Script to parse combined_metrics.txt and generate 5 PNG images showing metrics tables.
"""

import matplotlib.pyplot as plt
import numpy as np
import os

def parse_metrics_file(filepath):
    """Parse combined_metrics.txt and return structured data."""
    with open(filepath, 'r') as f:
        content = f.read()
    
    lines = content.strip().split('\n')
    
    # Case descriptions
    case_descriptions = {
        1: "Original weights → Original test set",
        2: "Fine-tuned weights → Fine-tune (feeder) test set",
        3: "Original weights → Fine-tune (feeder) test set",
        4: "Fine-tuned weights → Original test set"
    }
    
    models = ['YOLOv7', 'Faster R-CNN', 'Deformable DETR']
    
    # Initialize data structure
    data = {case: {'AP': {}, 'AP50': {}, 'AP75': {}} for case in range(1, 5)}
    
    # Parse AP (mAP@[0.50:0.95])
    ap_start = None
    ap50_start = None
    ap75_start = None
    
    for i, line in enumerate(lines):
        if 'Metrics: AP = mAP@[0.50:0.95]' in line:
            ap_start = i + 1
        elif 'Unified AP50 Comparison' in line:
            ap50_start = i + 1
        elif 'Unified AP75 Comparison' in line:
            ap75_start = i + 1
    
    # Parse AP values
    for i in range(ap_start + 1, ap50_start - 1):
        parts = lines[i].split('\t')
        if len(parts) >= 4:
            case = int(parts[0])
            data[case]['AP']['YOLOv7'] = float(parts[1])
            data[case]['AP']['Faster R-CNN'] = float(parts[2])
            data[case]['AP']['Deformable DETR'] = float(parts[3])
    
    # Parse AP50 values
    for i in range(ap50_start + 1, ap75_start - 1):
        parts = lines[i].split('\t')
        if len(parts) >= 4:
            case = int(parts[0])
            data[case]['AP50']['YOLOv7'] = float(parts[1])
            data[case]['AP50']['Faster R-CNN'] = float(parts[2])
            data[case]['AP50']['Deformable DETR'] = float(parts[3])
    
    # Parse AP75 values
    for i in range(ap75_start + 1, len(lines)):
        parts = lines[i].split('\t')
        if len(parts) >= 4:
            case = int(parts[0])
            data[case]['AP75']['YOLOv7'] = float(parts[1])
            data[case]['AP75']['Faster R-CNN'] = float(parts[2])
            data[case]['AP75']['Deformable DETR'] = float(parts[3])
    
    return data, case_descriptions, models


def create_case_table_image(case_num, data, case_descriptions, models, output_dir):
    """Create a bar chart table for a single case."""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    metrics = ['AP', 'AP50', 'AP75']
    x = np.arange(len(models))
    width = 0.25
    
    # Colors for each metric
    colors = ['#2ecc71', '#3498db', '#e74c3c']
    
    # Create bars for each metric
    for i, metric in enumerate(metrics):
        values = [data[case_num][metric][model] for model in models]
        bars = ax.bar(x + (i - 1) * width, values, width, label=metric, color=colors[i])
        
        # Add value labels on bars
        for bar, val in zip(bars, values):
            ax.annotate(f'{val:.3f}',
                       xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                       xytext=(0, 3),
                       textcoords="offset points",
                       ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title(f'Case {case_num}: {case_descriptions[case_num]}', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=11)
    ax.legend(loc='upper right', fontsize=10)
    ax.set_ylim(0, 1.1)
    ax.grid(axis='y', alpha=0.3)
    
    # Add a table below the chart
    table_data = [[f'{data[case_num][metric][model]:.3f}' for metric in metrics] for model in models]
    table = ax.table(cellText=table_data,
                     rowLabels=models,
                     colLabels=metrics,
                     cellLoc='center',
                     loc='bottom',
                     bbox=[0.0, -0.35, 1.0, 0.25])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.5)
    
    plt.subplots_adjust(bottom=0.25)
    plt.tight_layout()
    
    output_path = os.path.join(output_dir, f'case_{case_num}_metrics.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f'Saved: {output_path}')


def create_combined_image(data, case_descriptions, models, output_dir):
    """Create a combined image showing all cases."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.flatten()
    
    metrics = ['AP', 'AP50', 'AP75']
    colors = ['#2ecc71', '#3498db', '#e74c3c']
    
    for case_num, ax in zip(range(1, 5), axes):
        x = np.arange(len(models))
        width = 0.25
        
        for i, metric in enumerate(metrics):
            values = [data[case_num][metric][model] for model in models]
            bars = ax.bar(x + (i - 1) * width, values, width, label=metric, color=colors[i])
            
            # Add value labels
            for bar, val in zip(bars, values):
                ax.annotate(f'{val:.3f}',
                           xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                           xytext=(0, 2),
                           textcoords="offset points",
                           ha='center', va='bottom', fontsize=8, fontweight='bold')
        
        ax.set_ylabel('Score', fontsize=10)
        ax.set_title(f'Case {case_num}: {case_descriptions[case_num]}', fontsize=11, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(models, fontsize=9)
        ax.set_ylim(0, 1.15)
        ax.grid(axis='y', alpha=0.3)
        
        if case_num == 1:
            ax.legend(loc='upper right', fontsize=9)
    
    plt.suptitle('Model Performance Comparison Across All Cases', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    output_path = os.path.join(output_dir, 'all_cases_combined.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f'Saved: {output_path}')


def main():
    # Paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    metrics_file = os.path.join(script_dir, 'combined_metrics.txt')
    output_dir = script_dir
    
    # Parse the metrics file
    data, case_descriptions, models = parse_metrics_file(metrics_file)
    
    print("Parsed data:")
    for case in range(1, 5):
        print(f"\nCase {case}:")
        for metric in ['AP', 'AP50', 'AP75']:
            print(f"  {metric}: {data[case][metric]}")
    
    print("\nGenerating images...")
    
    # Generate individual case images (Cases 1-4)
    for case_num in range(1, 5):
        create_case_table_image(case_num, data, case_descriptions, models, output_dir)
    
    # Generate combined image
    create_combined_image(data, case_descriptions, models, output_dir)
    
    print("\nDone! Generated 5 PNG images.")


if __name__ == '__main__':
    main()
