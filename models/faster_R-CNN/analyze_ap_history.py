"""
Utility script to analyze per-class AP history recorded during training

Usage:
    python analyze_ap_history.py [--plot] [--top-n N]
"""

import os
import csv
import argparse
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def read_ap_history(csv_path):
    """Read AP history from CSV file"""
    iterations = []
    timestamps = []
    metrics = {}
    
    with open(csv_path, 'r') as f:
        reader = csv.DictReader(f)
        headers = reader.fieldnames
        
        # Initialize metric lists
        for header in headers:
            if header not in ['iteration', 'timestamp']:
                metrics[header] = []
        
        # Read data
        for row in reader:
            iterations.append(int(row['iteration']))
            timestamps.append(row['timestamp'])
            
            for header in headers:
                if header not in ['iteration', 'timestamp']:
                    try:
                        value = float(row[header])
                        metrics[header].append(value)
                    except (ValueError, KeyError):
                        metrics[header].append(-1.0)
    
    return iterations, timestamps, metrics, headers


def print_summary(iterations, metrics, headers):
    """Print summary statistics"""
    print("=" * 80)
    print("AP History Summary")
    print("=" * 80)
    print(f"Total evaluations: {len(iterations)}")
    print(f"Iteration range: {min(iterations)} - {max(iterations)}")
    print()
    
    # Overall metrics
    print("Overall Metrics (mAP):")
    print("-" * 80)
    for metric in ['mAP', 'AP50', 'AP75', 'APs', 'APm', 'APl']:
        if metric in metrics:
            values = [v for v in metrics[metric] if v >= 0]
            if values:
                print(f"  {metric:10s}: Best={max(values):.4f}, Latest={values[-1]:.4f}, "
                      f"Avg={np.mean(values):.4f}, Std={np.std(values):.4f}")
    
    print()
    print("Per-Class AP:")
    print("-" * 80)
    
    # Extract per-class metrics
    class_metrics = {k: v for k, v in metrics.items() if k.startswith('AP_')}
    
    if class_metrics:
        # Calculate stats for each class
        class_stats = []
        for class_name, values in class_metrics.items():
            valid_values = [v for v in values if v >= 0]
            if valid_values:
                class_stats.append({
                    'name': class_name.replace('AP_', ''),
                    'best': max(valid_values),
                    'latest': valid_values[-1],
                    'avg': np.mean(valid_values),
                    'std': np.std(valid_values),
                    'improvement': valid_values[-1] - valid_values[0] if len(valid_values) > 1 else 0
                })
        
        # Sort by latest AP
        class_stats.sort(key=lambda x: x['latest'], reverse=True)
        
        print(f"{'Class':30s} {'Best':>8s} {'Latest':>8s} {'Avg':>8s} {'Std':>8s} {'Δ':>8s}")
        print("-" * 80)
        for stats in class_stats:
            print(f"{stats['name']:30s} {stats['best']:8.4f} {stats['latest']:8.4f} "
                  f"{stats['avg']:8.4f} {stats['std']:8.4f} {stats['improvement']:+8.4f}")
    
    print("=" * 80)


def plot_ap_trends(iterations, metrics, output_dir, top_n=None):
    """Plot AP trends over training"""
    print("\nGenerating plots...")
    
    plots_dir = os.path.join(output_dir, "ap_plots")
    os.makedirs(plots_dir, exist_ok=True)
    
    # Plot 1: Overall metrics
    fig, ax = plt.subplots(figsize=(12, 6))
    
    for metric in ['mAP', 'AP50', 'AP75']:
        if metric in metrics:
            values = metrics[metric]
            ax.plot(iterations, values, marker='o', label=metric, linewidth=2, markersize=4)
    
    ax.set_xlabel('Iteration')
    ax.set_ylabel('AP')
    ax.set_title('Overall AP Metrics Over Training')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    
    overall_plot_path = os.path.join(plots_dir, 'overall_ap_trend.png')
    plt.savefig(overall_plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {overall_plot_path}")
    
    # Plot 2: Per-class AP trends
    class_metrics = {k: v for k, v in metrics.items() if k.startswith('AP_')}
    
    if class_metrics:
        # Select top N classes by latest AP
        if top_n is not None and top_n < len(class_metrics):
            # Calculate latest valid AP for each class
            class_latest = {}
            for class_name, values in class_metrics.items():
                valid_values = [v for v in values if v >= 0]
                if valid_values:
                    class_latest[class_name] = valid_values[-1]
            
            # Sort and select top N
            top_classes = sorted(class_latest.items(), key=lambda x: x[1], reverse=True)[:top_n]
            selected_classes = {k: class_metrics[k] for k, _ in top_classes}
        else:
            selected_classes = class_metrics
        
        # Create plot
        fig, ax = plt.subplots(figsize=(14, 8))
        
        for class_name, values in selected_classes.items():
            clean_name = class_name.replace('AP_', '')
            # Only plot valid values
            valid_iters = [it for it, v in zip(iterations, values) if v >= 0]
            valid_values = [v for v in values if v >= 0]
            
            if valid_values:
                ax.plot(valid_iters, valid_values, marker='o', label=clean_name, 
                       linewidth=1.5, markersize=3)
        
        ax.set_xlabel('Iteration')
        ax.set_ylabel('AP')
        title = f'Per-Class AP Trends Over Training'
        if top_n:
            title += f' (Top {top_n} Classes)'
        ax.set_title(title)
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        
        perclass_plot_path = os.path.join(plots_dir, 'per_class_ap_trend.png')
        plt.savefig(perclass_plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  Saved: {perclass_plot_path}")
        
        # Plot 3: AP distribution (latest evaluation)
        latest_ap = {}
        for class_name, values in class_metrics.items():
            valid_values = [v for v in values if v >= 0]
            if valid_values:
                latest_ap[class_name.replace('AP_', '')] = valid_values[-1]
        
        if latest_ap:
            # Sort by AP
            sorted_classes = sorted(latest_ap.items(), key=lambda x: x[1], reverse=True)
            class_names_sorted = [c[0] for c in sorted_classes]
            ap_values_sorted = [c[1] for c in sorted_classes]
            
            fig, ax = plt.subplots(figsize=(12, max(8, len(class_names_sorted) * 0.3)))
            
            # Color bars based on AP value
            colors = ['green' if ap >= 0.7 else 'orange' if ap >= 0.4 else 'red' 
                     for ap in ap_values_sorted]
            
            bars = ax.barh(class_names_sorted, ap_values_sorted, color=colors, alpha=0.7)
            
            # Add value labels
            for i, (name, ap) in enumerate(zip(class_names_sorted, ap_values_sorted)):
                ax.text(ap + 0.01, i, f'{ap:.3f}', va='center')
            
            ax.set_xlabel('AP')
            ax.set_ylabel('Class')
            ax.set_title('Latest Per-Class AP Distribution')
            ax.set_xlim(0, 1.0)
            ax.grid(axis='x', alpha=0.3)
            plt.tight_layout()
            
            dist_plot_path = os.path.join(plots_dir, 'ap_distribution.png')
            plt.savefig(dist_plot_path, dpi=300, bbox_inches='tight')
            plt.close()
            print(f"  Saved: {dist_plot_path}")
    
    print(f"\nAll plots saved to: {plots_dir}")


def find_best_iteration(iterations, metrics):
    """Find iteration with best mAP"""
    if 'mAP' in metrics:
        values = metrics['mAP']
        best_idx = np.argmax(values)
        best_iter = iterations[best_idx]
        best_map = values[best_idx]
        
        print("\nBest Model Information:")
        print("-" * 80)
        print(f"  Iteration: {best_iter}")
        print(f"  mAP:       {best_map:.4f}")
        
        # Show per-class AP at best iteration
        print(f"\n  Per-Class AP at iteration {best_iter}:")
        class_metrics = {k: v for k, v in metrics.items() if k.startswith('AP_')}
        class_ap = {}
        for class_name, values in class_metrics.items():
            if best_idx < len(values) and values[best_idx] >= 0:
                class_ap[class_name.replace('AP_', '')] = values[best_idx]
        
        # Sort and display
        for class_name, ap in sorted(class_ap.items(), key=lambda x: x[1], reverse=True):
            print(f"    {class_name:30s}: {ap:.4f}")


def main():
    parser = argparse.ArgumentParser(description='Analyze per-class AP history')
    parser.add_argument(
        '--csv',
        type=str,
        default='./runs/faster_rcnn_birds/ap_logs/per_class_ap_history.csv',
        help='Path to AP history CSV file'
    )
    parser.add_argument(
        '--plot',
        action='store_true',
        help='Generate plots'
    )
    parser.add_argument(
        '--top-n',
        type=int,
        default=None,
        help='Plot only top N classes by latest AP'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default=None,
        help='Output directory for plots (default: same as CSV file location)'
    )
    
    args = parser.parse_args()
    
    # Check if CSV exists
    if not os.path.exists(args.csv):
        print(f"Error: CSV file not found: {args.csv}")
        print("\nMake sure training has run at least one evaluation round.")
        return
    
    print(f"Reading AP history from: {args.csv}")
    print()
    
    # Read data
    iterations, timestamps, metrics, headers = read_ap_history(args.csv)
    
    # Print summary
    print_summary(iterations, metrics, headers)
    
    # Find best iteration
    find_best_iteration(iterations, metrics)
    
    # Generate plots if requested
    if args.plot:
        output_dir = args.output_dir if args.output_dir else os.path.dirname(args.csv)
        plot_ap_trends(iterations, metrics, output_dir, top_n=args.top_n)


if __name__ == '__main__':
    main()
