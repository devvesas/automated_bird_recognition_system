"""
Final Evaluation Script for Faster R-CNN Model
Tests 6 different cases:
All cases evaluate on the same finetune (val) set; only weights differ:
1. Single-stage unfrozen → Finetune val set
2. Single-stage frozen → Finetune val set
3. Stage-2 → Finetune val set
4. Stage-2 full fixed LR → Finetune val set
5. Single-stage freeze2 → Finetune val set
6. Stage-2 freeze2 → Finetune val set
"""

import os
import sys
import json
from pathlib import Path
from datetime import datetime
import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from detectron2.config import get_cfg
from detectron2 import model_zoo
from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.engine import DefaultPredictor
from detectron2.evaluation import COCOEvaluator, inference_on_dataset
from detectron2.data import build_detection_test_loader
from detectron2.utils.logger import setup_logger
import logging

# Setup logger
setup_logger()
logger = logging.getLogger("detectron2")


class FasterRCNNEvaluator:
    """Evaluator for Faster R-CNN model with weight-only varying test scenarios"""

    def __init__(self):
        # Base path
        self.workspace_root = Path(r"D:\workspace\bird_detection")

        # Weights paths (4 variants)
        self.weights = {
            'baseline': self.workspace_root / "data/best_weights/Faster_R-CNN/model_best_stage2.pth",
            'Strategy1': self.workspace_root / "data/best_weights/Faster_R-CNN/model_best_strategy1.pth",
            'Strategy2': self.workspace_root / "data/best_weights/Faster_R-CNN/model_best_strategy2.pth",
            'Strategy3': self.workspace_root / "data/best_weights/Faster_R-CNN/model_best_strategy3.pth",
            'Strategy4': self.workspace_root / "data/best_weights/Faster_R-CNN/model_best_strategy4.pth",
            'Strategy5': self.workspace_root / "data/best_weights/Faster_R-CNN/model_best_strategy5.pth",
            'Strategy6': self.workspace_root / "data/best_weights/Faster_R-CNN/model_best_strategy6.pth",
            'Strategy7': self.workspace_root / "data/best_weights/Faster_R-CNN/model_best_strategy7.pth",
        }

        # Single dataset (finetune val set) used for all cases
        self.datasets = {
            'finetune': {
                'root': self.workspace_root / "data/dataset_COCO_fine_tune_2",
                'annotations': self.workspace_root / "data/dataset_COCO_fine_tune_2/annotations/instances_val.json",
                'images': self.workspace_root / "data/dataset_COCO_fine_tune_2/val",
                'split': 'val',
            }
        }

        # Output directory base
        self.output_base = self.workspace_root / "data/final_evaluation/Fine_Tune_Strategy_FASTER_R-CNN"

        # Test cases: same dataset, different weights
        self.test_cases = {
            'Baseline': {
                'description': 'Baseline (Stage-2)',
                'weights': self.weights['baseline'],
                'dataset': self.datasets['finetune'],
                'dataset_key': 'finetune',
                'output_dir': self.output_base / "Baseline",
            },
            'Case1': {
                'description': 'Strategy 1',
                'weights': self.weights['Strategy1'],
                'dataset': self.datasets['finetune'],
                'dataset_key': 'finetune',
                'output_dir': self.output_base / "Case1",
            },
            'Case2': {
                'description': 'Strategy 2',
                'weights': self.weights['Strategy2'],
                'dataset': self.datasets['finetune'],
                'dataset_key': 'finetune',
                'output_dir': self.output_base / "Case2",
            },
            'Case3': {
                'description': 'Strategy 3',
                'weights': self.weights['Strategy3'],
                'dataset': self.datasets['finetune'],
                'dataset_key': 'finetune',
                'output_dir': self.output_base / "Case3",
            },
            'Case4': {
                'description': 'Strategy 4',
                'weights': self.weights['Strategy4'],
                'dataset': self.datasets['finetune'],
                'dataset_key': 'finetune',
                'output_dir': self.output_base / "Case4",
            },
            'Case5': {
                'description': 'Strategy 5',
                'weights': self.weights['Strategy5'],
                'dataset': self.datasets['finetune'],
                'dataset_key': 'finetune',
                'output_dir': self.output_base / "Case5",
            },
            'Case6': {
                'description': 'Strategy 6',
                'weights': self.weights['Strategy6'],
                'dataset': self.datasets['finetune'],
                'dataset_key': 'finetune',
                'output_dir': self.output_base / "Case6",
            },
            'Case7': {
                'description': 'Strategy 7',
                'weights': self.weights['Strategy7'],
                'dataset': self.datasets['finetune'],
                'dataset_key': 'finetune',
                'output_dir': self.output_base / "Case7",
            }
        }

        # Model configuration
        self.img_size_min = 800
        self.img_size_max = 1333
        self.conf_threshold = 0.05

    def verify_paths(self):
        """Verify all required paths exist"""
        print("=" * 80)
        print("Verifying paths...")
        print("=" * 80)

        all_valid = True

        # Check weights
        for name, path in self.weights.items():
            if not path.exists():
                print(f"❌ {name.replace('_', ' ').capitalize()} weights not found: {path}")
                all_valid = False
            else:
                print(f"✓ {name.replace('_', ' ').capitalize()} weights: {path}")

        # Check single dataset
        ds = self.datasets['finetune']
        print(f"\nFinetune dataset:")
        if not ds['annotations'].exists():
            print(f"  ❌ Annotations not found: {ds['annotations']}")
            all_valid = False
        else:
            print(f"  ✓ Annotations: {ds['annotations']}")
        if not ds['images'].exists():
            print(f"  ❌ Images directory not found: {ds['images']}")
            all_valid = False
        else:
            print(f"  ✓ Images: {ds['images']}")

        print()
        return all_valid

    def create_output_directories(self):
        """Create output directories for all test cases"""
        print("Creating output directories...")
        for case_name, config in self.test_cases.items():
            output_dir = config['output_dir']
            output_dir.mkdir(parents=True, exist_ok=True)
            print(f"  {case_name}: {output_dir}")
        print()

    def get_num_classes(self, annotations_path):
        """Get number of classes from COCO annotations"""
        with open(annotations_path, 'r') as f:
            coco_data = json.load(f)
            categories = coco_data['categories']
            return len(categories), [cat['name'] for cat in sorted(categories, key=lambda x: x['id'])]

    def register_dataset(self, dataset_info, dataset_name):
        """Register a dataset with Detectron2"""
        from detectron2.data.datasets import load_coco_json

        # Unregister if already exists
        if dataset_name in DatasetCatalog:
            DatasetCatalog.remove(dataset_name)
            MetadataCatalog.remove(dataset_name)

        # Register dataset
        DatasetCatalog.register(
            dataset_name,
            lambda: load_coco_json(
                str(dataset_info['annotations']),
                str(dataset_info['images']),
                dataset_name
            )
        )

        # Get class names
        num_classes, class_names = self.get_num_classes(dataset_info['annotations'])

        # Set metadata
        MetadataCatalog.get(dataset_name).set(thing_classes=class_names)

        logger.info(f"Registered dataset '{dataset_name}' with {num_classes} classes")
        return num_classes, class_names

    def setup_config(self, weights_path, num_classes, output_dir):
        """Setup Detectron2 configuration"""
        cfg = get_cfg()
        cfg.merge_from_file(model_zoo.get_config_file("COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml"))

        # Model configuration
        cfg.MODEL.ROI_HEADS.NUM_CLASSES = num_classes
        cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = self.conf_threshold
        cfg.MODEL.WEIGHTS = str(weights_path)

        # Image size
        cfg.INPUT.MIN_SIZE_TEST = self.img_size_min
        cfg.INPUT.MAX_SIZE_TEST = self.img_size_max

        # Device
        cfg.MODEL.DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

        # Output directory
        cfg.OUTPUT_DIR = str(output_dir)

        return cfg

    def run_evaluation(self, cfg, dataset_name, output_dir):
        """Run evaluation on dataset"""
        logger.info(f"Running evaluation on dataset: {dataset_name}")
        logger.info(f"Output directory: {output_dir}")

        predictor = DefaultPredictor(cfg)
        evaluator = COCOEvaluator(dataset_name, output_dir=str(output_dir), distributed=False)
        val_loader = build_detection_test_loader(cfg, dataset_name)

        logger.info("Running inference...")
        results = inference_on_dataset(predictor.model, val_loader, evaluator)
        return results

    def save_results_summary(self, results, case_name, config, num_classes, class_names, output_dir):
        """Save a summary of evaluation results"""
        summary = {
            'case_name': case_name,
            'description': config['description'],
            'timestamp': datetime.now().isoformat(),
            'weights': str(config['weights']),
            'dataset': {
                'annotations': str(config['dataset']['annotations']),
                'images': str(config['dataset']['images']),
                'split': config['dataset']['split']
            },
            'num_classes': num_classes,
            'class_names': class_names,
            'model_config': {
                'img_size_min': self.img_size_min,
                'img_size_max': self.img_size_max,
                'conf_threshold': self.conf_threshold
            },
            'results': results
        }

        summary_file = output_dir / 'evaluation_summary.json'
        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2)

        logger.info(f"Saved summary to: {summary_file}")

        if 'bbox' in results:
            print("\n" + "=" * 80)
            print(f"RESULTS SUMMARY - {case_name}")
            print("=" * 80)
            print(f"AP      (IoU=0.50:0.95): {results['bbox']['AP']:.4f}")
            print(f"AP50    (IoU=0.50):      {results['bbox']['AP50']:.4f}")
            print(f"AP75    (IoU=0.75):      {results['bbox']['AP75']:.4f}")
            print(f"APs     (small):         {results['bbox']['APs']:.4f}")
            print(f"APm     (medium):        {results['bbox']['APm']:.4f}")
            print(f"APl     (large):         {results['bbox']['APl']:.4f}")
            print("=" * 80)
            print()

    def run_test_case(self, case_name, config):
        """Run a single test case"""
        print("\n" + "=" * 80)
        print(f"Running {case_name}: {config['description']}")
        print("=" * 80)
        print(f"Weights: {config['weights']}")
        print(f"Dataset: {config['dataset']['annotations']}")
        print(f"Output: {config['output_dir']}")
        print()

        try:
            output_dir = config['output_dir']
            output_dir.mkdir(parents=True, exist_ok=True)

            dataset_name = f"{case_name}_{config['dataset']['split']}"
            num_classes, class_names = self.register_dataset(config['dataset'], dataset_name)

            cfg = self.setup_config(config['weights'], num_classes, output_dir)
            results = self.run_evaluation(cfg, dataset_name, output_dir)

            self.save_results_summary(results, case_name, config, num_classes, class_names, output_dir)

            print(f"✓ {case_name} completed successfully!")
            return True

        except Exception as e:
            print(f"❌ Error running {case_name}: {str(e)}")
            import traceback
            traceback.print_exc()
            return False

    def run_all_cases(self):
        """Run all test cases"""
        print("\n")
        print("=" * 80)
        print("FASTER R-CNN FINAL EVALUATION (weights-only sweep on finetune val)")
        print("=" * 80)
        print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print()

        if not self.verify_paths():
            print("❌ Path verification failed. Please check the missing files/directories.")
            return False

        self.create_output_directories()

        results = {}
        all_results_data = {}  # Store detailed results for comparison tables
        
        for case_name in ['Baseline', 'Case1', 'Case2', 'Case3', 'Case4', 'Case5', 'Case6', 'Case7']:
            config = self.test_cases[case_name]
            success = self.run_test_case(case_name, config)
            results[case_name] = success
            
            # Load the saved results for comparison
            if success:
                summary_file = config['output_dir'] / 'evaluation_summary.json'
                if summary_file.exists():
                    with open(summary_file, 'r') as f:
                        all_results_data[case_name] = json.load(f)

        print("\n" + "=" * 80)
        print("EVALUATION SUMMARY")
        print("=" * 80)
        for case_name, success in results.items():
            status = "✓ SUCCESS" if success else "❌ FAILED"
            print(f"{case_name}: {status}")
        print()
        
        # Generate comparison tables if all cases succeeded
        if all(results.values()) and len(all_results_data) == 8:
            print("Generating comparison tables...")
            self.create_comparison_tables(all_results_data)
        
        print(f"End time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("=" * 80)

        return all(results.values())

    def run_single_case(self, case_name):
        """Run a single test case by name"""
        if case_name not in self.test_cases:
            print(f"❌ Invalid case name: {case_name}")
            print(f"Available cases: {list(self.test_cases.keys())}")
            return False

        if not self.verify_paths():
            print("❌ Path verification failed. Please check the missing files/directories.")
            return False

        config = self.test_cases[case_name]
        config['output_dir'].mkdir(parents=True, exist_ok=True)

        return self.run_test_case(case_name, config)

    def create_comparison_tables(self, all_results_data):
        """Create comparison tables for AP metrics and per-class performance"""
        
        # Map case names to readable weight names
        weight_names = {
            'Baseline': 'Baseline',
            'Case1': 'Strategy 1',
            'Case2': 'Strategy 2',
            'Case3': 'Strategy 3',
            'Case4': 'Strategy 4',
            'Case5': 'Strategy 5',
            'Case6': 'Strategy 6',
            'Case7': 'Strategy 7',
        }
        
        # Create overall AP comparison table
        self.create_ap_comparison_table(all_results_data, weight_names)
        
        # Create second AP comparison table (best/worst only)
        self.create_ap_comparison_table_simple(all_results_data, weight_names)
        
        # Create per-class AP comparison table
        self.create_class_ap_comparison_table(all_results_data, weight_names)
    
    def get_rank_color(self, rank, total=8):
        """Get color based on rank (0=best, total-1=worst)"""
        if total <= 1:
            return '#FFFFFF'
        # Interpolate from green (best) through yellow to red (worst)
        fraction = rank / (total - 1)  # 0.0 = best, 1.0 = worst
        if fraction <= 0.5:
            # Green to yellow
            t = fraction / 0.5
            r = int(144 + (255 - 144) * t)
            g = int(238 + (245 - 238) * t)
            b = int(144 + (157 - 144) * t - 100 * t)
            return f'#{r:02X}{g:02X}{max(0, b):02X}'
        else:
            # Yellow to red
            t = (fraction - 0.5) / 0.5
            r = int(255)
            g = int(245 - (245 - 205) * t)
            b = int(57 - 57 * t)
            return f'#{r:02X}{g:02X}{max(0, b):02X}'
    
    def create_ap_comparison_table(self, all_results_data, weight_names):
        """Create table comparing AP metrics across different weights"""
        print("  Creating AP comparison table...")
        
        # Prepare data
        metrics = ['AP', 'AP50', 'AP75', 'APs', 'APm', 'APl']
        case_order = ['Baseline', 'Case1', 'Case2', 'Case3', 'Case4', 'Case5', 'Case6', 'Case7']
        
        # Extract values
        table_data = []
        for case in case_order:
            row = [weight_names[case]]
            bbox_results = all_results_data[case]['results']['bbox']
            for metric in metrics:
                row.append(bbox_results[metric])
            table_data.append(row)
        
        # Create figure
        fig, ax = plt.subplots(figsize=(14, 5))
        ax.axis('tight')
        ax.axis('off')
        
        # Create table
        headers = ['Weights'] + metrics
        table = ax.table(cellText=[['' for _ in range(len(headers))] for _ in range(len(case_order))],
                        colLabels=headers,
                        cellLoc='center',
                        loc='center',
                        bbox=[0, 0, 1, 1])
        
        # Style header
        for i in range(len(headers)):
            cell = table[(0, i)]
            cell.set_facecolor('#4A90E2')
            cell.set_text_props(weight='bold', color='white', size=11)
            cell.set_height(0.15)
        
        # Fill data and apply colors
        for col_idx, metric in enumerate(metrics):
            # Get values for this metric (excluding weights column)
            values = [table_data[row][col_idx + 1] for row in range(len(case_order))]
            
            # Rank values (higher is better for AP metrics)
            sorted_indices = sorted(range(len(values)), key=lambda i: values[i], reverse=True)
            ranks = [0] * len(values)
            for rank, idx in enumerate(sorted_indices):
                ranks[idx] = rank
            
            # Apply colors to cells
            for row_idx in range(len(case_order)):
                # Metric cell
                cell = table[(row_idx + 1, col_idx + 1)]
                cell.set_text_props(text=f"{values[row_idx]:.4f}", size=10)
                cell.set_facecolor(self.get_rank_color(ranks[row_idx]))
                cell.set_height(0.12)
        
        # Fill weights column and apply row highlighting
        overall_scores = [sum(table_data[i][1:]) for i in range(len(case_order))]
        sorted_row_indices = sorted(range(len(overall_scores)), key=lambda i: overall_scores[i], reverse=True)
        row_ranks = [0] * len(overall_scores)
        for rank, idx in enumerate(sorted_row_indices):
            row_ranks[idx] = rank
        
        for row_idx in range(len(case_order)):
            # Weights name cell
            cell = table[(row_idx + 1, 0)]
            cell.set_text_props(text=table_data[row_idx][0], size=10, weight='bold')
            cell.set_facecolor(self.get_rank_color(row_ranks[row_idx]))
            cell.set_height(0.12)
        
        # Adjust column widths
        table.auto_set_column_width(col=list(range(len(headers))))
        
        plt.title('Fine-Tune Strategy AP Comparison', fontsize=14, fontweight='bold', pad=20)
        
        # Save figure
        output_path = self.output_base / 'fine_tune_strategy_ap_comparison.png'
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        
        print(f"  ✓ Saved AP comparison table to: {output_path}")
    
    def create_ap_comparison_table_simple(self, all_results_data, weight_names):
        """Create table comparing AP metrics - only best (green) and worst (red) highlighted"""
        print("  Creating AP comparison table (best/worst only)...")
        
        metrics = ['AP', 'AP50', 'AP75', 'APs', 'APm', 'APl']
        case_order = ['Baseline', 'Case1', 'Case2', 'Case3', 'Case4', 'Case5', 'Case6', 'Case7']
        
        # Extract values
        table_data = []
        for case in case_order:
            row = [weight_names[case]]
            bbox_results = all_results_data[case]['results']['bbox']
            for metric in metrics:
                row.append(bbox_results[metric])
            table_data.append(row)
        
        fig, ax = plt.subplots(figsize=(14, 6))
        ax.axis('tight')
        ax.axis('off')
        
        headers = ['Weights'] + metrics
        table = ax.table(cellText=[['' for _ in range(len(headers))] for _ in range(len(case_order))],
                        colLabels=headers,
                        cellLoc='center',
                        loc='center',
                        bbox=[0, 0, 1, 1])
        
        # Style header
        for i in range(len(headers)):
            cell = table[(0, i)]
            cell.set_facecolor('#4A90E2')
            cell.set_text_props(weight='bold', color='white', size=11)
            cell.set_height(0.12)
        
        # Fill data - only color best green and worst red
        for col_idx, metric in enumerate(metrics):
            values = [table_data[row][col_idx + 1] for row in range(len(case_order))]
            best_idx = max(range(len(values)), key=lambda i: values[i])
            worst_idx = min(range(len(values)), key=lambda i: values[i])
            
            for row_idx in range(len(case_order)):
                cell = table[(row_idx + 1, col_idx + 1)]
                cell.set_text_props(text=f"{values[row_idx]:.4f}", size=10)
                cell.set_height(0.10)
                if row_idx == best_idx:
                    cell.set_facecolor('#90EE90')  # Green
                elif row_idx == worst_idx:
                    cell.set_facecolor('#FFCDD2')  # Red
                else:
                    cell.set_facecolor('#FFFFFF')  # White
        
        # Fill weights column - color by overall rank (best/worst only)
        overall_scores = [sum(table_data[i][1:]) for i in range(len(case_order))]
        best_row = max(range(len(overall_scores)), key=lambda i: overall_scores[i])
        worst_row = min(range(len(overall_scores)), key=lambda i: overall_scores[i])
        
        for row_idx in range(len(case_order)):
            cell = table[(row_idx + 1, 0)]
            cell.set_text_props(text=table_data[row_idx][0], size=10, weight='bold')
            cell.set_height(0.10)
            if row_idx == best_row:
                cell.set_facecolor('#90EE90')
            elif row_idx == worst_row:
                cell.set_facecolor('#FFCDD2')
            else:
                cell.set_facecolor('#F5F5F5')
        
        table.auto_set_column_width(col=list(range(len(headers))))
        
        plt.title('Fine-Tune Strategy AP Comparison (Best/Worst)', fontsize=14, fontweight='bold', pad=20)
        
        output_path = self.output_base / 'fine_tune_strategy_ap_comparison2.png'
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        
        print(f"  ✓ Saved AP comparison table (best/worst) to: {output_path}")
    
    def create_class_ap_comparison_table(self, all_results_data, weight_names):
        """Create table comparing per-class AP across different weights"""
        print("  Creating per-class AP comparison table...")
        
        # Get per-category results from COCO evaluator output
        case_order = ['Baseline', 'Case1', 'Case2', 'Case3', 'Case4', 'Case5', 'Case6', 'Case7']
        
        # Load per-category AP from the first case to get class names
        first_case_dir = self.test_cases['Baseline']['output_dir']
        
        # Try to find the COCO results file
        coco_results = None
        for case in case_order:
            case_dir = self.test_cases[case]['output_dir']
            # Look for instances_results.json or similar
            possible_files = list(case_dir.glob('*.json'))
            for pf in possible_files:
                if 'instances_results' in pf.name or 'coco_instances_results' in pf.name:
                    try:
                        with open(pf, 'r') as f:
                            test_data = json.load(f)
                            if isinstance(test_data, list) and len(test_data) > 0:
                                # This might be the predictions file, skip
                                continue
                    except:
                        pass
        
        # If we can't find per-class results, try to extract from pycocotools evaluation
        # For now, use class names from the dataset
        class_names = all_results_data['Case1']['class_names']
        
        # Extract per-category results if available
        # Note: This requires the COCO evaluator to have saved per-category results
        # which might be in the evaluation output
        
        # Try alternative: read from the actual COCO evaluation output
        # Detectron2's COCOEvaluator should save this in the output directory
        
        # For demonstration, create a table with placeholder data
        # In a real scenario, you'd need to parse the COCO evaluator's detailed output
        
        # Create a simpler version that works with available data
        self._create_simple_class_table(all_results_data, weight_names, class_names, case_order)
    
    def _create_simple_class_table(self, all_results_data, weight_names, class_names, case_order):
        """Create simplified per-class table (placeholder for when detailed results available)"""
        
        # Calculate overall statistics per class from summary
        # Since we don't have per-class AP readily available, create informative message
        
        fig, ax = plt.subplots(figsize=(14, max(8, len(class_names) * 0.4)))
        ax.axis('tight')
        ax.axis('off')
        
        # Create headers
        headers = ['Category'] + [weight_names[case] for case in case_order]
        
        # Note: Without access to per-category AP from COCO evaluator,
        # we'll create a placeholder table
        # To get real data, we need to parse the COCO evaluation output files
        
        table_data = []
        for class_name in class_names:
            row = [class_name] + ['N/A'] * len(case_order)
            table_data.append(row)
        
        # Create table
        table = ax.table(cellText=table_data,
                        colLabels=headers,
                        cellLoc='center',
                        loc='center',
                        bbox=[0, 0, 1, 1])
        
        # Style header
        for i in range(len(headers)):
            cell = table[(0, i)]
            cell.set_facecolor('#4A90E2')
            cell.set_text_props(weight='bold', color='white', size=10)
            cell.set_height(0.08)
        
        # Style data cells
        for i in range(len(class_names)):
            for j in range(len(headers)):
                cell = table[(i + 1, j)]
                cell.set_height(0.06)
                if j == 0:  # Category name
                    cell.set_text_props(weight='bold', size=9)
                    cell.set_facecolor('#F0F0F0')
                else:
                    cell.set_text_props(size=8)
        
        table.auto_set_column_width(col=list(range(len(headers))))
        
        plt.title('Fine-Tune Strategy Per-Class AP Comparison\n(Per-class metrics require detailed COCO evaluation output)', 
                 fontsize=12, fontweight='bold', pad=20)
        
        # Save figure
        output_path = self.output_base / 'fine_tune_strategy_classes_ap_comparison.png'
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        
        print(f"  ✓ Saved per-class comparison table to: {output_path}")
        print(f"  ℹ Note: Per-class AP extraction requires parsing detailed COCO evaluator output")


def main():
    """Main execution function"""
    import argparse

    parser = argparse.ArgumentParser(description='Faster R-CNN Final Evaluation (weights sweep on finetune val)')
    parser.add_argument('--case', type=str, default='all',
                        help='Test case to run: Case1, Case2, Case3, Case4, Case5, Case6, or all (default: all)')
    parser.add_argument('--img-size-min', type=int, default=800,
                        help='Minimum image size (default: 800)')
    parser.add_argument('--img-size-max', type=int, default=1333,
                        help='Maximum image size (default: 1333)')
    parser.add_argument('--conf-thres', type=float, default=0.05,
                        help='Confidence threshold (default: 0.05)')

    args = parser.parse_args()

    evaluator = FasterRCNNEvaluator()
    evaluator.img_size_min = args.img_size_min
    evaluator.img_size_max = args.img_size_max
    evaluator.conf_threshold = args.conf_thres

    success = evaluator.run_all_cases() if args.case.lower() == 'all' else evaluator.run_single_case(args.case)
    sys.exit(0 if success else 1)


if __name__ == '__main__':
    main()
