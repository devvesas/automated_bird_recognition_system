"""
Final Evaluation Script for Faster R-CNN Model
Tests 4 different cases:
1. Original weights → Original test set
2. Fine-tuned weights → Fine-tune (feeder) test set
3. Original weights → Fine-tune (feeder) test set
4. Fine-tuned weights → Original test set
"""

import os
import sys
import json
import shutil
from pathlib import Path
from datetime import datetime
import torch
import cv2
import numpy as np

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
    """Evaluator for Faster R-CNN model with multiple test scenarios"""
    
    def __init__(self):
        # Base paths
        self.workspace_root = Path(r"D:\workspace\bird_detection")
        
        # Weights paths
        self.weights = {
            'original': self.workspace_root / "data/best_weights/Faster_R-CNN/model_best_orig.pth",
            'finetuned': self.workspace_root / "data/best_weights/Faster_R-CNN/model_best_stage2.pth"
        }
        
        # Dataset paths
        self.datasets = {
            'original': {
                'root': self.workspace_root / "data/dataset_COCO",
                'annotations': self.workspace_root / "data/dataset_COCO/annotations/instances_test.json",
                'images': self.workspace_root / "data/dataset_COCO/test",
                'split': 'test'
            },
            'finetune': {
                'root': self.workspace_root / "data/dataset_COCO_fine_tune_2",
                'annotations': self.workspace_root / "data/dataset_COCO_fine_tune_2/annotations/instances_val.json",
                'images': self.workspace_root / "data/dataset_COCO_fine_tune_2/val",
                'split': 'val'
            }
        }
        
        # Output directory base
        self.output_base = self.workspace_root / "data/final_evaluation/FASTER_R-CNN"
        
        # Test cases configuration
        self.test_cases = {
            'Case1': {
                'description': 'Original weights → Original test set',
                'weights': self.weights['original'],
                'dataset': self.datasets['original'],
                'dataset_key': 'original',
                'output_dir': self.output_base / "Case1"
            },
            'Case2': {
                'description': 'Fine-tuned weights → Fine-tune (feeder) test set',
                'weights': self.weights['finetuned'],
                'dataset': self.datasets['finetune'],
                'dataset_key': 'finetune',
                'output_dir': self.output_base / "Case2"
            },
            'Case3': {
                'description': 'Original weights → Fine-tune (feeder) test set',
                'weights': self.weights['original'],
                'dataset': self.datasets['finetune'],
                'dataset_key': 'finetune',
                'output_dir': self.output_base / "Case3"
            },
            'Case4': {
                'description': 'Fine-tuned weights → Original test set',
                'weights': self.weights['finetuned'],
                'dataset': self.datasets['original'],
                'dataset_key': 'original',
                'output_dir': self.output_base / "Case4"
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
                print(f"❌ {name.capitalize()} weights not found: {path}")
                all_valid = False
            else:
                print(f"✓ {name.capitalize()} weights: {path}")
        
        # Check datasets
        for name, dataset_info in self.datasets.items():
            print(f"\n{name.capitalize()} dataset:")
            
            if not dataset_info['annotations'].exists():
                print(f"  ❌ Annotations not found: {dataset_info['annotations']}")
                all_valid = False
            else:
                print(f"  ✓ Annotations: {dataset_info['annotations']}")
            
            if not dataset_info['images'].exists():
                print(f"  ❌ Images directory not found: {dataset_info['images']}")
                all_valid = False
            else:
                print(f"  ✓ Images: {dataset_info['images']}")
        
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
        
        # Create predictor
        predictor = DefaultPredictor(cfg)
        
        # Create evaluator
        evaluator = COCOEvaluator(
            dataset_name,
            output_dir=str(output_dir),
            distributed=False
        )
        
        # Create data loader
        val_loader = build_detection_test_loader(cfg, dataset_name)
        
        # Run inference
        logger.info("Running inference...")
        from detectron2.evaluation import inference_on_dataset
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
        
        # Save as JSON
        summary_file = output_dir / 'evaluation_summary.json'
        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2)
        
        logger.info(f"Saved summary to: {summary_file}")
        
        # Print key metrics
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
            # Create output directory
            output_dir = config['output_dir']
            output_dir.mkdir(parents=True, exist_ok=True)
            
            # Register dataset
            dataset_name = f"{case_name}_{config['dataset']['split']}"
            num_classes, class_names = self.register_dataset(config['dataset'], dataset_name)
            
            # Setup configuration
            cfg = self.setup_config(config['weights'], num_classes, output_dir)
            
            # Run evaluation
            results = self.run_evaluation(cfg, dataset_name, output_dir)
            
            # Save results summary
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
        print("FASTER R-CNN FINAL EVALUATION")
        print("=" * 80)
        print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print()
        
        # Verify paths
        if not self.verify_paths():
            print("❌ Path verification failed. Please check the missing files/directories.")
            return False
        
        # Create output directories
        self.create_output_directories()
        
        # Run each test case
        results = {}
        for case_name in ['Case1', 'Case2', 'Case3', 'Case4']:
            config = self.test_cases[case_name]
            success = self.run_test_case(case_name, config)
            results[case_name] = success
        
        # Summary
        print("\n" + "=" * 80)
        print("EVALUATION SUMMARY")
        print("=" * 80)
        for case_name, success in results.items():
            status = "✓ SUCCESS" if success else "❌ FAILED"
            print(f"{case_name}: {status}")
        print()
        print(f"End time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("=" * 80)
        
        return all(results.values())
    
    def run_single_case(self, case_name):
        """Run a single test case by name"""
        if case_name not in self.test_cases:
            print(f"❌ Invalid case name: {case_name}")
            print(f"Available cases: {list(self.test_cases.keys())}")
            return False
        
        # Verify paths
        if not self.verify_paths():
            print("❌ Path verification failed. Please check the missing files/directories.")
            return False
        
        # Create output directory
        config = self.test_cases[case_name]
        config['output_dir'].mkdir(parents=True, exist_ok=True)
        
        # Run the test case
        return self.run_test_case(case_name, config)


def main():
    """Main execution function"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Faster R-CNN Final Evaluation')
    parser.add_argument('--case', type=str, default='all',
                        help='Test case to run: Case1, Case2, Case3, Case4, or all (default: all)')
    parser.add_argument('--img-size-min', type=int, default=800,
                        help='Minimum image size (default: 800)')
    parser.add_argument('--img-size-max', type=int, default=1333,
                        help='Maximum image size (default: 1333)')
    parser.add_argument('--conf-thres', type=float, default=0.05,
                        help='Confidence threshold (default: 0.05)')
    
    args = parser.parse_args()
    
    # Create evaluator
    evaluator = FasterRCNNEvaluator()
    
    # Set custom parameters if provided
    evaluator.img_size_min = args.img_size_min
    evaluator.img_size_max = args.img_size_max
    evaluator.conf_threshold = args.conf_thres
    
    # Run test(s)
    if args.case.lower() == 'all':
        success = evaluator.run_all_cases()
    else:
        success = evaluator.run_single_case(args.case)
    
    # Exit with appropriate code
    sys.exit(0 if success else 1)


if __name__ == '__main__':
    main()
