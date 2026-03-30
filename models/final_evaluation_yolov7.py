"""
Final Evaluation Script for YOLOv7 Model
Tests 4 different cases:
1. Original weights → Original test set
2. Fine-tuned weights → Fine-tune (feeder) test set
3. Original weights → Fine-tune (feeder) test set
4. Fine-tuned weights → Original test set
"""

import os
import subprocess
import sys
from pathlib import Path
import shutil
import yaml
from datetime import datetime


class YOLOv7Evaluator:
    """Evaluator for YOLOv7 model with multiple test scenarios"""
    
    def __init__(self):
        # Base paths
        self.workspace_root = Path(r"D:\workspace\bird_detection")
        self.yolov7_dir = Path(__file__).parent / "yolov7"
        self.test_script = self.yolov7_dir / "test.py"
        
        # Weights paths
        self.weights = {
            'original': self.workspace_root / "data/best_weights/YOLOV7/best_orig.pt",
            'finetuned': self.workspace_root / "data/best_weights/YOLOV7/best_stage2.pt"
        }
        
        # Dataset paths
        self.datasets = {
            'original': self.workspace_root / "data/dataset_YOLO",
            'finetune': self.workspace_root / "data/dataset_YOLO_fine_tune_2"
        }
        
        # YAML config paths
        self.yaml_configs = {
            'original': self.datasets['original'] / "birds27.yaml",
            'finetune': self.datasets['finetune'] / "birds27.yaml"
        }
        
        # Output directory base
        self.output_base = self.workspace_root / "data/final_evaluation/YOLOV7"
        
        # Test cases configuration
        self.test_cases = {
            'Case1': {
                'description': 'Original weights → Original test set',
                'weights': self.weights['original'],
                'yaml_config': self.yaml_configs['original'],
                'task': 'test',  # Uses test set from dataset
                'output_dir': self.output_base / "Case1"
            },
            'Case2': {
                'description': 'Fine-tuned weights → Fine-tune (feeder) test set',
                'weights': self.weights['finetuned'],
                'yaml_config': self.yaml_configs['finetune'],
                'task': 'val',  # Uses val set (only val available for fine-tune dataset)
                'output_dir': self.output_base / "Case2"
            },
            'Case3': {
                'description': 'Original weights → Fine-tune (feeder) test set',
                'weights': self.weights['original'],
                'yaml_config': self.yaml_configs['finetune'],
                'task': 'val',  # Uses val set (only val available for fine-tune dataset)
                'output_dir': self.output_base / "Case3"
            },
            'Case4': {
                'description': 'Fine-tuned weights → Original test set',
                'weights': self.weights['finetuned'],
                'yaml_config': self.yaml_configs['original'],
                'task': 'test',  # Uses test set from dataset
                'output_dir': self.output_base / "Case4"
            }
        }
        
    def verify_paths(self):
        """Verify all required paths exist"""
        print("=" * 80)
        print("Verifying paths...")
        print("=" * 80)
        
        all_valid = True
        
        # Check test script
        if not self.test_script.exists():
            print(f"❌ Test script not found: {self.test_script}")
            all_valid = False
        else:
            print(f"✓ Test script: {self.test_script}")
        
        # Check weights
        for name, path in self.weights.items():
            if not path.exists():
                print(f"❌ {name.capitalize()} weights not found: {path}")
                all_valid = False
            else:
                print(f"✓ {name.capitalize()} weights: {path}")
        
        # Check YAML configs
        for name, path in self.yaml_configs.items():
            if not path.exists():
                print(f"❌ {name.capitalize()} YAML config not found: {path}")
                all_valid = False
            else:
                print(f"✓ {name.capitalize()} YAML config: {path}")
        
        # Check datasets
        for name, path in self.datasets.items():
            if not path.exists():
                print(f"❌ {name.capitalize()} dataset not found: {path}")
                all_valid = False
            else:
                print(f"✓ {name.capitalize()} dataset: {path}")
        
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
    
    def run_test_case(self, case_name, config, batch_size=16, img_size=640, conf_thres=0.001, iou_thres=0.65):
        """Run a single test case"""
        print("=" * 80)
        print(f"Running {case_name}: {config['description']}")
        print("=" * 80)
        print(f"Weights: {config['weights']}")
        print(f"YAML Config: {config['yaml_config']}")
        print(f"Task: {config['task']}")
        print(f"Output: {config['output_dir']}")
        print()
        
        # Build command
        cmd = [
            sys.executable,  # Python interpreter
            str(self.test_script),
            '--weights', str(config['weights']),
            '--data', str(config['yaml_config']),
            '--task', config['task'],
            '--batch-size', str(batch_size),
            '--img-size', str(img_size),
            '--conf-thres', str(conf_thres),
            '--iou-thres', str(iou_thres),
            '--device', '0',  # Use GPU 0
            '--verbose',  # Show per-class results
            '--save-txt',  # Save detection results
            '--save-conf',  # Save confidences
            '--project', str(config['output_dir']),
            '--name', 'results',
            '--exist-ok',  # Overwrite existing results
        ]
        
        # Print command
        print("Command:")
        print(' '.join(cmd))
        print()
        
        # Run test
        try:
            # Change to yolov7 directory to ensure proper imports
            original_dir = os.getcwd()
            os.chdir(self.yolov7_dir)
            
            # Run the test
            result = subprocess.run(cmd, capture_output=False, text=True)
            
            # Return to original directory
            os.chdir(original_dir)
            
            if result.returncode == 0:
                print(f"✓ {case_name} completed successfully!")
                
                # Save metadata
                self._save_metadata(case_name, config, batch_size, img_size, conf_thres, iou_thres)
                
                return True
            else:
                print(f"❌ {case_name} failed with return code {result.returncode}")
                return False
                
        except Exception as e:
            print(f"❌ Error running {case_name}: {str(e)}")
            os.chdir(original_dir)
            return False
        finally:
            print()
    
    def _save_metadata(self, case_name, config, batch_size, img_size, conf_thres, iou_thres):
        """Save metadata about the test run"""
        metadata = {
            'case_name': case_name,
            'description': config['description'],
            'timestamp': datetime.now().isoformat(),
            'weights': str(config['weights']),
            'yaml_config': str(config['yaml_config']),
            'task': config['task'],
            'batch_size': batch_size,
            'img_size': img_size,
            'conf_thres': conf_thres,
            'iou_thres': iou_thres
        }
        
        metadata_file = config['output_dir'] / 'results' / 'metadata.yaml'
        metadata_file.parent.mkdir(parents=True, exist_ok=True)
        
        with open(metadata_file, 'w') as f:
            yaml.dump(metadata, f, default_flow_style=False)
    
    def run_all_cases(self, batch_size=16, img_size=640, conf_thres=0.001, iou_thres=0.65):
        """Run all test cases"""
        print("\n")
        print("=" * 80)
        print("YOLOv7 FINAL EVALUATION")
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
            success = self.run_test_case(case_name, config, batch_size, img_size, conf_thres, iou_thres)
            results[case_name] = success
        
        # Summary
        print("=" * 80)
        print("EVALUATION SUMMARY")
        print("=" * 80)
        for case_name, success in results.items():
            status = "✓ SUCCESS" if success else "❌ FAILED"
            print(f"{case_name}: {status}")
        print()
        print(f"End time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("=" * 80)
        
        return all(results.values())
    
    def run_single_case(self, case_name, batch_size=16, img_size=640, conf_thres=0.001, iou_thres=0.65):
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
        return self.run_test_case(case_name, config, batch_size, img_size, conf_thres, iou_thres)


def main():
    """Main execution function"""
    import argparse
    
    parser = argparse.ArgumentParser(description='YOLOv7 Final Evaluation')
    parser.add_argument('--case', type=str, default='all', 
                        help='Test case to run: Case1, Case2, Case3, Case4, or all (default: all)')
    parser.add_argument('--batch-size', type=int, default=12, help='Batch size (default: 16)')
    parser.add_argument('--img-size', type=int, default=800, help='Image size (default: 640)')
    parser.add_argument('--conf-thres', type=float, default=0.001, help='Confidence threshold (default: 0.001)')
    parser.add_argument('--iou-thres', type=float, default=0.65, help='IoU threshold for NMS (default: 0.65)')
    
    args = parser.parse_args()
    
    # Create evaluator
    evaluator = YOLOv7Evaluator()
    
    # Run test(s)
    if args.case.lower() == 'all':
        success = evaluator.run_all_cases(
            batch_size=args.batch_size,
            img_size=args.img_size,
            conf_thres=args.conf_thres,
            iou_thres=args.iou_thres
        )
    else:
        success = evaluator.run_single_case(
            args.case,
            batch_size=args.batch_size,
            img_size=args.img_size,
            conf_thres=args.conf_thres,
            iou_thres=args.iou_thres
        )
    
    # Exit with appropriate code
    sys.exit(0 if success else 1)


if __name__ == '__main__':
    main()
