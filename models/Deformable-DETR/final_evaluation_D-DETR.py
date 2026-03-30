"""
Final Evaluation Script for Deformable DETR (D-DETR) Model
Tests 4 different cases:
1. Original weights → Original test set
2. Fine-tuned weights → Fine-tune (feeder) test set
3. Original weights → Fine-tune (feeder) test set
4. Fine-tuned weights → Original test set
"""

import os
import sys
import json
import subprocess
from pathlib import Path
from datetime import datetime
import shutil


class DeformableDETREvaluator:
    """Evaluator for Deformable DETR model with multiple test scenarios"""
    
    def __init__(self):
        # Base paths
        self.workspace_root = Path(r"D:\workspace\bird_detection")
        self.detr_dir = Path(__file__).parent
        self.deformable_detr_dir = self.detr_dir / "Deformable-DETR"
        self.main_script = self.deformable_detr_dir / "main.py"
        self.eval_script = self.deformable_detr_dir / "main_eval_fixed.py"
        
        # Weights paths
        self.weights = {
            'original': self.workspace_root / "data/best_weights/D-DETR/checkpoint_best_orig.pth",
            'finetuned': self.workspace_root / "data/best_weights/D-DETR/checkpoint_best_fine_tune.pth"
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
        self.output_base = self.workspace_root / "data/final_evaluation/D-DETR"
        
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
        self.batch_size = 2
        self.num_workers = 2
        
    def create_eval_script(self):
        """Create a fixed evaluation script that handles PyTorch 2.6 checkpoint loading"""
        # Read original main.py
        with open(self.main_script, 'r') as f:
            content = f.read()
        
        # Replace torch.load call to use weights_only=False
        content = content.replace(
            "checkpoint = torch.load(args.resume, map_location='cpu')",
            "checkpoint = torch.load(args.resume, map_location='cpu', weights_only=False)"
        )
        
        # Write to eval script
        with open(self.eval_script, 'w') as f:
            f.write(content)
        
        print(f"✓ Created evaluation script: {self.eval_script}")
    
    def verify_paths(self):
        """Verify all required paths exist"""
        print("=" * 80)
        print("Verifying paths...")
        print("=" * 80)
        
        all_valid = True
        
        # Check Deformable-DETR directory
        if not self.deformable_detr_dir.exists():
            print(f"❌ Deformable-DETR directory not found: {self.deformable_detr_dir}")
            all_valid = False
        else:
            print(f"✓ Deformable-DETR directory: {self.deformable_detr_dir}")
        
        # Check main script
        if not self.main_script.exists():
            print(f"❌ Main script not found: {self.main_script}")
            all_valid = False
        else:
            print(f"✓ Main script: {self.main_script}")
            # Create the fixed eval script
            self.create_eval_script()
        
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
    
    def create_custom_dataset_wrapper(self, dataset_info, output_dir):
        """
        Create a temporary dataset wrapper to make D-DETR use custom test/val split
        This modifies the dataset path structure to match D-DETR expectations
        
        Note: D-DETR's main.py builds both train and val datasets even in eval mode,
        so we need to create both annotation files pointing to our test set.
        """
        # D-DETR expects: coco_path/annotations/instances_{split}.json
        # We need to create a symlink or copy structure
        temp_dataset_dir = output_dir / "temp_dataset"
        temp_dataset_dir.mkdir(parents=True, exist_ok=True)
        
        annotations_dir = temp_dataset_dir / "annotations"
        annotations_dir.mkdir(parents=True, exist_ok=True)
        
        # Get the split we want to evaluate
        split = dataset_info['split']
        
        # Create image directories for both train and val (D-DETR loads both)
        # Both will point to the same test set we want to evaluate
        # Use set to avoid duplicates (e.g., when split='val', we don't want ['train', 'val', 'val'])
        for dir_name in set(['train', 'val', split]):
            images_link = temp_dataset_dir / dir_name
            
            # Remove existing link if present
            if images_link.exists():
                # Use os.path.islink to check for any type of link (symlink/junction)
                if os.path.islink(str(images_link)):
                    images_link.unlink()
                elif images_link.is_dir():
                    shutil.rmtree(images_link)
            
            # Create symbolic link for images
            try:
                images_link.symlink_to(dataset_info['images'], target_is_directory=True)
            except OSError:
                # Fallback: create junction on Windows if symlink fails
                try:
                    import subprocess
                    subprocess.run(['mklink', '/J', str(images_link), str(dataset_info['images'])], 
                                   shell=True, check=True, capture_output=True)
                except:
                    print(f"  Warning: Could not create link for {dir_name}")
                    print(f"  You may need to run as administrator or copy files manually")
        
        # Copy annotations file for both train and val (D-DETR loads both in eval mode)
        # Both point to the same test set we want to evaluate
        for ann_name in ['instances_train.json', 'instances_val.json', f'instances_{split}.json']:
            target_ann = annotations_dir / ann_name
            if not target_ann.exists():  # Avoid duplicate copies
                shutil.copy(dataset_info['annotations'], target_ann)
        
        return temp_dataset_dir
    
    def run_test_case(self, case_name, config):
        """Run a single test case"""
        print("\n" + "=" * 80)
        print(f"Running {case_name}: {config['description']}")
        print("=" * 80)
        print(f"Weights: {config['weights']}")
        print(f"Dataset: {config['dataset']['annotations']}")
        print(f"Output: {config['output_dir']}")
        print()
        
        original_dir = os.getcwd()  # Save at the start
        
        try:
            # Create output directory
            output_dir = config['output_dir']
            output_dir.mkdir(parents=True, exist_ok=True)
            
            # Get number of classes
            num_classes, class_names = self.get_num_classes(config['dataset']['annotations'])
            print(f"Number of classes: {num_classes}")
            print(f"Classes: {class_names[:5]}..." if len(class_names) > 5 else f"Classes: {class_names}")
            print()
            
            # Create custom dataset wrapper
            print("Setting up dataset structure...")
            temp_dataset_dir = self.create_custom_dataset_wrapper(config['dataset'], output_dir)
            print(f"Temporary dataset directory: {temp_dataset_dir}")
            print()
            
            # Build command for evaluation (use fixed eval script)
            cmd = [
                sys.executable,
                str(self.eval_script),  # Use fixed evaluation script with weights_only=False
                '--eval',  # Evaluation mode
                '--resume', str(config['weights']),  # Load checkpoint
                '--coco_path', str(temp_dataset_dir),  # Dataset path
                '--output_dir', str(output_dir),  # Output directory
                '--batch_size', str(self.batch_size),
                '--num_workers', str(self.num_workers),
                '--device', 'cuda',
            ]
            
            # Print command
            print("Command:")
            print(' '.join(cmd))
            print()
            
            # Change to Deformable-DETR directory and run
            original_dir = os.getcwd()
            os.chdir(self.deformable_detr_dir)
            
            # Run evaluation
            print("Running evaluation...")
            print("-" * 80)
            result = subprocess.run(cmd, capture_output=False, text=True)
            
            # Return to original directory
            os.chdir(original_dir)
            
            if result.returncode == 0:
                print("-" * 80)
                print(f"✓ {case_name} completed successfully!")
                
                # Save metadata
                self._save_metadata(case_name, config, num_classes, class_names, output_dir)
                
                # Try to extract and display results
                self._display_results(output_dir)
                
                return True
            else:
                print(f"❌ {case_name} failed with return code {result.returncode}")
                return False
                
        except Exception as e:
            print(f"❌ Error running {case_name}: {str(e)}")
            import traceback
            traceback.print_exc()
            os.chdir(original_dir)
            return False
        finally:
            print()
    
    def _save_metadata(self, case_name, config, num_classes, class_names, output_dir):
        """Save metadata about the test run"""
        metadata = {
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
                'batch_size': self.batch_size,
                'num_workers': self.num_workers
            }
        }
        
        metadata_file = output_dir / 'metadata.json'
        with open(metadata_file, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"Saved metadata to: {metadata_file}")
    
    def _display_results(self, output_dir):
        """Try to extract and display results from log file"""
        log_file = output_dir / "log.txt"
        
        if log_file.exists():
            print("\n" + "=" * 80)
            print("EVALUATION RESULTS")
            print("=" * 80)
            
            # Read last line which should have test results
            with open(log_file, 'r') as f:
                lines = f.readlines()
                if lines:
                    last_line = lines[-1]
                    try:
                        results = json.loads(last_line)
                        
                        # Display key metrics
                        if 'test_coco_eval_bbox' in results:
                            coco_results = results['test_coco_eval_bbox']
                            print(f"AP      (IoU=0.50:0.95): {coco_results[0]:.4f}")
                            print(f"AP50    (IoU=0.50):      {coco_results[1]:.4f}")
                            print(f"AP75    (IoU=0.75):      {coco_results[2]:.4f}")
                            print(f"APs     (small):         {coco_results[3]:.4f}")
                            print(f"APm     (medium):        {coco_results[4]:.4f}")
                            print(f"APl     (large):         {coco_results[5]:.4f}")
                        
                        # Display loss if available
                        if 'test_loss' in results:
                            print(f"\nTest Loss: {results['test_loss']:.4f}")
                        
                    except json.JSONDecodeError:
                        print("Could not parse results from log file")
            
            print("=" * 80)
        else:
            print(f"Note: Log file not found at {log_file}")
    
    def run_all_cases(self):
        """Run all test cases"""
        print("\n")
        print("=" * 80)
        print("DEFORMABLE DETR (D-DETR) FINAL EVALUATION")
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
    
    parser = argparse.ArgumentParser(description='Deformable DETR Final Evaluation')
    parser.add_argument('--case', type=str, default='all',
                        help='Test case to run: Case1, Case2, Case3, Case4, or all (default: all)')
    parser.add_argument('--batch-size', type=int, default=2,
                        help='Batch size (default: 2)')
    parser.add_argument('--num-workers', type=int, default=2,
                        help='Number of data loading workers (default: 2)')
    
    args = parser.parse_args()
    
    # Create evaluator
    evaluator = DeformableDETREvaluator()
    
    # Set custom parameters if provided
    evaluator.batch_size = args.batch_size
    evaluator.num_workers = args.num_workers
    
    # Run test(s)
    if args.case.lower() == 'all':
        success = evaluator.run_all_cases()
    else:
        success = evaluator.run_single_case(args.case)
    
    # Exit with appropriate code
    sys.exit(0 if success else 1)


if __name__ == '__main__':
    main()
