"""
Deformable DETR Fine-Tuning Script
Fine-tunes on custom COCO format dataset for bird detection
Uses the original Deformable-DETR repository with early stopping

Usage:
  Single GPU:  python fine_tune_d_detr.py
  Multi-GPU:   python -m torch.distributed.launch --nproc_per_node=2 fine_tune_d_detr.py
"""

import os
import sys
import subprocess
from pathlib import Path

# ================================================================================================
# GLOBAL CONTROL PARAMETERS - Fine-tuning configuration
# ================================================================================================
DATASET_ROOT = "D:/workspace/bird_detection/data/dataset_COCO_fine_tune_2"
OUTPUT_DIR = "./runs/d_detr_fine_tune"
INITIAL_WEIGHTS = "D:/workspace/bird_detection/data/dataset_COCO_fine_tune_2/checkpoint_best.pth"

BATCH_SIZE = 2
EPOCHS = 30
LR = 5e-5           # Lower learning rate for fine-tuning
LR_BACKBONE = 5e-6  # Lower backbone learning rate for fine-tuning
NUM_WORKERS = 2
DEVICE = "cuda"

# Early stopping parameters
EARLY_STOPPING_PATIENCE = 3  # Stricter patience for fine-tuning
DISABLE_EARLY_STOPPING = False

# Model variant parameters (should match the pre-trained model)
WITH_BOX_REFINE = False  # Set to True if pre-trained model used box refinement
TWO_STAGE = False        # Set to True if pre-trained model was two-stage

# ================================================================================================

def main():
    # Path to Deformable-DETR repository
    deformable_detr_path = Path(__file__).parent / "Deformable-DETR"
    
    if not deformable_detr_path.exists():
        print(f"Error: Deformable-DETR repository not found at {deformable_detr_path}")
        print("Please ensure the Deformable-DETR folder exists with the training code.")
        return 1
    
    # Verify initial weights exist
    if not Path(INITIAL_WEIGHTS).exists():
        print(f"Error: Initial weights not found at {INITIAL_WEIGHTS}")
        print("Please ensure the checkpoint file exists.")
        return 1
    
    # Verify dataset exists
    if not Path(DATASET_ROOT).exists():
        print(f"Error: Dataset not found at {DATASET_ROOT}")
        print("Please ensure the dataset directory exists.")
        return 1
    
    # Build command
    # Use --reset_epoch_for_finetuning to load weights but start training from epoch 0
    cmd = [
        sys.executable,
        str(deformable_detr_path / "main_with_early_stopping.py"),
        "--coco_path", DATASET_ROOT,
        "--output_dir", OUTPUT_DIR,
        "--batch_size", str(BATCH_SIZE),
        "--epochs", str(EPOCHS),
        "--lr", str(LR),
        "--lr_backbone", str(LR_BACKBONE),
        "--num_workers", str(NUM_WORKERS),
        "--device", DEVICE,
        "--early_stopping_patience", str(EARLY_STOPPING_PATIENCE),
        "--resume", INITIAL_WEIGHTS,  # Load pre-trained weights
        "--reset_epoch_for_finetuning",  # Reset epoch counter to start from 0
    ]
    
    # Add optional flags
    if DISABLE_EARLY_STOPPING:
        cmd.append("--disable_early_stopping")
    
    if WITH_BOX_REFINE:
        cmd.append("--with_box_refine")
    
    if TWO_STAGE:
        cmd.append("--two_stage")
    
    # Print configuration
    print("")
    print("=" * 80)
    print("Deformable DETR Fine-Tuning Configuration")
    print("=" * 80)
    print(f"Dataset Root:        {DATASET_ROOT}")
    print(f"Initial Weights:     {INITIAL_WEIGHTS}")
    print(f"Output Directory:    {OUTPUT_DIR}")
    print(f"Batch Size:          {BATCH_SIZE}")
    print(f"Epochs:              {EPOCHS}")
    print(f"Learning Rate:       {LR}")
    print(f"LR Backbone:         {LR_BACKBONE}")
    print(f"Workers:             {NUM_WORKERS}")
    print(f"Device:              {DEVICE}")
    print(f"Early Stop Patience: {EARLY_STOPPING_PATIENCE}")
    print(f"Early Stop Enabled:  {not DISABLE_EARLY_STOPPING}")
    print(f"Box Refinement:      {WITH_BOX_REFINE}")
    print(f"Two Stage:           {TWO_STAGE}")
    print("=" * 80)
    print("")
    print("This will fine-tune the model on the new dataset.")
    print("Do you want to continue? (y/n)")
    
    # Confirmation
    try:
        answer = input().strip().lower()
        if answer != "y":
            print("Fine-tuning aborted.")
            return 0
    except KeyboardInterrupt:
        print("\nFine-tuning aborted.")
        return 0
    
    print("")
    print("=" * 80)
    print(f"Calling: {' '.join(cmd)}")
    print("=" * 80)
    print("")
    
    # Change to Deformable-DETR directory and run
    original_dir = os.getcwd()
    try:
        os.chdir(deformable_detr_path)
        result = subprocess.run(cmd, check=True)
        
        print("")
        print("=" * 80)
        print("Fine-tuning completed successfully!")
        print(f"Results saved to: {OUTPUT_DIR}")
        print(f"Best checkpoint: {OUTPUT_DIR}/checkpoint_best.pth")
        print("=" * 80)
        print("")
        
        return result.returncode
        
    except subprocess.CalledProcessError as e:
        print("")
        print("=" * 80)
        print(f"Fine-tuning failed with exit code: {e.returncode}")
        print("=" * 80)
        print("")
        return e.returncode
        
    except KeyboardInterrupt:
        print("")
        print("=" * 80)
        print("Fine-tuning interrupted by user")
        print("=" * 80)
        print("")
        return 130
        
    finally:
        os.chdir(original_dir)


if __name__ == "__main__":
    sys.exit(main())
