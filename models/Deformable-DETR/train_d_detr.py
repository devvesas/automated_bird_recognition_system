"""
Deformable DETR Training Script
Trains on custom COCO format dataset for bird detection
Uses the original Deformable-DETR repository with early stopping

Usage:
  Single GPU:  python train_d_detr.py
  Multi-GPU:   python -m torch.distributed.launch --nproc_per_node=2 train_d_detr.py
"""

import os
import sys
import subprocess
from pathlib import Path

# ================================================================================================
# GLOBAL CONTROL PARAMETERS - Modify these to control training
# ================================================================================================
DATASET_ROOT = "D:/workspace/bird_detection/data/dataset_COCO"
OUTPUT_DIR = "./runs/d_detr_birds"
BATCH_SIZE = 2
EPOCHS = 100
LR = 1e-4 # 2e-4 
LR_BACKBONE = 1e-5 # 2e-5 
NUM_WORKERS = 2
DEVICE = "cuda"

# Early stopping parameters
EARLY_STOPPING_PATIENCE = 5  # Number of epochs with no improvement to wait before stopping
DISABLE_EARLY_STOPPING = False

# Model variant parameters
WITH_BOX_REFINE = False  # Set to True for iterative bounding box refinement
TWO_STAGE = False        # Set to True for two-stage Deformable DETR

# Resume from checkpoint
RESUME_CHECKPOINT = ""   # Path to checkpoint to resume from (empty = start fresh)

# ================================================================================================

def main():
    # Path to Deformable-DETR repository
    deformable_detr_path = Path(__file__).parent / "Deformable-DETR"
    
    if not deformable_detr_path.exists():
        print(f"Error: Deformable-DETR repository not found at {deformable_detr_path}")
        print("Please ensure the Deformable-DETR folder exists with the training code.")
        return 1
    
    # Build command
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
    ]
    
    # Add optional flags
    if DISABLE_EARLY_STOPPING:
        cmd.append("--disable_early_stopping")
    
    if WITH_BOX_REFINE:
        cmd.append("--with_box_refine")
    
    if TWO_STAGE:
        cmd.append("--two_stage")
    
    if RESUME_CHECKPOINT:
        cmd.extend(["--resume", RESUME_CHECKPOINT])
    
    # Print configuration
    print("=" * 80)
    print("Deformable DETR Training Configuration")
    print("=" * 80)
    print(f"Dataset Root:        {DATASET_ROOT}")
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
    if RESUME_CHECKPOINT:
        print(f"Resume From:         {RESUME_CHECKPOINT}")
    print("=" * 80)
    print(f"\nCalling: {' '.join(cmd)}\n")
    print("=" * 80)
    
    # Change to Deformable-DETR directory and run
    original_dir = os.getcwd()
    try:
        os.chdir(deformable_detr_path)
        result = subprocess.run(cmd, check=True)
        return result.returncode
    except subprocess.CalledProcessError as e:
        print(f"\nTraining failed with exit code: {e.returncode}")
        return e.returncode
    except KeyboardInterrupt:
        print("\nTraining interrupted by user")
        return 130
    finally:
        os.chdir(original_dir)


if __name__ == "__main__":
    sys.exit(main())
