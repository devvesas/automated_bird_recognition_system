"""
Deformable DETR Two-Stage Fine-Tuning Script
Fine-tunes on custom COCO format dataset for bird detection
Uses the original Deformable-DETR repository with early stopping

Stage 1: Frozen backbone (LR_BACKBONE=0) - Train detection head only
Stage 2: Unfrozen backbone (LR_BACKBONE>0) - Fine-tune entire model

Usage:
  python fine_tune_d_detr_2_stage.py
"""

import os
import sys
import subprocess
import json
import re
from pathlib import Path
from datetime import datetime

# ================================================================================================
# SHARED CONFIGURATION - Used by both stages
# ================================================================================================
DATASET_ROOT = "D:/workspace/bird_detection/data/dataset_COCO_fine_tune_2"
INITIAL_WEIGHTS = "D:/workspace/bird_detection/data/dataset_COCO_fine_tune_2/checkpoint_best.pth"

BATCH_SIZE = 2
NUM_WORKERS = 2
DEVICE = "cuda"

# Log file for evaluation results
LOG_FILE = "./runs/d_detr_2_stage_training_log.txt"

# Model variant parameters (should match the pre-trained model)
WITH_BOX_REFINE = False  # Set to True if pre-trained model used box refinement
TWO_STAGE = False        # Set to True if pre-trained model was two-stage

# ================================================================================================
# STAGE 1 CONFIGURATION - Frozen Backbone Training (LR_BACKBONE=0)
# ================================================================================================
OUTPUT_DIR_STAGE1 = "./runs/d_detr_fine_tune_stage1_frozen"
EPOCHS_STAGE1 = 30
LR_STAGE1 = 5e-5           # Learning rate for detection head 0.00005
LR_BACKBONE_STAGE1 = 0     # Freeze backbone by setting LR to 0
EARLY_STOPPING_PATIENCE_STAGE1 = 3
DISABLE_EARLY_STOPPING_STAGE1 = False

# ================================================================================================
# STAGE 2 CONFIGURATION - Unfrozen Backbone Fine-Tuning
# ================================================================================================
OUTPUT_DIR_STAGE2 = "./runs/d_detr_fine_tune_stage2_full"
EPOCHS_STAGE2 = 15
LR_STAGE2 = 1e-5           # Lower learning rate for full fine-tuning 0.00001
LR_BACKBONE_STAGE2 = 5e-6  # Unfreeze backbone with small LR 0.000005
EARLY_STOPPING_PATIENCE_STAGE2 = 2  # Stricter patience for stage 2
DISABLE_EARLY_STOPPING_STAGE2 = False

# ================================================================================================


def log_message(log_file, message):
    """Append a message to the log file with timestamp"""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(f"[{timestamp}] {message}\n")


def run_stage(stage_num, output_dir, epochs, lr, lr_backbone, patience, 
              disable_early_stopping, weights_path, log_file, reset_epoch=True):
    """Run a single training stage with logging"""
    
    # Path to Deformable-DETR repository
    deformable_detr_path = Path(__file__).parent / "Deformable-DETR"
    
    if not deformable_detr_path.exists():
        print(f"Error: Deformable-DETR repository not found at {deformable_detr_path}")
        return False, None
    
    # Verify weights exist
    if not Path(weights_path).exists():
        print(f"Error: Weights not found at {weights_path}")
        return False, None
    
    # Ensure log directory exists
    log_path = Path(log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Build command
    cmd = [
        sys.executable,
        str(deformable_detr_path / "main_with_early_stopping.py"),
        "--coco_path", DATASET_ROOT,
        "--output_dir", output_dir,
        "--batch_size", str(BATCH_SIZE),
        "--epochs", str(epochs),
        "--lr", str(lr),
        "--lr_backbone", str(lr_backbone),
        "--num_workers", str(NUM_WORKERS),
        "--device", DEVICE,
        "--early_stopping_patience", str(patience),
        "--resume", weights_path,
    ]
    
    # Reset epoch for fine-tuning
    if reset_epoch:
        cmd.append("--reset_epoch_for_finetuning")
    
    # Add optional flags
    if disable_early_stopping:
        cmd.append("--disable_early_stopping")
    
    if WITH_BOX_REFINE:
        cmd.append("--with_box_refine")
    
    if TWO_STAGE:
        cmd.append("--two_stage")
    
    # Print configuration
    print("")
    print("=" * 80)
    print(f"Stage {stage_num} Configuration")
    print("=" * 80)
    print(f"Dataset Root:        {DATASET_ROOT}")
    print(f"Weights:             {weights_path}")
    print(f"Output Directory:    {output_dir}")
    print(f"Batch Size:          {BATCH_SIZE}")
    print(f"Epochs:              {epochs}")
    print(f"Learning Rate:       {lr}")
    print(f"LR Backbone:         {lr_backbone}" + (" (FROZEN)" if lr_backbone == 0 else ""))
    print(f"Workers:             {NUM_WORKERS}")
    print(f"Device:              {DEVICE}")
    print(f"Early Stop Patience: {patience}")
    print(f"Early Stop Enabled:  {not disable_early_stopping}")
    print(f"Box Refinement:      {WITH_BOX_REFINE}")
    print(f"Two Stage Model:     {TWO_STAGE}")
    print("=" * 80)
    print("")
    print(f"Calling: {' '.join(cmd)}")
    print("=" * 80)
    print("")
    
    # Log stage start
    log_message(log_file, "=" * 70)
    log_message(log_file, f"STAGE {stage_num} STARTED")
    log_message(log_file, f"Output Directory: {output_dir}")
    log_message(log_file, f"LR: {lr}, LR_BACKBONE: {lr_backbone}")
    log_message(log_file, f"Epochs: {epochs}, Patience: {patience}")
    log_message(log_file, "=" * 70)
    
    # Change to Deformable-DETR directory and run
    original_dir = os.getcwd()
    try:
        os.chdir(deformable_detr_path)
        
        # Use Popen to capture output line by line for logging
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            universal_newlines=True
        )
        
        current_epoch = None
        in_eval_section = False
        eval_metrics = {}
        
        # Read output line by line
        for line in process.stdout:
            print(line, end='')  # Print to console
            
            # Parse for epoch information from training lines
            epoch_match = re.search(r'Epoch:\s*\[(\d+)\]', line)
            if epoch_match:
                current_epoch = int(epoch_match.group(1))
            
            # Detect start of evaluation section
            if 'IoU metric: bbox' in line:
                in_eval_section = True
                eval_metrics = {}
            
            # Parse AP/AR metrics during evaluation
            if in_eval_section:
                # Match lines like: Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.723
                ap_match = re.search(r'Average (Precision|Recall)\s+\(A[PR]\)\s+@\[\s*IoU=([^\|]+)\|\s*area=\s*(\w+)\s*\|\s*maxDets=\s*(\d+)\s*\]\s*=\s*([\d.]+)', line)
                if ap_match:
                    metric_type = "AP" if ap_match.group(1) == "Precision" else "AR"
                    iou = ap_match.group(2).strip()
                    area = ap_match.group(3).strip()
                    max_dets = ap_match.group(4)
                    value = float(ap_match.group(5))
                    key = f"{metric_type}@{iou}|{area}|{max_dets}"
                    eval_metrics[key] = value
            
            # Parse BestModelSaver output - marks end of evaluation and contains summary
            best_model_match = re.search(r'\[BestModelSaver\]\s*Epoch\s*(\d+):\s*mAP\s*=\s*([\d.]+),\s*Best\s*=\s*([\d.]+)', line)
            if best_model_match:
                eval_epoch = int(best_model_match.group(1))
                current_map = float(best_model_match.group(2))
                best_map = float(best_model_match.group(3))
                
                # Log evaluation summary
                log_message(log_file, "-" * 50)
                log_message(log_file, f"Stage {stage_num} - Epoch {eval_epoch} Evaluation Results:")
                log_message(log_file, f"  mAP (IoU=0.50:0.95): {current_map:.4f}")
                log_message(log_file, f"  Best mAP so far:     {best_map:.4f}")
                
                # Log key AP values if captured
                if eval_metrics:
                    ap50 = eval_metrics.get('AP@0.50|all|100', None)
                    ap75 = eval_metrics.get('AP@0.75|all|100', None)
                    if ap50 is not None:
                        log_message(log_file, f"  AP@IoU=0.50:         {ap50:.4f}")
                    if ap75 is not None:
                        log_message(log_file, f"  AP@IoU=0.75:         {ap75:.4f}")
                
                log_message(log_file, "-" * 50)
                in_eval_section = False
                eval_metrics = {}
            
            # Parse early stopping messages
            if 'early stopping' in line.lower():
                log_message(log_file, f"Stage {stage_num} - {line.strip()}")
            
            # Parse "No improvement" messages
            if 'No improvement' in line:
                log_message(log_file, f"Stage {stage_num} - {line.strip()}")
        
        process.wait()
        
        if process.returncode != 0:
            raise subprocess.CalledProcessError(process.returncode, cmd)
        
        print("")
        print("=" * 80)
        print(f"Stage {stage_num} completed successfully!")
        print(f"Results saved to: {output_dir}")
        
        log_message(log_file, f"STAGE {stage_num} COMPLETED SUCCESSFULLY")
        
        # Find best checkpoint - output_dir is relative to deformable_detr_path
        best_checkpoint = deformable_detr_path / output_dir / "checkpoint_best.pth"
        if best_checkpoint.exists():
            print(f"Best checkpoint: {best_checkpoint}")
            log_message(log_file, f"Best checkpoint: {best_checkpoint}")
        else:
            # Fall back to last checkpoint
            last_checkpoint = deformable_detr_path / output_dir / "checkpoint.pth"
            if last_checkpoint.exists():
                best_checkpoint = last_checkpoint
                print(f"Last checkpoint: {best_checkpoint}")
                log_message(log_file, f"Last checkpoint: {best_checkpoint}")
            else:
                best_checkpoint = None
        
        print("=" * 80)
        print("")
        
        return True, str(best_checkpoint) if best_checkpoint else None
        
    except subprocess.CalledProcessError as e:
        print("")
        print("=" * 80)
        print(f"Stage {stage_num} failed with exit code: {e.returncode}")
        print("=" * 80)
        print("")
        log_message(log_file, f"STAGE {stage_num} FAILED with exit code: {e.returncode}")
        return False, None
        
    except KeyboardInterrupt:
        print("")
        print("=" * 80)
        print(f"Stage {stage_num} interrupted by user")
        print("=" * 80)
        print("")
        log_message(log_file, f"STAGE {stage_num} INTERRUPTED by user")
        return False, None
        
    finally:
        os.chdir(original_dir)


def main():
    print("")
    print("=" * 80)
    print("Deformable DETR Two-Stage Fine-Tuning")
    print("=" * 80)
    print("")
    print("This script will run two stages of fine-tuning:")
    print("")
    print(f"  Stage 1: {EPOCHS_STAGE1} epochs with FROZEN backbone (LR_BACKBONE=0)")
    print(f"           - Train detection head only")
    print(f"           - LR: {LR_STAGE1}")
    print(f"           - Output: {OUTPUT_DIR_STAGE1}")
    print("")
    print(f"  Stage 2: {EPOCHS_STAGE2} epochs with UNFROZEN backbone")
    print(f"           - Fine-tune entire model")
    print(f"           - LR: {LR_STAGE2}, LR_BACKBONE: {LR_BACKBONE_STAGE2}")
    print(f"           - Output: {OUTPUT_DIR_STAGE2}")
    print("")
    print("=" * 80)
    print("")
    
    # Verify paths
    if not Path(DATASET_ROOT).exists():
        print(f"Error: Dataset not found at {DATASET_ROOT}")
        return 1
    
    if not Path(INITIAL_WEIGHTS).exists():
        print(f"Error: Initial weights not found at {INITIAL_WEIGHTS}")
        return 1
    
    print("Do you want to continue? (y/n)")
    try:
        answer = input().strip().lower()
        if answer != "y":
            print("Two-stage fine-tuning aborted.")
            return 0
    except KeyboardInterrupt:
        print("\nTwo-stage fine-tuning aborted.")
        return 0
    
    # Initialize log file
    log_path = Path(LOG_FILE)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_message(LOG_FILE, "")
    log_message(LOG_FILE, "=" * 70)
    log_message(LOG_FILE, "DEFORMABLE DETR TWO-STAGE FINE-TUNING STARTED")
    log_message(LOG_FILE, "=" * 70)
    log_message(LOG_FILE, f"Dataset: {DATASET_ROOT}")
    log_message(LOG_FILE, f"Initial Weights: {INITIAL_WEIGHTS}")
    log_message(LOG_FILE, f"Stage 1: {EPOCHS_STAGE1} epochs, LR={LR_STAGE1}, LR_BACKBONE={LR_BACKBONE_STAGE1}")
    log_message(LOG_FILE, f"Stage 2: {EPOCHS_STAGE2} epochs, LR={LR_STAGE2}, LR_BACKBONE={LR_BACKBONE_STAGE2}")
    log_message(LOG_FILE, "=" * 70)
    
    # ========================
    # STAGE 1: Frozen Backbone
    # ========================
    print("")
    print("#" * 80)
    print("# STAGE 1: FROZEN BACKBONE TRAINING")
    print("#" * 80)
    
    success, stage1_best = run_stage(
        stage_num=1,
        output_dir=OUTPUT_DIR_STAGE1,
        epochs=EPOCHS_STAGE1,
        lr=LR_STAGE1,
        lr_backbone=LR_BACKBONE_STAGE1,
        patience=EARLY_STOPPING_PATIENCE_STAGE1,
        disable_early_stopping=DISABLE_EARLY_STOPPING_STAGE1,
        weights_path=INITIAL_WEIGHTS,
        log_file=LOG_FILE,
        reset_epoch=True
    )
    
    if not success:
        print("Stage 1 failed. Two-stage fine-tuning stopped.")
        return 1
    
    # Determine weights for Stage 2
    stage2_weights = stage1_best
    if stage2_weights is None or not Path(stage2_weights).exists():
        # Try to find checkpoint in output directory (relative to Deformable-DETR)
        deformable_detr_path = Path(__file__).parent / "Deformable-DETR"
        best_path = deformable_detr_path / OUTPUT_DIR_STAGE1 / "checkpoint_best.pth"
        last_path = deformable_detr_path / OUTPUT_DIR_STAGE1 / "checkpoint.pth"
        
        if best_path.exists():
            stage2_weights = str(best_path)
        elif last_path.exists():
            stage2_weights = str(last_path)
        else:
            print("Error: No checkpoint found from Stage 1")
            print(f"  Looked in: {best_path}")
            return 1
    
    print("")
    print("=" * 80)
    print("Stage 1 completed. Proceed to Stage 2?")
    print(f"Stage 2 will use weights from: {stage2_weights}")
    print("=" * 80)
    print("Continue? (y/n)")
    
    try:
        answer = input().strip().lower()
        if answer != "y":
            print("Stage 2 skipped. Two-stage fine-tuning stopped.")
            print(f"Stage 1 results: {OUTPUT_DIR_STAGE1}")
            return 0
    except KeyboardInterrupt:
        print("\nStage 2 skipped.")
        return 0
    
    # ==========================
    # STAGE 2: Unfrozen Backbone
    # ==========================
    print("")
    print("#" * 80)
    print("# STAGE 2: UNFROZEN BACKBONE FINE-TUNING")
    print("#" * 80)
    
    success, stage2_best = run_stage(
        stage_num=2,
        output_dir=OUTPUT_DIR_STAGE2,
        epochs=EPOCHS_STAGE2,
        lr=LR_STAGE2,
        lr_backbone=LR_BACKBONE_STAGE2,
        patience=EARLY_STOPPING_PATIENCE_STAGE2,
        disable_early_stopping=DISABLE_EARLY_STOPPING_STAGE2,
        weights_path=stage2_weights,
        log_file=LOG_FILE,
        reset_epoch=True
    )
    
    if not success:
        print("Stage 2 failed.")
        print(f"Stage 1 results are still available at: {OUTPUT_DIR_STAGE1}")
        return 1
    
    # ================
    # Final Summary
    # ================
    print("")
    print("=" * 80)
    print("TWO-STAGE FINE-TUNING COMPLETED SUCCESSFULLY!")
    print("=" * 80)
    print("")
    print(f"Stage 1 results (frozen backbone):   {OUTPUT_DIR_STAGE1}")
    print(f"Stage 2 results (unfrozen backbone): {OUTPUT_DIR_STAGE2}")
    print("")
    if stage2_best and Path(stage2_best).exists():
        print(f"Final best model: {stage2_best}")
    else:
        print(f"Final best model: {OUTPUT_DIR_STAGE2}/checkpoint_best.pth")
    print("")
    print(f"Training log saved to: {LOG_FILE}")
    print("=" * 80)
    
    # Log final summary
    log_message(LOG_FILE, "")
    log_message(LOG_FILE, "=" * 70)
    log_message(LOG_FILE, "TWO-STAGE FINE-TUNING COMPLETED SUCCESSFULLY!")
    log_message(LOG_FILE, "=" * 70)
    log_message(LOG_FILE, f"Stage 1 results: {OUTPUT_DIR_STAGE1}")
    log_message(LOG_FILE, f"Stage 2 results: {OUTPUT_DIR_STAGE2}")
    if stage2_best and Path(stage2_best).exists():
        log_message(LOG_FILE, f"Final best model: {stage2_best}")
    log_message(LOG_FILE, "=" * 70)
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
