"""
Deformable DETR Stage 2 Only Fine-Tuning Script
Runs stage 2 (unfrozen backbone) using checkpoint from stage 1

Usage:
  python fine_tune_d_detr_stage2_only.py
"""

import os
import sys
import subprocess
import json
import re
from pathlib import Path
from datetime import datetime

# ================================================================================================
# CONFIGURATION
# ================================================================================================
DATASET_ROOT = "D:/workspace/bird_detection/data/dataset_COCO_fine_tune_2"

# Stage 1 checkpoint path (from previous run)
STAGE1_CHECKPOINT = "D:/workspace/bird_detection/models/DETR/Deformable-DETR/runs/d_detr_fine_tune_stage1_frozen/checkpoint_best.pth"

BATCH_SIZE = 2
NUM_WORKERS = 2
DEVICE = "cuda"

# Model variant parameters (should match the pre-trained model)
WITH_BOX_REFINE = False
TWO_STAGE = False

# Log file for evaluation results
LOG_FILE = "./runs/d_detr_stage2_only_training_log.txt"

# ================================================================================================
# STAGE 2 CONFIGURATION - Unfrozen Backbone Fine-Tuning
# ================================================================================================
OUTPUT_DIR_STAGE2 = "./runs/d_detr_fine_tune_stage2_full"
EPOCHS_STAGE2 = 15
LR_STAGE2 = 1e-5           # Lower learning rate for full fine-tuning
LR_BACKBONE_STAGE2 = 5e-6  # Unfreeze backbone with small LR
EARLY_STOPPING_PATIENCE_STAGE2 = 2
DISABLE_EARLY_STOPPING_STAGE2 = False

# ================================================================================================


def log_message(log_file, message):
    """Append a message to the log file with timestamp"""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(f"[{timestamp}] {message}\n")


def run_stage2(weights_path):
    """Run stage 2 training with logging"""
    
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
    log_path = Path(LOG_FILE)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Build command
    cmd = [
        sys.executable,
        str(deformable_detr_path / "main_with_early_stopping.py"),
        "--coco_path", DATASET_ROOT,
        "--output_dir", OUTPUT_DIR_STAGE2,
        "--batch_size", str(BATCH_SIZE),
        "--epochs", str(EPOCHS_STAGE2),
        "--lr", str(LR_STAGE2),
        "--lr_backbone", str(LR_BACKBONE_STAGE2),
        "--num_workers", str(NUM_WORKERS),
        "--device", DEVICE,
        "--early_stopping_patience", str(EARLY_STOPPING_PATIENCE_STAGE2),
        "--resume", weights_path,
        "--reset_epoch_for_finetuning",
    ]
    
    if DISABLE_EARLY_STOPPING_STAGE2:
        cmd.append("--disable_early_stopping")
    
    if WITH_BOX_REFINE:
        cmd.append("--with_box_refine")
    
    if TWO_STAGE:
        cmd.append("--two_stage")
    
    # Print configuration
    print("")
    print("=" * 80)
    print("Stage 2 Configuration")
    print("=" * 80)
    print(f"Dataset Root:        {DATASET_ROOT}")
    print(f"Weights:             {weights_path}")
    print(f"Output Directory:    {OUTPUT_DIR_STAGE2}")
    print(f"Batch Size:          {BATCH_SIZE}")
    print(f"Epochs:              {EPOCHS_STAGE2}")
    print(f"Learning Rate:       {LR_STAGE2}")
    print(f"LR Backbone:         {LR_BACKBONE_STAGE2}")
    print(f"Workers:             {NUM_WORKERS}")
    print(f"Device:              {DEVICE}")
    print(f"Early Stop Patience: {EARLY_STOPPING_PATIENCE_STAGE2}")
    print(f"Early Stop Enabled:  {not DISABLE_EARLY_STOPPING_STAGE2}")
    print(f"Box Refinement:      {WITH_BOX_REFINE}")
    print(f"Two Stage Model:     {TWO_STAGE}")
    print("=" * 80)
    print("")
    print(f"Calling: {' '.join(cmd)}")
    print("=" * 80)
    print("")
    
    # Log stage start
    log_message(LOG_FILE, "=" * 70)
    log_message(LOG_FILE, "STAGE 2 (UNFROZEN BACKBONE) STARTED")
    log_message(LOG_FILE, f"Weights: {weights_path}")
    log_message(LOG_FILE, f"Output Directory: {OUTPUT_DIR_STAGE2}")
    log_message(LOG_FILE, f"LR: {LR_STAGE2}, LR_BACKBONE: {LR_BACKBONE_STAGE2}")
    log_message(LOG_FILE, f"Epochs: {EPOCHS_STAGE2}, Patience: {EARLY_STOPPING_PATIENCE_STAGE2}")
    log_message(LOG_FILE, "=" * 70)
    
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
                ap_match = re.search(r'Average (Precision|Recall)\s+\(A[PR]\)\s+@\[\s*IoU=([^\|]+)\|\s*area=\s*(\w+)\s*\|\s*maxDets=\s*(\d+)\s*\]\s*=\s*([\d.]+)', line)
                if ap_match:
                    metric_type = "AP" if ap_match.group(1) == "Precision" else "AR"
                    iou = ap_match.group(2).strip()
                    area = ap_match.group(3).strip()
                    max_dets = ap_match.group(4)
                    value = float(ap_match.group(5))
                    key = f"{metric_type}@{iou}|{area}|{max_dets}"
                    eval_metrics[key] = value
            
            # Parse BestModelSaver output
            best_model_match = re.search(r'\[BestModelSaver\]\s*Epoch\s*(\d+):\s*mAP\s*=\s*([\d.]+),\s*Best\s*=\s*([\d.]+)', line)
            if best_model_match:
                eval_epoch = int(best_model_match.group(1))
                current_map = float(best_model_match.group(2))
                best_map = float(best_model_match.group(3))
                
                # Log evaluation summary
                log_message(LOG_FILE, "-" * 50)
                log_message(LOG_FILE, f"Stage 2 - Epoch {eval_epoch} Evaluation Results:")
                log_message(LOG_FILE, f"  mAP (IoU=0.50:0.95): {current_map:.4f}")
                log_message(LOG_FILE, f"  Best mAP so far:     {best_map:.4f}")
                
                if eval_metrics:
                    ap50 = eval_metrics.get('AP@0.50|all|100', None)
                    ap75 = eval_metrics.get('AP@0.75|all|100', None)
                    if ap50 is not None:
                        log_message(LOG_FILE, f"  AP@IoU=0.50:         {ap50:.4f}")
                    if ap75 is not None:
                        log_message(LOG_FILE, f"  AP@IoU=0.75:         {ap75:.4f}")
                
                log_message(LOG_FILE, "-" * 50)
                in_eval_section = False
                eval_metrics = {}
            
            # Parse early stopping messages
            if 'early stopping' in line.lower():
                log_message(LOG_FILE, f"Stage 2 - {line.strip()}")
            
            # Parse "No improvement" messages
            if 'No improvement' in line:
                log_message(LOG_FILE, f"Stage 2 - {line.strip()}")
        
        process.wait()
        
        if process.returncode != 0:
            raise subprocess.CalledProcessError(process.returncode, cmd)
        
        print("")
        print("=" * 80)
        print("Stage 2 completed successfully!")
        print(f"Results saved to: {OUTPUT_DIR_STAGE2}")
        
        log_message(LOG_FILE, "STAGE 2 COMPLETED SUCCESSFULLY")
        
        # Find best checkpoint
        best_checkpoint = deformable_detr_path / OUTPUT_DIR_STAGE2 / "checkpoint_best.pth"
        if best_checkpoint.exists():
            print(f"Best checkpoint: {best_checkpoint}")
            log_message(LOG_FILE, f"Best checkpoint: {best_checkpoint}")
        else:
            last_checkpoint = deformable_detr_path / OUTPUT_DIR_STAGE2 / "checkpoint.pth"
            if last_checkpoint.exists():
                best_checkpoint = last_checkpoint
                print(f"Last checkpoint: {best_checkpoint}")
                log_message(LOG_FILE, f"Last checkpoint: {best_checkpoint}")
            else:
                best_checkpoint = None
        
        print("=" * 80)
        print("")
        
        return True, str(best_checkpoint) if best_checkpoint else None
        
    except subprocess.CalledProcessError as e:
        print("")
        print("=" * 80)
        print(f"Stage 2 failed with exit code: {e.returncode}")
        print("=" * 80)
        print("")
        log_message(LOG_FILE, f"STAGE 2 FAILED with exit code: {e.returncode}")
        return False, None
        
    except KeyboardInterrupt:
        print("")
        print("=" * 80)
        print("Stage 2 interrupted by user")
        print("=" * 80)
        print("")
        log_message(LOG_FILE, "STAGE 2 INTERRUPTED by user")
        return False, None
        
    finally:
        os.chdir(original_dir)


def main():
    print("")
    print("=" * 80)
    print("Deformable DETR Stage 2 Only - Unfrozen Backbone Fine-Tuning")
    print("=" * 80)
    print("")
    print(f"  Using Stage 1 checkpoint: {STAGE1_CHECKPOINT}")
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
    
    if not Path(STAGE1_CHECKPOINT).exists():
        print(f"Error: Stage 1 checkpoint not found at {STAGE1_CHECKPOINT}")
        return 1
    
    print("Do you want to continue? (y/n)")
    try:
        answer = input().strip().lower()
        if answer != "y":
            print("Stage 2 fine-tuning aborted.")
            return 0
    except KeyboardInterrupt:
        print("\nStage 2 fine-tuning aborted.")
        return 0
    
    # Initialize log file
    log_path = Path(LOG_FILE)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_message(LOG_FILE, "")
    log_message(LOG_FILE, "=" * 70)
    log_message(LOG_FILE, "DEFORMABLE DETR STAGE 2 ONLY FINE-TUNING STARTED")
    log_message(LOG_FILE, "=" * 70)
    log_message(LOG_FILE, f"Dataset: {DATASET_ROOT}")
    log_message(LOG_FILE, f"Stage 1 Checkpoint: {STAGE1_CHECKPOINT}")
    log_message(LOG_FILE, f"Stage 2: {EPOCHS_STAGE2} epochs, LR={LR_STAGE2}, LR_BACKBONE={LR_BACKBONE_STAGE2}")
    log_message(LOG_FILE, "=" * 70)
    
    # Run Stage 2
    print("")
    print("#" * 80)
    print("# STAGE 2: UNFROZEN BACKBONE FINE-TUNING")
    print("#" * 80)
    
    success, stage2_best = run_stage2(STAGE1_CHECKPOINT)
    
    if not success:
        print("Stage 2 failed.")
        return 1
    
    # Final Summary
    print("")
    print("=" * 80)
    print("STAGE 2 FINE-TUNING COMPLETED SUCCESSFULLY!")
    print("=" * 80)
    print("")
    print(f"Results saved to: {OUTPUT_DIR_STAGE2}")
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
    log_message(LOG_FILE, "STAGE 2 FINE-TUNING COMPLETED SUCCESSFULLY!")
    log_message(LOG_FILE, "=" * 70)
    log_message(LOG_FILE, f"Results: {OUTPUT_DIR_STAGE2}")
    if stage2_best and Path(stage2_best).exists():
        log_message(LOG_FILE, f"Final best model: {stage2_best}")
    log_message(LOG_FILE, "=" * 70)
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
