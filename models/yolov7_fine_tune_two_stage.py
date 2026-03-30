import subprocess
from pathlib import Path

# ---- Stage 1 Config ----
NAME_STAGE1       = "birds_fine_tune_stage1"
YOLOV7_DIR        = Path("./yolov7")                                # path to the cloned yolov7 repo
DATA_YAML         = Path("../data/dataset_YOLO_fine_tune_2/birds27.yaml")  # fine-tune dataset yaml
CONFIG            = Path("../data/dataset_YOLO_fine_tune_2/yolov7.yaml")   # config file for fine-tuning
HYP_STAGE1        = Path("../data/dataset_YOLO_fine_tune_2/hyp.yaml")      # stage 1 hyp file
WEIGHTS_INITIAL   = Path("../data/dataset_YOLO_fine_tune_2/best.pt")       # best weights from original training

# Stage 1 Training parameters
IMG_SIZE          = 800                                             
EPOCHS_STAGE1     = 30                                              # stage 1 epochs
BATCH             = 12                                              # set manually; YOLOv7 has no 'auto' batch
DEVICE            = "0"                                             # "0" = first GPU, "cpu" for CPU
WORKERS           = 3                                               # number of data loader workers
CACHE             = "disk"                                          # cache images in 'ram' or on 'disk', or '' to disable

# Stage 1 Backbone freeze control
FREEZE_BACKBONE_STAGE1 = 50                                         # freeze backbone in stage 1

# ---- Stage 2 Config ----
NAME_STAGE2       = "birds_fine_tune_stage2"
HYP_STAGE2        = Path("../data/dataset_YOLO_fine_tune_2/stage2/hyp.yaml")  # stage 2 hyp file
EPOCHS_STAGE2     = 10                                              # stage 2 epochs
FREEZE_BACKBONE_STAGE2 = 0                                          # unfreeze all layers in stage 2

# --------------------

def run_stage1():
    """Run Stage 1: Fine-tuning with frozen backbone"""
    print("=" * 60)
    print("=== STAGE 1: Fine-Tuning with Frozen Backbone ===")
    print("=" * 60)
    print(f"Dataset: {DATA_YAML}")
    print(f"Weights: {WEIGHTS_INITIAL}")
    print(f"Epochs: {EPOCHS_STAGE1}")
    print(f"Image size: {IMG_SIZE}")
    print(f"Batch size: {BATCH}")
    print(f"Freeze backbone: Yes (layers 0-49)")
    print(f"Hyperparameters: {HYP_STAGE1}")
    print()

    # Verify that the weights file exists
    if not WEIGHTS_INITIAL.exists():
        print(f"ERROR: Weights file not found: {WEIGHTS_INITIAL}")
        print("Please ensure the best.pt file exists in the specified location.")
        return False

    # Verify that the data yaml exists
    if not DATA_YAML.exists():
        print(f"ERROR: Data YAML file not found: {DATA_YAML}")
        print("Please ensure the dataset configuration file exists.")
        return False

    # Verify that the hyp yaml exists
    if not HYP_STAGE1.exists():
        print(f"ERROR: Hyperparameter file not found: {HYP_STAGE1}")
        return False

    # Build the training command for Stage 1
    CMD = [
        "python", str(YOLOV7_DIR / "train.py"),
        "--workers", str(WORKERS),
        "--device", DEVICE,
        "--batch-size", str(BATCH),
        "--data", str(DATA_YAML),
        "--img", str(IMG_SIZE),
        "--cache-images", str(CACHE),
        "--cfg", str(CONFIG),
        "--weights", str(WEIGHTS_INITIAL),
        "--epochs", str(EPOCHS_STAGE1),
        "--name", str(NAME_STAGE1),
        "--hyp", str(HYP_STAGE1),
        "--freeze", str(FREEZE_BACKBONE_STAGE1),  # freeze backbone layers
    ]
    
    print("Running Stage 1 command:")
    print(" ".join(CMD))
    print()

    try:
        subprocess.run(CMD, check=True)
        print("\n==> Stage 1 completed successfully!")
        print(f"Results saved to: runs/train/{NAME_STAGE1}")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\nERROR: Stage 1 failed with error code {e.returncode}")
        return False
    except KeyboardInterrupt:
        print("\n\nStage 1 interrupted by user.")
        return False


def run_stage2():
    """Run Stage 2: Fine-tuning with unfrozen backbone"""
    print("\n")
    print("=" * 60)
    print("=== STAGE 2: Fine-Tuning with Unfrozen Backbone ===")
    print("=" * 60)
    
    # Path to best weights from Stage 1
    WEIGHTS_STAGE2 = Path("runs/train") / NAME_STAGE1 / "weights" / "best.pt"
    
    print(f"Dataset: {DATA_YAML}")
    print(f"Weights: {WEIGHTS_STAGE2}")
    print(f"Epochs: {EPOCHS_STAGE2}")
    print(f"Image size: {IMG_SIZE}")
    print(f"Batch size: {BATCH}")
    print(f"Freeze backbone: No (all layers trainable)")
    print(f"Hyperparameters: {HYP_STAGE2}")
    print()

    # Verify that the best weights from Stage 1 exist
    if not WEIGHTS_STAGE2.exists():
        print(f"ERROR: Stage 1 best weights not found: {WEIGHTS_STAGE2}")
        print("Please ensure Stage 1 completed successfully.")
        return False

    # Verify that the stage 2 hyp yaml exists
    if not HYP_STAGE2.exists():
        print(f"ERROR: Stage 2 hyperparameter file not found: {HYP_STAGE2}")
        return False

    # Build the training command for Stage 2
    CMD = [
        "python", str(YOLOV7_DIR / "train.py"),
        "--workers", str(WORKERS),
        "--device", DEVICE,
        "--batch-size", str(BATCH),
        "--data", str(DATA_YAML),
        "--img", str(IMG_SIZE),
        "--cache-images", str(CACHE),
        "--cfg", str(CONFIG),
        "--weights", str(WEIGHTS_STAGE2),
        "--epochs", str(EPOCHS_STAGE2),
        "--name", str(NAME_STAGE2),
        "--hyp", str(HYP_STAGE2),
        "--freeze", str(FREEZE_BACKBONE_STAGE2),  # no freeze - train all layers
    ]
    
    print("Running Stage 2 command:")
    print(" ".join(CMD))
    print()

    try:
        subprocess.run(CMD, check=True)
        print("\n==> Stage 2 completed successfully!")
        print(f"Results saved to: runs/train/{NAME_STAGE2}")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\nERROR: Stage 2 failed with error code {e.returncode}")
        return False
    except KeyboardInterrupt:
        print("\n\nStage 2 interrupted by user.")
        return False


def main():
    print("\n")
    print("=" * 60)
    print("=== YOLOv7 Two-Stage Fine-Tuning ===")
    print("=" * 60)
    print("\nThis script will run two stages of fine-tuning:")
    print("  Stage 1: 30 epochs with frozen backbone (layers 0-49)")
    print("  Stage 2: 10 epochs with all layers trainable")
    print()
    print("Total training time estimate: ~10-15 hours")
    print()
    print("Do you want to continue? (y/n)")
    answer = input().strip().lower()
    if answer != "y":
        print("Two-stage fine-tuning aborted.")
        return

    # Run Stage 1
    stage1_success = run_stage1()
    if not stage1_success:
        print("\n" + "=" * 60)
        print("Two-stage fine-tuning stopped after Stage 1 failure.")
        print("=" * 60)
        return

    # Ask before proceeding to Stage 2
    print("\n")
    print("=" * 60)
    print("Stage 1 completed. Proceed to Stage 2? (y/n)")
    answer = input().strip().lower()
    if answer != "y":
        print("Stage 2 skipped. Two-stage fine-tuning stopped.")
        return

    # Run Stage 2
    stage2_success = run_stage2()
    if not stage2_success:
        print("\n" + "=" * 60)
        print("Two-stage fine-tuning stopped after Stage 2 failure.")
        print("=" * 60)
        return

    # Both stages completed successfully
    print("\n")
    print("=" * 60)
    print("=== TWO-STAGE FINE-TUNING COMPLETED SUCCESSFULLY! ===")
    print("=" * 60)
    print(f"\nStage 1 results: runs/train/{NAME_STAGE1}")
    print(f"Stage 2 results: runs/train/{NAME_STAGE2}")
    print("\nFinal best model: runs/train/{}/weights/best.pt".format(NAME_STAGE2))
    print()


if __name__ == "__main__":
    main()
