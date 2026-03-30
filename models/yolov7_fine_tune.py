import subprocess
from pathlib import Path

# ---- Config ----
NAME              = "birds_fine_tune_bathch12_lr0.003_epochs40"  # experiment name
YOLOV7_DIR        = Path("./yolov7")                                # path to the cloned yolov7 repo
DATA_YAML         = Path("../data/dataset_YOLO_fine_tune/birds27.yaml")  # fine-tune dataset yaml
CONFIG            = Path("../data/dataset_YOLO_fine_tune/yolov7.yaml")           # config file for fine-tuning
HYP_CUSTOM        = Path("../data/dataset_YOLO_fine_tune/hyp.yaml")              # optional custom hyp file
WEIGHTS           = Path("../data/dataset_YOLO_fine_tune/best.pt")               # best weights from original training

# Training parameters (same as original training)
IMG_SIZE          = 800                                             
EPOCHS            = 40                                              # default epochs for fine-tuning
BATCH             = 12                                              # set manually; YOLOv7 has no 'auto' batch
DEVICE            = "0"                                             # "0" = first GPU, "cpu" for CPU
WORKERS           = 3                                               # number of data loader workers
CACHE             = "disk"                                          # cache images in 'ram' or on 'disk', or '' to disable

# Backbone freeze control
# 0 = no freeze, 50 = freeze backbone (typical for YOLOv7)
FREEZE_BACKBONE   = 50                                              # set to 50 to freeze backbone, 0 to train all layers

# --------------------

def main():
    print(f"=== YOLOv7 Fine-Tuning ===")
    print(f"Dataset: {DATA_YAML}")
    print(f"Weights: {WEIGHTS}")
    print(f"Epochs: {EPOCHS}")
    print(f"Image size: {IMG_SIZE}")
    print(f"Batch size: {BATCH}")
    print(f"Freeze backbone: {'Yes (layers 0-49)' if FREEZE_BACKBONE == 50 else 'No'}")
    print()

    # Verify that the weights file exists
    if not WEIGHTS.exists():
        print(f"ERROR: Weights file not found: {WEIGHTS}")
        print("Please ensure the best.pt file exists in the specified location.")
        return

    # Verify that the data yaml exists
    if not DATA_YAML.exists():
        print(f"ERROR: Data YAML file not found: {DATA_YAML}")
        print("Please ensure the dataset configuration file exists.")
        return

    print("Starting fine-tuning. Do you want to continue? (y/n)")
    answer = input().strip().lower()
    if answer != "y":
        print("Fine-tuning aborted.")
        return

    # Build the training command
    CMD = [
        "python", str(YOLOV7_DIR / "train.py"),
        "--workers", str(WORKERS),
        "--device", DEVICE,
        "--batch-size", str(BATCH),
        "--data", str(DATA_YAML),
        "--img", str(IMG_SIZE),
        "--cache-images", str(CACHE),
        "--cfg", str(CONFIG),
        "--weights", str(WEIGHTS),
        "--epochs", str(EPOCHS),
        "--name", str(NAME),
        "--hyp", str(HYP_CUSTOM),
        "--freeze", str(FREEZE_BACKBONE),  # freeze backbone layers
    ]
    
    print("\nRunning command:")
    print(" ".join(CMD))
    print()

    try:
        subprocess.run(CMD, check=True)
        print("\n==> Fine-tuning completed successfully!")
        print(f"Results saved to: runs/train/{NAME}")
    except subprocess.CalledProcessError as e:
        print(f"\nERROR: Fine-tuning failed with error code {e.returncode}")
        return
    except KeyboardInterrupt:
        print("\n\nFine-tuning interrupted by user.")
        return

if __name__ == "__main__":
    main()
