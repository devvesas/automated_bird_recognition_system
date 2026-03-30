import subprocess
from pathlib import Path

# ---- Config ----
NAME              = "birds_28_800" 
YOLOV7_DIR        = Path("./yolov7")                                # path to the cloned yolov7 repo
DATA_YAML         = Path("../data/dataset_YOLO/birds27.yaml")            # your dataset yaml (YOLO layout)
CONFIG            = Path("../data/dataset_YOLO/yolov7.yaml")             # Modified config file for birds27
HYP_CUSTOM        = Path("../data/dataset_YOLO/hyp.yaml")                # optional custom hyp file
OPT_FILE          = Path("runs/train/" + NAME + "/opt.yaml")                # optional custom opt file                                    # save to project/name
WEIGHTS           = "yolov7.pt"                                     # starting checkpoint
IMG_SIZE          = 800                                             
EPOCHS            = 100
EPOCHS_INCREMENT  = 100
FINAL_TARGET_EPOCHS = 100                                           # total epochs for LR scheduler consistency
BATCH             = 7                                              # set manually; YOLOv7 has no 'auto' batch
DEVICE            = "0"                                             # "0" = first GPU, "cpu" for CPU
WORKERS           = 3                                               # number of data loader workers
# Augs: YOLOv7 controls Mosaic/Mixup via hyp file; we’ll use default hyp and a flag
CACHE = "disk"                                               # cache images in 'ram' or on 'disk', or '' to disable

RUN_DIR         = Path("runs/train") / NAME
LAST_CKPT       = RUN_DIR / "weights/last.pt"

# --------------------

# Optional: use a custom hyp file to reduce/disable mosaic in last epochs.
# YOLOv7 doesn’t have a built-in "close_mosaic" flag like YOLOv8.
# Quick workaround: train full, then fine-tune last N epochs with --no-mosaic --no-mixup.

def read_epochs_file(path_str="runs/train/" + NAME + "/EPOCHS_SO_FAR.txt"):
    p = Path(path_str)
    if not p.exists():
        print(f"Not found: {p}")
        return None
    try:
        content = p.read_text(encoding="utf-8", errors="replace").strip()
        print(content if content else "(file is empty)")
        return content
    except Exception as e:
        print(f"Couldn't read {p}: {e}")
        return None

def write_epochs_file(epochs, path_str="runs/train/" + NAME + "/EPOCHS_SO_FAR.txt"):
    p = Path(path_str)
    try:
        p.parent.mkdir(parents=True, exist_ok=True)  # ensure directory exists
        p.write_text(str(epochs), encoding="utf-8")
        print(f"Wrote {epochs} to {p}")
    except Exception as e:
        print(f"Couldn't write to {p}: {e}")

def pump_up_epochs_in_yaml(yaml_path, new_epochs):
    p = Path(OPT_FILE)
    if not p.exists():
        print(f"YAML file not found: {p}")
        return False
    try:
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        with p.open('w', encoding="utf-8") as f:
            for line in lines:
                if line.strip().startswith('epochs:'):
                    f.write(f'epochs: {new_epochs}\n')
                else:
                    f.write(line + '\n')
        print(f"Updated epochs to {new_epochs} in {p}")
        return True
    except Exception as e:
        print(f"Couldn't update {p}: {e}")
        return False



def main():
    #main training with default augmentations
    EPOCHS_TO_RUN = 100

    print("Twenty-five epochs takes approx. 7.5 hours.")
    print("Training 25 epochs do you want to continue? (y/n)")
    answer = input().strip().lower()
    if answer != "y":
        print("Training aborted.")
        return

    # check if runs/train/birds_28 contains the EPOCHS_SO_FAR.txt file
    epochs_so_far = read_epochs_file()
    print(f"Epochs so far: {epochs_so_far}")

    if epochs_so_far is not None:
        
        # increment epochs to run in yaml file
        pump_up_epochs_in_yaml(OPT_FILE, int(epochs_so_far) + EPOCHS_INCREMENT)

        CMD_TO_USE = [
            "python", str(YOLOV7_DIR / "train.py"),
            "--resume", str(LAST_CKPT),
            "--name", str(NAME),
            "--set_start_epoch", epochs_so_far,  # new arg to set start epoch
            "--final-target-epochs", str(FINAL_TARGET_EPOCHS),  # consistent LR scheduler
            "--hyp", str(HYP_CUSTOM),  # Use same hyperparameters as first run
        ]
            
    else:
        CMD_TO_USE = [
            "python", str(YOLOV7_DIR / "train.py"),
            "--workers", str(WORKERS),
            "--device", DEVICE,
            "--batch-size", str(BATCH),
            "--data", str(DATA_YAML),
            "--img", str(IMG_SIZE),
            "--cache-images", str(CACHE),
            "--cfg", str(CONFIG),
            "--weights", WEIGHTS,
            "--epochs", str(EPOCHS_TO_RUN),
            "--final-target-epochs", str(FINAL_TARGET_EPOCHS),  # consistent LR scheduler
            "--name", str(NAME),
            "--hyp", str(HYP_CUSTOM),
        ]
    
    
    print(f"Training to total of {EPOCHS_TO_RUN} epochs.")
    print("Running command:")
    print(" ".join(CMD_TO_USE))

    print("==> Training ten more epochs")
    subprocess.run(CMD_TO_USE, check=True)
    if epochs_so_far is not None:
        write_epochs_file(int(epochs_so_far) + EPOCHS_INCREMENT)
    else:
        write_epochs_file(EPOCHS_TO_RUN)

if __name__ == "__main__":
    main()