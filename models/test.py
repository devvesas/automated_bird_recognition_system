# bump_epochs_in_ckpt.py
import sys
from pathlib import Path
import torch
from types import SimpleNamespace

# 1) Make YOLOv7 importable while unpickling
YOLOV7_DIR = Path(r"D:/workspace/bird_detection/models/yolov7")
sys.path.insert(0, str(YOLOV7_DIR.resolve()))

# 2) Your checkpoint and new TOTAL epochs
ckpt_path = Path(r"D:/workspace/bird_detection/models/runs/train/birds_28/weights/last.pt")
NEW_TOTAL = 20  # 30, 40, 100, ...

# 3) Load FULL checkpoint (need metadata)
ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

# 4) Ensure ckpt['opt'].epochs exists and is bumped
opt = ckpt.get("opt")
old_total = None
if opt is None:
    opt = SimpleNamespace()
    ckpt["opt"] = opt
    setattr(opt, "epochs", NEW_TOTAL)
elif isinstance(opt, dict):
    old_total = opt.get("epochs", None)
    opt["epochs"] = NEW_TOTAL
else:  # argparse.Namespace / SimpleNamespace
    old_total = getattr(opt, "epochs", None)
    setattr(opt, "epochs", NEW_TOTAL)

#torch.save(ckpt, ckpt_path)
print(f"Updated opt.epochs: {old_total} -> {NEW_TOTAL}")
print(f"Current ckpt['epoch'] (last finished): {ckpt.get('epoch')}")