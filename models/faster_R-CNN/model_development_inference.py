"""
Model Development Inference Script
Runs inference on feeder evaluation images using three model checkpoints:
  - original    : model_best_orig.pth
  - fine_tune1  : model_best_strategy1.pth
  - fine_tune8  : model_best_fine_tune_9.pth  (fine tune round 8)

Outputs:
  D:\workspace\bird_detection\model_development_evaluation\results\<model_displayname>\
    - <image_name>.jpg   : annotated image with bounding boxes
    - <image_name>.txt   : YOLO-format labels  (cls x_c y_c w h conf)
"""

import os
import cv2
import json
import numpy as np
from pathlib import Path

from detectron2.config import get_cfg
from detectron2 import model_zoo
from detectron2.engine import DefaultPredictor
from detectron2.data import MetadataCatalog
from detectron2.utils.visualizer import Visualizer, ColorMode
from detectron2.utils.logger import setup_logger
import logging

setup_logger()
logger = logging.getLogger("detectron2")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SOURCE_DIR   = r"D:\workspace\bird_detection\model_development_evaluation"
OUTPUT_BASE  = r"D:\workspace\bird_detection\model_development_evaluation\results"
ANN_FILE     = r"D:\workspace\bird_detection\data\dataset_COCO\annotations\instances_train.json"

MODELS = [
    {
        "display_name": "original",
        "weights": r"D:\workspace\bird_detection\data\best_weights\Faster_R-CNN\model_best_orig.pth",
    },
    {
        "display_name": "fine_tune1",
        "weights": r"D:\workspace\bird_detection\data\best_weights\Faster_R-CNN\model_best_strategy1.pth",
    },
    {
        "display_name": "fine_tune8",
        "weights": r"D:\workspace\bird_detection\data\best_weights\Faster_R-CNN\model_best_fine_tune_9.pth",
    },
]

CONF_THRESHOLD   = 0.01
NMS_THRESHOLD    = 0.4
IMG_SIZE_MIN     = 800
IMG_SIZE_MAX     = 1333
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def get_class_names(ann_file: str):
    """Load ordered class names from a COCO annotations file."""
    with open(ann_file, "r") as f:
        data = json.load(f)
    categories = sorted(data["categories"], key=lambda c: c["id"])
    class_names = [c["name"] for c in categories]
    logger.info(f"Loaded {len(class_names)} classes from {ann_file}")
    return class_names


def build_predictor(weights_path: str, num_classes: int) -> DefaultPredictor:
    """Create a Detectron2 predictor for the given weights."""
    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file("COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml"))
    cfg.MODEL.ROI_HEADS.NUM_CLASSES   = num_classes
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = CONF_THRESHOLD
    cfg.MODEL.ROI_HEADS.NMS_THRESH_TEST   = NMS_THRESHOLD
    cfg.MODEL.WEIGHTS                 = weights_path
    cfg.INPUT.MIN_SIZE_TEST           = IMG_SIZE_MIN
    cfg.INPUT.MAX_SIZE_TEST           = IMG_SIZE_MAX
    cfg.MODEL.DEVICE                  = "cuda"
    return DefaultPredictor(cfg)


def collect_images(directory: str):
    """Return sorted list of image paths in directory (non-recursive)."""
    images = []
    for p in Path(directory).iterdir():
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
            images.append(p)
    return sorted(images)


def register_metadata(model_name: str, class_names: list):
    """Register (or re-register) metadata for visualisation."""
    catalog_key = f"dev_eval_{model_name}"
    # Remove stale entry so we can safely re-register between models
    try:
        MetadataCatalog.remove(catalog_key)
    except KeyError:
        pass
    MetadataCatalog.get(catalog_key).set(thing_classes=class_names)
    return catalog_key

import cv2
import torch
from torchvision.ops import nms
from detectron2.data import MetadataCatalog
from detectron2.utils.visualizer import Visualizer, ColorMode

def process_image(predictor, img_path: Path, class_names: list,
                  catalog_key: str, output_dir: Path):
    """Run inference on one image; save annotated image and YOLO label file."""
    img_bgr = cv2.imread(str(img_path))
    if img_bgr is None:
        logger.warning(f"Cannot read image, skipping: {img_path.name}")
        return

    outputs = predictor(img_bgr)
    instances = outputs["instances"].to("cpu")

    # Extra class-agnostic NMS to remove duplicate boxes across classes
    if len(instances) > 0:
        keep = nms(instances.pred_boxes.tensor, instances.scores, 0.3)
        instances = instances[keep]

    boxes   = instances.pred_boxes.tensor.numpy()
    classes = instances.pred_classes.numpy()
    scores  = instances.scores.numpy()

    logger.info(f"  {img_path.name}: {len(boxes)} detection(s)")

    # --- Annotated image ------------------------------------------------
    metadata = MetadataCatalog.get(catalog_key)
    vis = Visualizer(
        img_bgr[:, :, ::-1],
        metadata=metadata,
        scale=1.0,
        instance_mode=ColorMode.IMAGE
    )
    vis_out = vis.draw_instance_predictions(instances)
    result_bgr = vis_out.get_image()[:, :, ::-1]
    cv2.imwrite(str(output_dir / img_path.name), result_bgr)

    # --- YOLO-format label file -----------------------------------------
    h, w = img_bgr.shape[:2]
    txt_path = output_dir / (img_path.stem + ".txt")
    with open(txt_path, "w") as f:
        for box, cls, score in zip(boxes, classes, scores):
            x1, y1, x2, y2 = box
            x_c = ((x1 + x2) / 2) / w
            y_c = ((y1 + y2) / 2) / h
            bw  = (x2 - x1) / w
            bh  = (y2 - y1) / h
            f.write(f"{int(cls)} {x_c:.6f} {y_c:.6f} {bw:.6f} {bh:.6f} {score:.6f}\n")

# def process_image(predictor, img_path: Path, class_names: list,
#                   catalog_key: str, output_dir: Path):
#     """Run inference on one image; save annotated image and YOLO label file."""
#     img_bgr = cv2.imread(str(img_path))
#     if img_bgr is None:
#         logger.warning(f"Cannot read image, skipping: {img_path.name}")
#         return

#     outputs   = predictor(img_bgr)
#     instances = outputs["instances"].to("cpu")

#     boxes   = instances.pred_boxes.tensor.numpy()
#     classes = instances.pred_classes.numpy()
#     scores  = instances.scores.numpy()

#     logger.info(f"  {img_path.name}: {len(boxes)} detection(s)")

#     # --- Annotated image ------------------------------------------------
#     metadata = MetadataCatalog.get(catalog_key)
#     vis = Visualizer(img_bgr[:, :, ::-1], metadata=metadata,
#                      scale=1.0, instance_mode=ColorMode.IMAGE)
#     vis_out  = vis.draw_instance_predictions(instances)
#     result_bgr = vis_out.get_image()[:, :, ::-1]
#     cv2.imwrite(str(output_dir / img_path.name), result_bgr)

#     # --- YOLO-format label file -----------------------------------------
#     h, w = img_bgr.shape[:2]
#     txt_path = output_dir / (img_path.stem + ".txt")
#     with open(txt_path, "w") as f:
#         for box, cls, score in zip(boxes, classes, scores):
#             x1, y1, x2, y2 = box
#             x_c = ((x1 + x2) / 2) / w
#             y_c = ((y1 + y2) / 2) / h
#             bw  = (x2 - x1) / w
#             bh  = (y2 - y1) / h
#             f.write(f"{int(cls)} {x_c:.6f} {y_c:.6f} {bw:.6f} {bh:.6f} {score:.6f}\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    # Verify source directory
    if not os.path.isdir(SOURCE_DIR):
        print(f"ERROR: Source directory not found: {SOURCE_DIR}")
        return

    # Load class names once
    if not os.path.exists(ANN_FILE):
        print(f"ERROR: Annotations file not found: {ANN_FILE}")
        return
    class_names = get_class_names(ANN_FILE)
    num_classes = len(class_names)

    # Collect images
    images = collect_images(SOURCE_DIR)
    if not images:
        print(f"ERROR: No images found in {SOURCE_DIR}")
        return
    print(f"Found {len(images)} image(s) in {SOURCE_DIR}")

    # Run each model
    for model_cfg in MODELS:
        display_name = model_cfg["display_name"]
        weights      = model_cfg["weights"]

        print(f"\n{'='*70}")
        print(f"Model: {display_name}")
        print(f"Weights: {weights}")

        if not os.path.exists(weights):
            print(f"  WARNING: Weights file not found, skipping: {weights}")
            continue

        output_dir = Path(OUTPUT_BASE) / display_name
        output_dir.mkdir(parents=True, exist_ok=True)
        print(f"Output: {output_dir}")

        predictor   = build_predictor(weights, num_classes)
        catalog_key = register_metadata(display_name, class_names)

        for img_path in images:
            process_image(predictor, img_path, class_names, catalog_key, output_dir)

        print(f"  Done — results saved to {output_dir}")

    print(f"\nAll models processed.")


if __name__ == "__main__":
    main()
