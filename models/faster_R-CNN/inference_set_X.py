"""
Faster R-CNN inference on feeder set5 images.
Outputs YOLO-format label files into the specified labels directory.
"""

import os
import cv2
import json
import numpy as np
import time
from pathlib import Path
from detectron2.config import get_cfg
from detectron2 import model_zoo
from detectron2.engine import DefaultPredictor
from detectron2.utils.logger import setup_logger
import logging

setup_logger()
logger = logging.getLogger("detectron2")

# --- Configuration ---
WEIGHTS = r"D:\workspace\bird_detection\data_source_post\feeder\set9\model_best.pth"
SOURCE_DIR = r"D:\workspace\bird_detection\data_source_post\feeder\set9\images\train"
OUTPUT_DIR = r"D:\workspace\bird_detection\data_source_post\feeder\set9\labels\train"
CONF_THRESHOLD = 0.7
NMS_THRESHOLD = 0.5
IMG_SIZE_MIN = 800
IMG_SIZE_MAX = 1333
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}


def get_class_names():
    """Load class names from COCO annotations."""
    ann_file = r"D:\workspace\bird_detection\data\dataset_COCO\annotations\instances_train.json"
    if os.path.exists(ann_file):
        with open(ann_file, 'r') as f:
            data = json.load(f)
            categories = sorted(data['categories'], key=lambda x: x['id'])
            class_names = [cat['name'] for cat in categories]
            logger.info(f"Loaded {len(class_names)} classes from dataset")
            return class_names, len(class_names)
    else:
        raise FileNotFoundError(f"Annotations not found: {ann_file}")


def setup_predictor(weights_path, num_classes):
    """Create Detectron2 predictor."""
    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file("COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml"))
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = num_classes
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = CONF_THRESHOLD
    cfg.MODEL.ROI_HEADS.NMS_THRESH_TEST = NMS_THRESHOLD
    cfg.MODEL.WEIGHTS = weights_path
    cfg.INPUT.MIN_SIZE_TEST = IMG_SIZE_MIN
    cfg.INPUT.MAX_SIZE_TEST = IMG_SIZE_MAX
    cfg.MODEL.DEVICE = "cuda"
    return DefaultPredictor(cfg)


def main():
    class_names, num_classes = get_class_names()
    predictor = setup_predictor(WEIGHTS, num_classes)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Collect image files
    image_files = []
    for ext in IMAGE_EXTENSIONS:
        image_files.extend(Path(SOURCE_DIR).glob(f'*{ext}'))
        image_files.extend(Path(SOURCE_DIR).glob(f'*{ext.upper()}'))
    image_files = sorted(set(image_files))

    if not image_files:
        logger.error(f"No images found in {SOURCE_DIR}")
        return

    logger.info(f"Found {len(image_files)} images, confidence threshold: {CONF_THRESHOLD}")

    total_detections = 0
    for img_path in image_files:
        img = cv2.imread(str(img_path))
        if img is None:
            logger.warning(f"Skipping unreadable image: {img_path.name}")
            continue

        outputs = predictor(img)
        instances = outputs["instances"].to("cpu")
        boxes = instances.pred_boxes.tensor.numpy()
        classes = instances.pred_classes.numpy()
        scores = instances.scores.numpy()

        h, w = img.shape[:2]
        txt_path = os.path.join(OUTPUT_DIR, img_path.stem + '.txt')
        with open(txt_path, 'w') as f:
            for box, cls, score in zip(boxes, classes, scores):
                x1, y1, x2, y2 = box
                x_center = ((x1 + x2) / 2) / w
                y_center = ((y1 + y2) / 2) / h
                bw = (x2 - x1) / w
                bh = (y2 - y1) / h
                f.write(f"{int(cls)} {x_center:.6f} {y_center:.6f} {bw:.6f} {bh:.6f}\n")

        total_detections += len(boxes)
        logger.info(f"{img_path.name}: {len(boxes)} detections")

    logger.info(f"Done — {len(image_files)} images, {total_detections} total detections")
    logger.info(f"Labels saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
