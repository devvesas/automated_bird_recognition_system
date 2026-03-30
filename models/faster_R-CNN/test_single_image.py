"""Test single image to debug class mapping"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import cv2
import numpy as np
from train_faster_rcnn import register_custom_dataset, setup_config, OUTPUT_DIR
from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.engine import DefaultPredictor
from detectron2.config import get_cfg
from detectron2 import model_zoo

# Register dataset
num_classes, categories = register_custom_dataset()
metadata = MetadataCatalog.get("birds_val")
class_names = metadata.thing_classes

print("Class names from metadata:")
for i, name in enumerate(class_names):
    print(f"  {i}: {name}")

# Setup predictor
cfg = get_cfg()
cfg.merge_from_file(model_zoo.get_config_file("COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml"))
cfg.MODEL.ROI_HEADS.NUM_CLASSES = num_classes
cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.05
cfg.INPUT.MIN_SIZE_TEST = 800
cfg.INPUT.MAX_SIZE_TEST = 1333
cfg.MODEL.WEIGHTS = f"{OUTPUT_DIR}/model_final.pth"
cfg.MODEL.DEVICE = "cuda:0"

predictor = DefaultPredictor(cfg)

# Load validation dataset
val_dataset = DatasetCatalog.get("birds_val")

# Find an image with European Goldfinch (class 15)
print("\nLooking for image with European Goldfinch (class 15)...")
for idx, sample in enumerate(val_dataset):
    if 'annotations' not in sample or len(sample['annotations']) == 0:
        continue
    
    for ann in sample['annotations']:
        if ann['category_id'] == 15:  # European Goldfinch
            print(f"\nFound image {idx}: {sample['file_name']}")
            print(f"GT annotations:")
            for a in sample['annotations']:
                print(f"  category_id={a['category_id']}, class={class_names[a['category_id']]}")
            
            # Run prediction
            img = cv2.imread(sample['file_name'])
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            outputs = predictor(img)
            instances = outputs["instances"].to("cpu")
            
            pred_classes = instances.pred_classes.numpy()
            pred_scores = instances.scores.numpy()
            
            print(f"\nPredictions (top 10):")
            for i in range(min(10, len(pred_classes))):
                print(f"  pred_class={pred_classes[i]}, score={pred_scores[i]:.3f}, class_name={class_names[pred_classes[i]]}")
            
            break
    else:
        continue
    break
