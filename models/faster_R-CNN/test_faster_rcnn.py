"""
Faster R-CNN Inference Script
Run detection on test images similar to YOLO detect.py
"""

import os
import cv2
import argparse
import numpy as np
import time
from pathlib import Path
from detectron2.config import get_cfg
from detectron2 import model_zoo
from detectron2.engine import DefaultPredictor
from detectron2.utils.visualizer import Visualizer
from detectron2.data import MetadataCatalog
from detectron2.utils.logger import setup_logger
import logging

# Setup logging
setup_logger()
logger = logging.getLogger("detectron2")

# Default paths
DEFAULT_WEIGHTS = "./runs/faster_rcnn_birds/model_final.pth"
DEFAULT_OUTPUT_DIR = "./runs/detect"
IMG_SIZE_MIN = 800
IMG_SIZE_MAX = 1333


def setup_predictor(weights_path, num_classes, conf_threshold=0.1, nms_threshold=0.5):
    """
    Setup Faster R-CNN predictor
    
    Args:
        weights_path: Path to model weights
        num_classes: Number of classes
        conf_threshold: Confidence threshold for detections
        nms_threshold: NMS threshold for detections
    
    Returns:
        predictor: Detectron2 predictor
        cfg: Configuration
    """
    logger.info(f"Loading model from: {weights_path}")
    
    # Setup config
    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file("COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml"))
    
    # Model configuration
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = num_classes
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = conf_threshold
    cfg.MODEL.ROI_HEADS.NMS_THRESH_TEST = nms_threshold
    cfg.MODEL.WEIGHTS = weights_path
    
    # Image size
    cfg.INPUT.MIN_SIZE_TEST = IMG_SIZE_MIN
    cfg.INPUT.MAX_SIZE_TEST = IMG_SIZE_MAX
    
    # Device
    cfg.MODEL.DEVICE = "cuda"
    
    # Create predictor
    predictor = DefaultPredictor(cfg)
    
    logger.info(f"Model loaded successfully!")
    logger.info(f"Confidence threshold: {conf_threshold}")
    logger.info(f"NMS threshold: {nms_threshold}")
    logger.info(f"Image size: {IMG_SIZE_MIN}-{IMG_SIZE_MAX}")
    
    return predictor, cfg


def get_class_names():
    """
    Get class names from dataset
    Load from COCO annotations to get the class names
    """
    import json
    
    # Try to load from dataset
    dataset_root = r"D:\workspace\bird_detection\data\dataset_COCO"
    ann_file = os.path.join(dataset_root, "annotations", "instances_train.json")
    
    if os.path.exists(ann_file):
        with open(ann_file, 'r') as f:
            data = json.load(f)
            categories = sorted(data['categories'], key=lambda x: x['id'])
            class_names = [cat['name'] for cat in categories]
            num_classes = len(class_names)
            logger.info(f"Loaded {num_classes} classes from dataset")
            return class_names, num_classes
    else:
        logger.warning(f"Could not find annotations file at {ann_file}")
        logger.warning("Using default class names")
        # Return some default - adjust as needed
        return ["bird"], 1


def run_inference(predictor, image_path, class_names, output_dir, save_txt=False):
    """
    Run inference on a single image
    
    Args:
        predictor: Detectron2 predictor
        image_path: Path to input image
        class_names: List of class names
        output_dir: Directory to save results
        save_txt: Whether to save detection results to txt file
        
    Returns:
        inference_time: Time taken for inference in seconds
    """
    logger.info(f"Processing: {image_path}")
    
    # Read image
    img = cv2.imread(image_path)
    if img is None:
        logger.error(f"Failed to load image: {image_path}")
        return None
    
    # Run inference with timing
    t1 = time.time()
    outputs = predictor(img)
    t2 = time.time()
    inference_time = t2 - t1
    
    # Get predictions
    instances = outputs["instances"].to("cpu")
    boxes = instances.pred_boxes.tensor.numpy()
    classes = instances.pred_classes.numpy()
    scores = instances.scores.numpy()
    
    logger.info(f"Detected {len(boxes)} objects")
    logger.info(f"Inference time: {inference_time*1000:.1f}ms")
    
    # Print detections
    for i, (box, cls, score) in enumerate(zip(boxes, classes, scores)):
        class_name = class_names[cls] if cls < len(class_names) else f"class_{cls}"
        logger.info(f"  {i+1}: {class_name} {score:.3f} at {box}")
    
    # Visualize results
    # Create metadata
    metadata = MetadataCatalog.get("custom_dataset")
    metadata.thing_classes = class_names
    
    v = Visualizer(img[:, :, ::-1], metadata=metadata, scale=1.0)
    out = v.draw_instance_predictions(instances)
    result_img = out.get_image()[:, :, ::-1]
    
    # Save result
    os.makedirs(output_dir, exist_ok=True)
    img_name = Path(image_path).name
    output_path = os.path.join(output_dir, img_name)
    cv2.imwrite(output_path, result_img)
    logger.info(f"Saved result to: {output_path}")
    
    # Save txt file if requested (YOLO format)
    if save_txt:
        txt_path = os.path.join(output_dir, Path(image_path).stem + '.txt')
        h, w = img.shape[:2]
        with open(txt_path, 'w') as f:
            for box, cls, score in zip(boxes, classes, scores):
                # Convert to YOLO format: class x_center y_center width height confidence
                x1, y1, x2, y2 = box
                x_center = ((x1 + x2) / 2) / w
                y_center = ((y1 + y2) / 2) / h
                width = (x2 - x1) / w
                height = (y2 - y1) / h
                f.write(f"{int(cls)} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f} {score:.6f}\n")
        logger.info(f"Saved labels to: {txt_path}")
    
    return inference_time


def run_inference_on_folder(predictor, source_path, class_names, output_dir, save_txt=False):
    """
    Run inference on all images in a folder
    
    Args:
        predictor: Detectron2 predictor
        source_path: Path to folder containing images
        class_names: List of class names
        output_dir: Directory to save results
        save_txt: Whether to save detection results to txt files
        
    Returns:
        inference_times: List of inference times for all images
    """
    # Get all image files
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
    image_files = []
    
    for ext in image_extensions:
        image_files.extend(Path(source_path).glob(f'*{ext}'))
        image_files.extend(Path(source_path).glob(f'*{ext.upper()}'))
    
    # Remove duplicates (Windows file system is case-insensitive)
    image_files = list(set(image_files))
    
    if not image_files:
        logger.error(f"No images found in {source_path}")
        return []
    
    logger.info(f"Found {len(image_files)} images")
    
    inference_times = []
    for img_path in image_files:
        inf_time = run_inference(predictor, str(img_path), class_names, output_dir, save_txt)
        if inf_time is not None:
            inference_times.append(inf_time)
    
    return inference_times


def main():
    parser = argparse.ArgumentParser(description='Faster R-CNN Detection')
    parser.add_argument('--weights', type=str, default=DEFAULT_WEIGHTS,
                        help='Path to model weights (default: runs/faster_rcnn_birds/model_final.pth)')
    parser.add_argument('--source', type=str, required=True,
                        help='Path to image file or folder')
    parser.add_argument('--output', type=str, default=DEFAULT_OUTPUT_DIR,
                        help='Output directory (default: runs/detect)')
    parser.add_argument('--conf', type=float, default=0.1,
                        help='Confidence threshold (default: 0.1)')
    parser.add_argument('--nms', type=float, default=0.5,
                        help='NMS threshold (default: 0.5)')
    parser.add_argument('--img-size', type=int, default=800,
                        help='Image size (default: 800)')
    parser.add_argument('--save-txt', action='store_true',
                        help='Save results to *.txt files')
    parser.add_argument('--num-classes', type=int, default=None,
                        help='Number of classes (auto-detected if not specified)')
    
    args = parser.parse_args()
    
    # Update image size
    global IMG_SIZE_MIN, IMG_SIZE_MAX
    IMG_SIZE_MIN = args.img_size
    IMG_SIZE_MAX = int(args.img_size * 1.67)  # Maintain aspect ratio similar to default
    
    # Get class names
    class_names, num_classes = get_class_names()
    
    if args.num_classes is not None:
        num_classes = args.num_classes
        logger.info(f"Using specified num_classes: {num_classes}")
    
    # Setup predictor
    if not os.path.exists(args.weights):
        logger.error(f"Weights file not found: {args.weights}")
        return
    
    predictor, cfg = setup_predictor(args.weights, num_classes, args.conf, args.nms)
    
    # Track timing
    t0 = time.time()
    inference_times = []
    
    # Run inference
    if os.path.isfile(args.source):
        # Single image
        inf_time = run_inference(predictor, args.source, class_names, args.output, args.save_txt)
        if inf_time is not None:
            inference_times.append(inf_time)
    elif os.path.isdir(args.source):
        # Folder of images
        inference_times = run_inference_on_folder(predictor, args.source, class_names, args.output, args.save_txt)
    else:
        logger.error(f"Source not found: {args.source}")
        return
    
    total_time = time.time() - t0
    
    # Print detailed timing statistics
    if len(inference_times) > 0:
        logger.info("Done!")
        
        print('\n' + '='*80)
        print('TIMING STATISTICS')
        print('='*80)
        
        inf_times_ms = np.array(inference_times) * 1000
        num_images = len(inference_times)
        
        print(f'\nProcessed {num_images} images in {total_time:.3f}s ({total_time/num_images:.4f}s per image)')
        print(f'Speed: {num_images/total_time:.2f} FPS\n')
        
        print(f'{"Metric":<25} {"Inference (ms)":>15}')
        print('-'*80)
        print(f'{"Average":<25} {inf_times_ms.mean():>15.2f}')
        print(f'{"Median":<25} {np.median(inf_times_ms):>15.2f}')
        print(f'{"Min":<25} {inf_times_ms.min():>15.2f}')
        print(f'{"Max":<25} {inf_times_ms.max():>15.2f}')
        print(f'{"Std Dev":<25} {inf_times_ms.std():>15.2f}')
        print('='*80)
    else:
        logger.info("Done!")


if __name__ == "__main__":
    main()
