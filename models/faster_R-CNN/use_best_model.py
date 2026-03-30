"""
Example script showing how to use the best saved model

This demonstrates:
1. Loading the best model (instead of final model)
2. Running inference
3. Comparing best vs final model performance
"""

import os
import json
from detectron2.config import get_cfg
from detectron2 import model_zoo
from detectron2.engine import DefaultPredictor
from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.evaluation import COCOEvaluator, inference_on_dataset
from detectron2.data import build_detection_test_loader

# Import dataset registration
from plots import register_custom_dataset


def load_model(checkpoint_path, num_classes, img_size_min=800, img_size_max=1333):
    """Load a model from checkpoint"""
    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file("COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml"))
    
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = num_classes
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.05
    cfg.INPUT.MIN_SIZE_TEST = img_size_min
    cfg.INPUT.MAX_SIZE_TEST = img_size_max
    cfg.MODEL.WEIGHTS = checkpoint_path
    cfg.MODEL.DEVICE = "cuda:0"
    
    return DefaultPredictor(cfg), cfg


def evaluate_model(cfg, dataset_name):
    """Evaluate model on dataset"""
    predictor = DefaultPredictor(cfg)
    evaluator = COCOEvaluator(dataset_name, output_dir=None)
    val_loader = build_detection_test_loader(cfg, dataset_name)
    results = inference_on_dataset(predictor.model, val_loader, evaluator)
    return results


def main():
    # Configuration
    DATASET_ROOT = "D:/workspace/bird_detection/data/dataset_COCO"
    OUTPUT_DIR = "./runs/faster_rcnn_birds"
    
    # Register dataset
    print("Registering dataset...")
    num_classes, categories = register_custom_dataset(DATASET_ROOT)
    print(f"Number of classes: {num_classes}")
    print(f"Classes: {categories}\n")
    
    # Paths to models
    best_model_path = os.path.join(OUTPUT_DIR, "model_best.pth")
    final_model_path = os.path.join(OUTPUT_DIR, "model_final.pth")
    metadata_path = os.path.join(OUTPUT_DIR, "model_best_metadata.json")
    
    # Check which models exist
    has_best = os.path.exists(best_model_path)
    has_final = os.path.exists(final_model_path)
    has_metadata = os.path.exists(metadata_path)
    
    print("=" * 80)
    print("Available Models:")
    print("=" * 80)
    print(f"Best model:  {'✓' if has_best else '✗'} {best_model_path}")
    print(f"Final model: {'✓' if has_final else '✗'} {final_model_path}")
    print()
    
    # Load and display best model metadata
    if has_metadata:
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        
        print("Best Model Metadata:")
        print("-" * 80)
        print(f"  Iteration:  {metadata['iteration']}")
        print(f"  mAP:        {metadata['mAP']:.4f}")
        print(f"  Metric:     {metadata['metric_name']}")
        print()
    
    # Example 1: Load best model for inference
    if has_best:
        print("=" * 80)
        print("Example 1: Loading Best Model")
        print("=" * 80)
        predictor_best, cfg_best = load_model(best_model_path, num_classes)
        print(f"✓ Loaded best model from {best_model_path}")
        print(f"  Ready for inference!")
        print()
        
        # Optionally evaluate
        print("Evaluating best model on validation set...")
        print("(This may take a while...)")
        # Uncomment to run evaluation:
        # results_best = evaluate_model(cfg_best, "birds_val")
        # print(f"Best model mAP: {results_best['bbox']['AP']:.4f}")
    
    # Example 2: Load final model for comparison
    if has_final:
        print("=" * 80)
        print("Example 2: Loading Final Model")
        print("=" * 80)
        predictor_final, cfg_final = load_model(final_model_path, num_classes)
        print(f"✓ Loaded final model from {final_model_path}")
        print(f"  Ready for inference!")
        print()
        
        # Optionally evaluate
        print("Evaluating final model on validation set...")
        print("(This may take a while...)")
        # Uncomment to run evaluation:
        # results_final = evaluate_model(cfg_final, "birds_val")
        # print(f"Final model mAP: {results_final['bbox']['AP']:.4f}")
    
    # Example 3: Quick inference on single image
    if has_best:
        print("=" * 80)
        print("Example 3: Single Image Inference")
        print("=" * 80)
        print("To run inference on a single image:")
        print()
        print("```python")
        print("import cv2")
        print("from detectron2.utils.visualizer import Visualizer, ColorMode")
        print()
        print("# Load image")
        print("img = cv2.imread('path/to/image.jpg')")
        print()
        print("# Run inference")
        print("outputs = predictor_best(img)")
        print()
        print("# Visualize")
        print("metadata = MetadataCatalog.get('birds_val')")
        print("v = Visualizer(img[:, :, ::-1], metadata, scale=1.0)")
        print("v = v.draw_instance_predictions(outputs['instances'].to('cpu'))")
        print("result_img = v.get_image()[:, :, ::-1]")
        print()
        print("# Save")
        print("cv2.imwrite('output.jpg', result_img)")
        print("```")
        print()
    
    print("=" * 80)
    print("Usage Tips:")
    print("=" * 80)
    print("1. Use model_best.pth for production/inference (highest mAP)")
    print("2. Use model_final.pth only if training completed without early stopping")
    print("3. Check model_best_metadata.json for performance metrics")
    print("4. Both models can be loaded identically using load_model()")
    print("=" * 80)


if __name__ == "__main__":
    main()
