"""
Faster R-CNN Fine-Tuning Script using Detectron2
Fine-tunes on custom COCO format dataset for bird detection

Usage:
  python fine_tune_x.py
"""

import os
import json
import sys
import torch
from pathlib import Path
from detectron2 import model_zoo
from detectron2.config import get_cfg
from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.engine import DefaultTrainer, DefaultPredictor
from detectron2.evaluation import COCOEvaluator, inference_on_dataset
from detectron2.data import build_detection_test_loader
from detectron2.utils.logger import setup_logger
import logging

# Import custom hooks from training script
from train_faster_rcnn import BestCheckpointSaver, PerClassAPRecorder, EarlyStoppingException, CocoTrainer

# ================================================================================================
# SHARED CONFIGURATION - Used by both stages
# ================================================================================================
IMG_SIZE_MIN      = 800                                             # Minimum input image size
IMG_SIZE_MAX      = 1333                                            # Maximum input image size
BATCH             = 4                                               # Images per batch
DEVICE            = "0"                                             # GPU device ID: "0", "1", etc. or "cpu"
WORKERS           = 3                                               # Number of dataloader workers
DATASET_ROOT      = "D:/workspace/bird_detection/data/dataset_COCO_fine_tune_9"  # Fine-tune dataset root
WEIGHTS_INITIAL   = "D:/workspace/bird_detection/data/dataset_COCO_fine_tune_9/model_best.pth"  # Initial weights

# ================================================================================================
# TRAINING CONFIGURATION
# ================================================================================================
RUN_NAME                 = "Fine_Tune_9"                            # Name for this training run
BASE_LR                  = 0.0003                                   # Learning rate
MAX_ITER                 = 32964                                    # Total iterations (12 epochs)
EVAL_PERIOD              = 2747                                      # Evaluate every N iterations (1 epoch)
CHECKPOINT_PERIOD        = 2747                                      # Save checkpoint every N iterations (1 epoch)
EARLY_STOPPING_PATIENCE  = 6                                        # Patience for early stopping
EARLY_STOPPING_ENABLED   = True                                     # Enable early stopping
FREEZE_BACKBONE          = False                                    # Freeze backbone
BACKBONE_FREEZE_LEVEL    = 0

# Setup logger
setup_logger()
logger = logging.getLogger("detectron2")


def setup_config(num_classes, images_per_epoch):
    """Setup Detectron2 config for fine-tuning"""
    cfg = get_cfg()
    
    # Load base Faster R-CNN model config
    cfg.merge_from_file(model_zoo.get_config_file("COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml"))
    
    # Dataset configuration
    cfg.DATASETS.TRAIN = ("birds_fine_tune_train",)
    cfg.DATASETS.TEST = ("birds_fine_tune_val",)
    cfg.DATALOADER.NUM_WORKERS = WORKERS
    
    # Image size configuration
    cfg.INPUT.MIN_SIZE_TRAIN = (IMG_SIZE_MIN,)
    cfg.INPUT.MAX_SIZE_TRAIN = IMG_SIZE_MAX
    cfg.INPUT.MIN_SIZE_TEST = IMG_SIZE_MIN
    cfg.INPUT.MAX_SIZE_TEST = IMG_SIZE_MAX
    
    # Model configuration
    cfg.MODEL.WEIGHTS = str(WEIGHTS_INITIAL)  # Start from pretrained model
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = num_classes
    cfg.MODEL.ROI_HEADS.BATCH_SIZE_PER_IMAGE = 512
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.05
    
    # Freeze backbone
    if BACKBONE_FREEZE_LEVEL > 0:
        cfg.MODEL.BACKBONE.FREEZE_AT = BACKBONE_FREEZE_LEVEL  # Freeze backbone layers up to specified level
        logger.info(f"Backbone frozen (FREEZE_AT={BACKBONE_FREEZE_LEVEL})")
    
    # Device configuration
    cfg.MODEL.DEVICE = "cpu" if DEVICE == "cpu" else f"cuda:{DEVICE}"
    
    # Calculate equivalent epochs
    iters_per_epoch = max(1, images_per_epoch // BATCH)
    equivalent_epochs = MAX_ITER / iters_per_epoch if iters_per_epoch > 0 else 0
    
    # Training configuration
    cfg.SOLVER.IMS_PER_BATCH = BATCH
    cfg.SOLVER.BASE_LR = BASE_LR
    cfg.SOLVER.MAX_ITER = MAX_ITER
    cfg.SOLVER.STEPS = (int(MAX_ITER * 0.7), int(MAX_ITER * 0.9))
    cfg.SOLVER.GAMMA = 0.1
    cfg.SOLVER.WARMUP_ITERS = min(1000, MAX_ITER // 10)
    cfg.SOLVER.CHECKPOINT_PERIOD = min(CHECKPOINT_PERIOD, MAX_ITER)
    
    # Validation configuration
    cfg.TEST.EVAL_PERIOD = min(EVAL_PERIOD, MAX_ITER)
    
    # Output configuration
    cfg.OUTPUT_DIR = os.path.join("runs", RUN_NAME)
    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
    
    return cfg, iters_per_epoch, equivalent_epochs




class FineTuneTrainer(CocoTrainer):
    """Custom trainer for fine-tuning"""
    
    def build_hooks(self):
        """Build hooks including best checkpoint saver and AP recorder"""
        # Get default hooks from DefaultTrainer
        hooks = DefaultTrainer.build_hooks(self)
        
        # Add per-class AP recorder hook
        if self.cfg.TEST.EVAL_PERIOD > 0:
            metadata = MetadataCatalog.get(self.cfg.DATASETS.TEST[0])
            class_names = metadata.thing_classes if hasattr(metadata, 'thing_classes') else []
            
            hooks.insert(-1, PerClassAPRecorder(
                eval_period=self.cfg.TEST.EVAL_PERIOD,
                output_dir=self.cfg.OUTPUT_DIR,
                class_names=class_names
            ))
        
        # Add best checkpoint saver hook
        if self.cfg.TEST.EVAL_PERIOD > 0:
            hooks.insert(-1, BestCheckpointSaver(
                eval_period=self.cfg.TEST.EVAL_PERIOD,
                checkpointer=self.checkpointer,
                val_dataset_name=self.cfg.DATASETS.TEST[0],
                patience=EARLY_STOPPING_PATIENCE,
                enabled=EARLY_STOPPING_ENABLED
            ))
        
        return hooks





def register_fine_tune_dataset():
    """Register fine-tuning COCO dataset"""
    from plots import load_coco_json
    
    # Register training dataset
    DatasetCatalog.register(
        "birds_fine_tune_train",
        lambda: load_coco_json(
            os.path.join(DATASET_ROOT, "annotations", "instances_train.json"),
            os.path.join(DATASET_ROOT, "train"),
            "birds_fine_tune_train"
        )
    )
    
    # Register validation dataset
    DatasetCatalog.register(
        "birds_fine_tune_val",
        lambda: load_coco_json(
            os.path.join(DATASET_ROOT, "annotations", "instances_val.json"),
            os.path.join(DATASET_ROOT, "val"),
            "birds_fine_tune_val"
        )
    )
    
    # Load categories from the annotation file
    annotations_path = os.path.join(DATASET_ROOT, "annotations", "instances_train.json")
    if not os.path.exists(annotations_path):
        logger.error(f"Annotations file not found: {annotations_path}")
        raise FileNotFoundError(f"Cannot find annotations: {annotations_path}")
    
    with open(annotations_path, 'r') as f:
        coco_data = json.load(f)
        categories_sorted = sorted(coco_data['categories'], key=lambda x: x['id'])
        categories = [cat['name'] for cat in categories_sorted]
        num_classes = len(categories)
    
    # Set metadata
    MetadataCatalog.get("birds_fine_tune_train").set(thing_classes=categories)
    MetadataCatalog.get("birds_fine_tune_val").set(thing_classes=categories)
    
    logger.info(f"Registered fine-tuning dataset with {num_classes} classes")
    logger.info(f"Class names: {categories}")
    
    return num_classes, categories


def run_baseline_evaluation(num_classes, num_train_images):
    """Run inference on the validation set with the initial weights to establish a baseline."""
    logger.info("")
    logger.info("=" * 80)
    logger.info("Baseline Evaluation (before fine-tuning)")
    logger.info("=" * 80)

    cfg, iters_per_epoch, _ = setup_config(num_classes, num_train_images)

    # Verify initial weights exist
    if not os.path.exists(WEIGHTS_INITIAL):
        logger.error(f"Initial weights not found: {WEIGHTS_INITIAL}")
        raise FileNotFoundError(f"Cannot find initial weights: {WEIGHTS_INITIAL}")

    logger.info(f"Evaluating weights: {WEIGHTS_INITIAL}")
    logger.info(f"Validation dataset: birds_fine_tune_val")
    logger.info("")

    predictor = DefaultPredictor(cfg)
    evaluator = COCOEvaluator("birds_fine_tune_val", output_dir=os.path.join(cfg.OUTPUT_DIR, "baseline_inference"), distributed=False)
    val_loader = build_detection_test_loader(cfg, "birds_fine_tune_val")

    results = inference_on_dataset(predictor.model, val_loader, evaluator)

    # Log results
    logger.info("")
    logger.info("Baseline Results:")
    logger.info("-" * 80)
    if "bbox" in results:
        logger.info(f"  mAP:   {results['bbox']['AP']:.4f}")
        logger.info(f"  AP50:  {results['bbox']['AP50']:.4f}")
        logger.info(f"  AP75:  {results['bbox']['AP75']:.4f}")
    logger.info("-" * 80)
    logger.info("")

    return results


def run_training(num_classes, num_train_images):
    """Run fine-tuning"""
    logger.info("")
    logger.info("=" * 80)
    logger.info("Fine-Tuning")
    logger.info("=" * 80)
    
    # Setup configuration
    cfg, iters_per_epoch, equivalent_epochs = setup_config(num_classes, num_train_images)
    
    # Log configuration
    logger.info("")
    logger.info("Configuration:")
    logger.info("-" * 80)
    logger.info(f"  Dataset root:         {DATASET_ROOT}")
    logger.info(f"  Initial weights:      {WEIGHTS_INITIAL}")
    logger.info(f"  Output directory:     {cfg.OUTPUT_DIR}")
    logger.info(f"  Number of classes:    {num_classes}")
    logger.info(f"  Training images:      {num_train_images}")
    logger.info(f"  Image size:           {IMG_SIZE_MIN}-{IMG_SIZE_MAX}")
    logger.info(f"  Batch size:           {BATCH}")
    logger.info("")
    logger.info(f"  Backbone frozen:      {FREEZE_BACKBONE}")
    logger.info(f"  Total iterations:     {MAX_ITER}")
    logger.info(f"  Iterations per epoch: {iters_per_epoch}")
    logger.info(f"  Equivalent epochs:    {equivalent_epochs:.2f}")
    logger.info("")
    logger.info(f"  Base learning rate:   {cfg.SOLVER.BASE_LR}")
    logger.info(f"  Device:               {cfg.MODEL.DEVICE}")
    logger.info(f"  Workers:              {WORKERS}")
    logger.info(f"  Eval period:          {cfg.TEST.EVAL_PERIOD} iterations")
    logger.info(f"  Checkpoint period:    {cfg.SOLVER.CHECKPOINT_PERIOD} iterations")
    logger.info("")
    logger.info(f"  Early stopping:       {'Enabled' if EARLY_STOPPING_ENABLED else 'Disabled'}")
    if EARLY_STOPPING_ENABLED:
        logger.info(f"  Patience:             {EARLY_STOPPING_PATIENCE} evaluations")
    logger.info("-" * 80)
    logger.info("")
    
    # Verify initial weights exist
    if not os.path.exists(WEIGHTS_INITIAL):
        logger.error(f"Initial weights not found: {WEIGHTS_INITIAL}")
        raise FileNotFoundError(f"Cannot find initial weights: {WEIGHTS_INITIAL}")
    
    # Create trainer and start training
    trainer = FineTuneTrainer(cfg)
    trainer.resume_or_load(resume=False)
    
    logger.info("Starting training...")
    logger.info("=" * 80)
    
    try:
        trainer.train()
        
        logger.info("")
        logger.info("=" * 80)
        logger.info("Training completed successfully!")
        logger.info(f"Total iterations: {trainer.iter}")
        logger.info(f"Model saved to: {cfg.OUTPUT_DIR}")
        
        # Check best model
        best_model_path = os.path.join(cfg.OUTPUT_DIR, "model_best.pth")
        if os.path.exists(best_model_path):
            metadata_path = os.path.join(cfg.OUTPUT_DIR, "model_best_metadata.json")
            if os.path.exists(metadata_path):
                with open(metadata_path, 'r') as f:
                    metadata = json.load(f)
                logger.info("")
                logger.info("Best model information:")
                logger.info(f"  Iteration: {metadata['iteration']}")
                logger.info(f"  mAP:       {metadata['mAP']:.4f}")
                logger.info(f"  Path:      {best_model_path}")
        
        logger.info("=" * 80)
        return True
        
    except EarlyStoppingException as e:
        logger.info("")
        logger.info("=" * 80)
        logger.info("Training stopped early (early stopping triggered)")
        logger.info(f"Final iteration: {trainer.iter}")
        
        # Check best model
        best_model_path = os.path.join(cfg.OUTPUT_DIR, "model_best.pth")
        metadata_path = os.path.join(cfg.OUTPUT_DIR, "model_best_metadata.json")
        if os.path.exists(metadata_path):
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
            logger.info("")
            logger.info("Best model information:")
            logger.info(f"  Iteration: {metadata['iteration']}")
            logger.info(f"  mAP:       {metadata['mAP']:.4f}")
            logger.info(f"  Path:      {best_model_path}")
        
        logger.info("=" * 80)
        return True
        
    except Exception as e:
        logger.error("")
        logger.error("=" * 80)
        logger.error(f"Training failed with error: {e}")
        logger.error("=" * 80)
        raise



def main():
    """Main function for fine-tuning"""
    logger.info("")
    logger.info("=" * 80)
    logger.info("Faster R-CNN Fine-Tuning")
    logger.info("=" * 80)
    logger.info("")
    
    # Register dataset
    num_classes, categories = register_fine_tune_dataset()
    
    # Get training dataset size
    train_dataset = DatasetCatalog.get("birds_fine_tune_train")
    num_train_images = len(train_dataset)
    
    logger.info(f"Dataset: {DATASET_ROOT}")
    logger.info(f"Classes: {num_classes}")
    logger.info(f"Training images: {num_train_images}")
    logger.info("")
    
    # Run baseline evaluation on val set
    baseline_results = run_baseline_evaluation(num_classes, num_train_images)
    
    # Confirm before starting
    logger.info("Do you want to continue with fine-tuning? (y/n)")
    answer = input().strip().lower()
    if answer != "y":
        logger.info("Fine-tuning aborted.")
        return
    
    # Run training
    try:
        success = run_training(num_classes, num_train_images)
    except Exception as e:
        logger.error(f"Training failed: {e}")
        logger.error("Fine-tuning stopped.")
        return
    
    if not success:
        logger.error("Training did not complete successfully.")
        logger.error("Fine-tuning stopped.")
        return
    
    logger.info("")
    logger.info("=" * 80)
    logger.info("Fine-tuning completed.")


if __name__ == "__main__":
    main()
