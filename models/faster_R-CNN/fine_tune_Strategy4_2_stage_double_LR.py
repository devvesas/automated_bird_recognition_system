"""
Faster R-CNN Two-Stage Fine-Tuning Script using Detectron2
Fine-tunes on custom COCO format dataset for bird detection

Stage 1: Frozen backbone training (30 epochs)
Stage 2: Full model fine-tuning (10 epochs)

Usage:
  python fine_tune_faster_r_cnn.py
"""

import os
import json
import sys
import torch
from pathlib import Path
from detectron2 import model_zoo
from detectron2.config import get_cfg
from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.engine import DefaultTrainer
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
DATASET_ROOT      = "D:/workspace/bird_detection/data/dataset_COCO_fine_tune_2"  # Fine-tune dataset root
WEIGHTS_INITIAL   = "D:/workspace/bird_detection/data/dataset_COCO_fine_tune_2/model_best.pth"  # Initial weights

# ================================================================================================
# STAGE 1 CONFIGURATION - Frozen Backbone Training
# ================================================================================================
NAME_STAGE1              = "Strategy4_fine_tune_stage1_frozen_higger_LR"
BASE_LR_STAGE1           = 0.001                                    # Learning rate for stage 1
MAX_ITER_STAGE1          = 23250                                    # Stage 1 iterations (30 epochs)
EVAL_PERIOD_STAGE1       = 775                                      # Evaluate every N iterations (1 epoch)
CHECKPOINT_PERIOD_STAGE1 = 775                                      # Save checkpoint every N iterations (1 epoch)
EARLY_STOPPING_PATIENCE_STAGE1 = 3                                  # Patience for early stopping
EARLY_STOPPING_ENABLED_STAGE1  = True                               # Enable early stopping
FREEZE_BACKBONE_STAGE1   = True                                     # Freeze backbone in stage 1

# ================================================================================================
# STAGE 2 CONFIGURATION - Full Model Fine-Tuning
# ================================================================================================
NAME_STAGE2              = "Strategy4_fine_tune_stage2_full_higger_LR"
BASE_LR_STAGE2           = 0.0006                                   # Doubled learning rate for stage 2 compared to 0.0003 attempt
MAX_ITER_STAGE2          = 7750                                     # Stage 2 iterations (10 epochs)
EVAL_PERIOD_STAGE2       = 775                                      # Evaluate every N iterations (1 epoch)
CHECKPOINT_PERIOD_STAGE2 = 775                                      # Save checkpoint every N iterations (1 epoch)
EARLY_STOPPING_PATIENCE_STAGE2 = 2                                  # Stricter patience for stage 2
EARLY_STOPPING_ENABLED_STAGE2  = True                               # Enable early stopping
FREEZE_BACKBONE_STAGE2   = False                                    # Unfreeze backbone in stage 2

# ================================================================================================

# Setup logger
setup_logger()
logger = logging.getLogger("detectron2")


def setup_config_stage1(num_classes, images_per_epoch):
    """Setup Detectron2 config for Stage 1 (frozen backbone)"""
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
    if FREEZE_BACKBONE_STAGE1:
        cfg.MODEL.BACKBONE.FREEZE_AT = 5  # Freeze all backbone layers (ResNet has 5 stages)
        logger.info("Stage 1: Backbone will be frozen (FREEZE_AT=5)")
    
    # Device configuration
    cfg.MODEL.DEVICE = "cpu" if DEVICE == "cpu" else f"cuda:{DEVICE}"
    
    # Calculate equivalent epochs
    iters_per_epoch = max(1, images_per_epoch // BATCH)
    equivalent_epochs = MAX_ITER_STAGE1 / iters_per_epoch if iters_per_epoch > 0 else 0
    
    # Training configuration
    cfg.SOLVER.IMS_PER_BATCH = BATCH
    cfg.SOLVER.BASE_LR = BASE_LR_STAGE1
    cfg.SOLVER.MAX_ITER = MAX_ITER_STAGE1
    cfg.SOLVER.STEPS = (int(MAX_ITER_STAGE1 * 0.7), int(MAX_ITER_STAGE1 * 0.9))
    cfg.SOLVER.GAMMA = 0.1
    cfg.SOLVER.WARMUP_ITERS = min(1000, MAX_ITER_STAGE1 // 10)
    cfg.SOLVER.CHECKPOINT_PERIOD = min(CHECKPOINT_PERIOD_STAGE1, MAX_ITER_STAGE1)
    
    # Validation configuration
    cfg.TEST.EVAL_PERIOD = min(EVAL_PERIOD_STAGE1, MAX_ITER_STAGE1)
    
    # Output configuration
    cfg.OUTPUT_DIR = os.path.join("runs", NAME_STAGE1)
    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
    
    return cfg, iters_per_epoch, equivalent_epochs


def setup_config_stage2(num_classes, images_per_epoch):
    """Setup Detectron2 config for Stage 2 (unfrozen backbone)"""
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
    
    # Model configuration - load best from Stage 1
    stage1_best_weights = os.path.join("runs", NAME_STAGE1, "model_best.pth")
    if not os.path.exists(stage1_best_weights):
        logger.error(f"Stage 1 best weights not found: {stage1_best_weights}")
        raise FileNotFoundError(f"Cannot start Stage 2 without Stage 1 weights: {stage1_best_weights}")
    
    cfg.MODEL.WEIGHTS = stage1_best_weights
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = num_classes
    cfg.MODEL.ROI_HEADS.BATCH_SIZE_PER_IMAGE = 512
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.05
    
    # Unfreeze backbone
    if not FREEZE_BACKBONE_STAGE2:
        cfg.MODEL.BACKBONE.FREEZE_AT = 0  # Unfreeze all layers
        logger.info("Stage 2: Backbone will be unfrozen (FREEZE_AT=0)")
    
    # Device configuration
    cfg.MODEL.DEVICE = "cpu" if DEVICE == "cpu" else f"cuda:{DEVICE}"
    
    # Calculate equivalent epochs
    iters_per_epoch = max(1, images_per_epoch // BATCH)
    equivalent_epochs = MAX_ITER_STAGE2 / iters_per_epoch if iters_per_epoch > 0 else 0
    
    # Training configuration
    cfg.SOLVER.IMS_PER_BATCH = BATCH
    cfg.SOLVER.BASE_LR = BASE_LR_STAGE2  # Lower learning rate for fine-tuning
    cfg.SOLVER.MAX_ITER = MAX_ITER_STAGE2
    cfg.SOLVER.STEPS = (int(MAX_ITER_STAGE2 * 0.7), int(MAX_ITER_STAGE2 * 0.9))
    cfg.SOLVER.GAMMA = 0.1
    cfg.SOLVER.WARMUP_ITERS = min(500, MAX_ITER_STAGE2 // 10)
    cfg.SOLVER.CHECKPOINT_PERIOD = min(CHECKPOINT_PERIOD_STAGE2, MAX_ITER_STAGE2)
    
    # Validation configuration
    cfg.TEST.EVAL_PERIOD = min(EVAL_PERIOD_STAGE2, MAX_ITER_STAGE2)
    
    # Output configuration
    cfg.OUTPUT_DIR = os.path.join("runs", NAME_STAGE2)
    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
    
    return cfg, iters_per_epoch, equivalent_epochs


class CocoTrainerStage1(CocoTrainer):
    """Custom trainer for Stage 1 with frozen backbone"""
    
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
        
        # Add best checkpoint saver hook with Stage 1 parameters
        if self.cfg.TEST.EVAL_PERIOD > 0:
            hooks.insert(-1, BestCheckpointSaver(
                eval_period=self.cfg.TEST.EVAL_PERIOD,
                checkpointer=self.checkpointer,
                val_dataset_name=self.cfg.DATASETS.TEST[0],
                patience=EARLY_STOPPING_PATIENCE_STAGE1,
                enabled=EARLY_STOPPING_ENABLED_STAGE1
            ))
        
        return hooks


class CocoTrainerStage2(CocoTrainer):
    """Custom trainer for Stage 2 with unfrozen backbone"""
    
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
        
        # Add best checkpoint saver hook with Stage 2 parameters
        if self.cfg.TEST.EVAL_PERIOD > 0:
            hooks.insert(-1, BestCheckpointSaver(
                eval_period=self.cfg.TEST.EVAL_PERIOD,
                checkpointer=self.checkpointer,
                val_dataset_name=self.cfg.DATASETS.TEST[0],
                patience=EARLY_STOPPING_PATIENCE_STAGE2,
                enabled=EARLY_STOPPING_ENABLED_STAGE2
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


def run_stage1(num_classes, num_train_images):
    """Run Stage 1: Fine-tuning with frozen backbone"""
    logger.info("")
    logger.info("=" * 80)
    logger.info("STAGE 1: Fine-Tuning with Frozen Backbone")
    logger.info("=" * 80)
    
    # Setup configuration
    cfg, iters_per_epoch, equivalent_epochs = setup_config_stage1(num_classes, num_train_images)
    
    # Log configuration
    logger.info("")
    logger.info("Stage 1 Configuration:")
    logger.info("-" * 80)
    logger.info(f"  Dataset root:         {DATASET_ROOT}")
    logger.info(f"  Initial weights:      {WEIGHTS_INITIAL}")
    logger.info(f"  Output directory:     {cfg.OUTPUT_DIR}")
    logger.info(f"  Number of classes:    {num_classes}")
    logger.info(f"  Training images:      {num_train_images}")
    logger.info(f"  Image size:           {IMG_SIZE_MIN}-{IMG_SIZE_MAX}")
    logger.info(f"  Batch size:           {BATCH}")
    logger.info("")
    logger.info(f"  Backbone frozen:      {FREEZE_BACKBONE_STAGE1}")
    logger.info(f"  Total iterations:     {MAX_ITER_STAGE1}")
    logger.info(f"  Iterations per epoch: {iters_per_epoch}")
    logger.info(f"  Equivalent epochs:    {equivalent_epochs:.2f}")
    logger.info("")
    logger.info(f"  Base learning rate:   {cfg.SOLVER.BASE_LR}")
    logger.info(f"  Device:               {cfg.MODEL.DEVICE}")
    logger.info(f"  Workers:              {WORKERS}")
    logger.info(f"  Eval period:          {cfg.TEST.EVAL_PERIOD} iterations")
    logger.info(f"  Checkpoint period:    {cfg.SOLVER.CHECKPOINT_PERIOD} iterations")
    logger.info("")
    logger.info(f"  Early stopping:       {'Enabled' if EARLY_STOPPING_ENABLED_STAGE1 else 'Disabled'}")
    if EARLY_STOPPING_ENABLED_STAGE1:
        logger.info(f"  Patience:             {EARLY_STOPPING_PATIENCE_STAGE1} evaluations")
    logger.info("-" * 80)
    logger.info("")
    
    # Verify initial weights exist
    if not os.path.exists(WEIGHTS_INITIAL):
        logger.error(f"Initial weights not found: {WEIGHTS_INITIAL}")
        raise FileNotFoundError(f"Cannot find initial weights: {WEIGHTS_INITIAL}")
    
    # Create trainer and start training
    trainer = CocoTrainerStage1(cfg)
    trainer.resume_or_load(resume=False)
    
    logger.info("Starting Stage 1 training...")
    logger.info("=" * 80)
    
    try:
        trainer.train()
        
        logger.info("")
        logger.info("=" * 80)
        logger.info("Stage 1 completed successfully!")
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
        logger.info("Stage 1 stopped early (early stopping triggered)")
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
        logger.error(f"Stage 1 failed with error: {e}")
        logger.error("=" * 80)
        raise


def run_stage2(num_classes, num_train_images):
    """Run Stage 2: Fine-tuning with unfrozen backbone"""
    logger.info("")
    logger.info("=" * 80)
    logger.info("STAGE 2: Fine-Tuning with Unfrozen Backbone")
    logger.info("=" * 80)
    
    # Setup configuration
    cfg, iters_per_epoch, equivalent_epochs = setup_config_stage2(num_classes, num_train_images)
    
    # Log configuration
    logger.info("")
    logger.info("Stage 2 Configuration:")
    logger.info("-" * 80)
    logger.info(f"  Dataset root:         {DATASET_ROOT}")
    logger.info(f"  Stage 1 weights:      {cfg.MODEL.WEIGHTS}")
    logger.info(f"  Output directory:     {cfg.OUTPUT_DIR}")
    logger.info(f"  Number of classes:    {num_classes}")
    logger.info(f"  Training images:      {num_train_images}")
    logger.info(f"  Image size:           {IMG_SIZE_MIN}-{IMG_SIZE_MAX}")
    logger.info(f"  Batch size:           {BATCH}")
    logger.info("")
    logger.info(f"  Backbone frozen:      {FREEZE_BACKBONE_STAGE2}")
    logger.info(f"  Total iterations:     {MAX_ITER_STAGE2}")
    logger.info(f"  Iterations per epoch: {iters_per_epoch}")
    logger.info(f"  Equivalent epochs:    {equivalent_epochs:.2f}")
    logger.info("")
    logger.info(f"  Base learning rate:   {cfg.SOLVER.BASE_LR}")
    logger.info(f"  Device:               {cfg.MODEL.DEVICE}")
    logger.info(f"  Workers:              {WORKERS}")
    logger.info(f"  Eval period:          {cfg.TEST.EVAL_PERIOD} iterations")
    logger.info(f"  Checkpoint period:    {cfg.SOLVER.CHECKPOINT_PERIOD} iterations")
    logger.info("")
    logger.info(f"  Early stopping:       {'Enabled' if EARLY_STOPPING_ENABLED_STAGE2 else 'Disabled'}")
    if EARLY_STOPPING_ENABLED_STAGE2:
        logger.info(f"  Patience:             {EARLY_STOPPING_PATIENCE_STAGE2} evaluations")
    logger.info("-" * 80)
    logger.info("")
    
    # Create trainer and start training
    trainer = CocoTrainerStage2(cfg)
    trainer.resume_or_load(resume=False)
    
    logger.info("Starting Stage 2 training...")
    logger.info("=" * 80)
    
    try:
        trainer.train()
        
        logger.info("")
        logger.info("=" * 80)
        logger.info("Stage 2 completed successfully!")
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
        logger.info("Stage 2 stopped early (early stopping triggered)")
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
        logger.error(f"Stage 2 failed with error: {e}")
        logger.error("=" * 80)
        raise


def main():
    """Main function for two-stage fine-tuning"""
    logger.info("")
    logger.info("=" * 80)
    logger.info("Faster R-CNN Two-Stage Fine-Tuning ")
    logger.info("=" * 80)
    logger.info("")
    logger.info("This script will run two stages of fine-tuning:")
    logger.info(f"  Stage 1: {MAX_ITER_STAGE1} iterations with frozen backbone")
    logger.info(f"  Stage 2: {MAX_ITER_STAGE2} iterations with unfrozen backbone")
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
    
    # Confirm before starting
    logger.info("Do you want to continue? (y/n)")
    answer = input().strip().lower()
    if answer != "y":
        logger.info("Two-stage fine-tuning aborted.")
        return
    
    # Run Stage 1
    try:
        stage1_success = run_stage1(num_classes, num_train_images)
    except Exception as e:
        logger.error(f"Stage 1 failed: {e}")
        logger.error("Two-stage fine-tuning stopped.")
        return
    
    if not stage1_success:
        logger.error("Stage 1 did not complete successfully.")
        logger.error("Two-stage fine-tuning stopped.")
        return
    
    # Ask before proceeding to Stage 2
    logger.info("")
    logger.info("=" * 80)
    logger.info("Stage 1 completed. Proceed to Stage 2? (y/n)")
    answer = input().strip().lower()
    if answer != "y":
        logger.info("Stage 2 skipped. Two-stage fine-tuning stopped.")
        return
    
    # Run Stage 2
    try:
        stage2_success = run_stage2(num_classes, num_train_images)
    except Exception as e:
        logger.error(f"Stage 2 failed: {e}")
        logger.error("Two-stage fine-tuning stopped.")
        return
    
    if not stage2_success:
        logger.error("Stage 2 did not complete successfully.")
        return
    
    # Both stages completed
    logger.info("")
    logger.info("=" * 80)
    logger.info("TWO-STAGE FINE-TUNING COMPLETED SUCCESSFULLY!")
    logger.info("=" * 80)
    logger.info("")
    logger.info(f"Stage 1 results: runs/{NAME_STAGE1}")
    logger.info(f"Stage 2 results: runs/{NAME_STAGE2}")
    logger.info(f"Final best model: runs/{NAME_STAGE2}/model_best.pth")
    logger.info("")


if __name__ == "__main__":
    main()
