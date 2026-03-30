"""
Faster R-CNN Training Script using Detectron2
Trains on custom COCO format dataset for bird detection

Usage:
  Single GPU:  python train_faster_rcnn.py
  Multi-GPU:   python -m torch.distributed.launch --nproc_per_node=2 train_faster_rcnn.py
  CPU only:    Set DEVICE = "cpu" below
"""

import os
import json
import numpy as np
import torch
import csv
from datetime import datetime
from detectron2 import model_zoo
from detectron2.config import get_cfg
from detectron2.data import DatasetCatalog, MetadataCatalog, build_detection_test_loader
from detectron2.engine import DefaultTrainer, DefaultPredictor, HookBase
from detectron2.evaluation import COCOEvaluator, inference_on_dataset
from detectron2.utils.logger import setup_logger
from detectron2.utils.events import get_event_storage
import logging
import shutil

# ================================================================================================
# GLOBAL CONTROL PARAMETERS - Modify these to control training
# ================================================================================================
IMG_SIZE_MIN      = 800                                             # Minimum input image size
IMG_SIZE_MAX      = 1333                                            # Maximum input image size (aspect ratio preserved)
MAX_ITER          = 532800                                          # Total training iterations (21312 images * 100 epochs / 4 batch = 532800)
BATCH             = 4                                               # Images per batch (total across all GPUs in multi-GPU mode)
DEVICE            = "0"                                             # GPU device ID: "0", "1", etc. or "cpu" (for multi-GPU, use launch script)
WORKERS           = 3                                               # Number of dataloader workers
BASE_LR           = 0.005                                           # Base learning rate
OUTPUT_DIR        = "./runs/faster_rcnn_birds"                      # Output directory for weights and logs
EVAL_PERIOD       = 5328                                            # Evaluate on val set every N iterations (1 epoch)
CHECKPOINT_PERIOD = 5328                                            # Save checkpoint every N iterations (1 epoch)
DATASET_ROOT      = "D:/workspace/bird_detection/data/dataset_COCO"  # Path to COCO dataset root

# Early stopping parameters
EARLY_STOPPING_PATIENCE = 5                                         # Number of evaluations without improvement before stopping
EARLY_STOPPING_ENABLED  = True                                      # Enable/disable early stopping


# ================================================================================================

# Setup logger
setup_logger()
logger = logging.getLogger("detectron2")


# ================================================================================================
# CUSTOM EXCEPTIONS
# ================================================================================================

class EarlyStoppingException(Exception):
    """
    Exception raised when early stopping is triggered during training.
    
    This is a custom exception specifically for early stopping, separate from
    standard Python exceptions like StopIteration to avoid interfering with
    iterator protocols or internal framework behavior.
    """
    pass


# ================================================================================================
# TRAINING HOOKS
# ================================================================================================

class BestCheckpointSaver(HookBase):
    """
    Hook to save the best model based on validation mAP and implement early stopping.
    
    This hook:
    - Tracks validation mAP after each evaluation
    - Saves the best model when mAP improves
    - Implements early stopping if no improvement for N evaluations
    
    Note: This hook accesses metrics from EventStorage._latest_scalars, which is
    technically a private attribute. However, this is the standard pattern for
    Detectron2 hooks to access evaluation metrics. The helper method _get_metric()
    encapsulates this access for easier maintenance if the API changes.
    """
    
    def __init__(self, eval_period, checkpointer, val_dataset_name, patience=5, enabled=True):
        """
        Args:
            eval_period: Period for evaluation (in iterations)
            checkpointer: Detectron2 checkpointer instance
            val_dataset_name: Name of validation dataset
            patience: Number of evaluations without improvement before stopping
            enabled: Whether early stopping is enabled
        """
        self.eval_period = eval_period
        self.checkpointer = checkpointer
        self.val_dataset_name = val_dataset_name
        self.patience = patience
        self.enabled = enabled
        
        self.best_map = -1.0
        self.best_iter = 0
        self.no_improve_count = 0
        self.best_model_path = None
    
    def _get_metric(self, storage, metric_name):
        """
        Safely retrieve a metric from EventStorage.
        
        Note: Uses _latest_scalars which is a private attribute, but this is the
        standard way to access metrics in Detectron2 hooks. EventStorage doesn't
        provide a public API for reading scalars.
        
        Args:
            storage: EventStorage instance
            metric_name: Name of the metric to retrieve
            
        Returns:
            Metric value if found, None otherwise
        """
        try:
            # Access internal storage - standard pattern in Detectron2 hooks
            if hasattr(storage, '_latest_scalars') and metric_name in storage._latest_scalars:
                return storage._latest_scalars[metric_name][0]
        except (AttributeError, KeyError, IndexError, TypeError) as e:
            logger.debug(f"Could not access metric {metric_name}: {e}")
        return None
        
    def after_step(self):
        """Called after each training iteration"""
        next_iter = self.trainer.iter + 1
        
        # Check if we should evaluate at this iteration
        if self.eval_period > 0 and next_iter % self.eval_period == 0:
            # Get the mAP from the most recent evaluation
            storage = get_event_storage()
            
            # Try to get bbox/AP metric (COCO mAP@0.5:0.95)
            current_map = self._get_metric(storage, "bbox/AP")
            map_key = "bbox/AP"
            
            if current_map is None:
                # Fallback: try to get AP50 (mAP@0.5)
                current_map = self._get_metric(storage, "bbox/AP50")
                map_key = "bbox/AP50"
            
            if current_map is None:
                logger.warning(
                    f"Could not retrieve mAP metrics from EventStorage. "
                    f"Available metrics: {list(getattr(storage, '_latest_scalars', {}).keys())}"
                )
                return
            
            logger.info(f"Iteration {next_iter}: Current mAP = {current_map:.4f}, Best mAP = {self.best_map:.4f}")
            
            # Check if this is the best model so far
            if current_map > self.best_map:
                logger.info(f"New best mAP! {self.best_map:.4f} -> {current_map:.4f}")
                self.best_map = current_map
                self.best_iter = next_iter
                self.no_improve_count = 0
                
                # Save best model
                # Note: Detectron2's checkpointer.save() adds ".pth" extension automatically
                best_model_name = "model_best"
                self.best_model_path = os.path.join(self.checkpointer.save_dir, best_model_name + ".pth")
                
                # Save checkpoint (checkpointer will add .pth extension)
                self.checkpointer.save(best_model_name, iteration=next_iter)
                logger.info(f"Saved best model to {self.best_model_path}")
                
                # Also save metadata
                metadata_path = os.path.join(self.checkpointer.save_dir, "model_best_metadata.json")
                with open(metadata_path, 'w') as f:
                    json.dump({
                        'iteration': next_iter,
                        'mAP': float(current_map),
                        'metric_name': map_key
                    }, f, indent=2)
                
            else:
                self.no_improve_count += 1
                logger.info(f"No improvement for {self.no_improve_count} evaluation(s)")
                
                # Check early stopping
                if self.enabled and self.no_improve_count >= self.patience:
                    logger.info("=" * 80)
                    logger.info(f"Early stopping triggered!")
                    logger.info(f"No improvement for {self.patience} consecutive evaluations")
                    logger.info(f"Best mAP: {self.best_map:.4f} at iteration {self.best_iter}")
                    logger.info(f"Best model saved at: {self.best_model_path}")
                    logger.info("=" * 80)
                    
                    # Stop training by raising custom exception
                    raise EarlyStoppingException(
                        f"Early stopping: No improvement for {self.patience} evaluations. "
                        f"Best mAP: {self.best_map:.4f} at iteration {self.best_iter}"
                    )


class PerClassAPRecorder(HookBase):
    """
    Hook to record per-class AP metrics after each validation round.
    
    This hook:
    - Records all AP metrics from COCO evaluation
    - Saves per-class AP to CSV file for later analysis
    - Creates both detailed and summary logs
    
    Note: This hook accesses metrics from EventStorage._latest_scalars, which is
    technically a private attribute. However, this is the standard pattern for
    Detectron2 hooks to access evaluation metrics. The helper method _get_metric()
    encapsulates this access for easier maintenance if the API changes.
    """
    
    def __init__(self, eval_period, output_dir, class_names):
        """
        Args:
            eval_period: Period for evaluation (in iterations)
            output_dir: Directory to save AP logs
            class_names: List of class names
        """
        self.eval_period = eval_period
        self.output_dir = output_dir
        self.class_names = class_names
        self.num_classes = len(class_names)
        
        # Create logs directory
        self.logs_dir = os.path.join(output_dir, "ap_logs")
        os.makedirs(self.logs_dir, exist_ok=True)
        
        # Initialize CSV files
        self.csv_path = os.path.join(self.logs_dir, "per_class_ap_history.csv")
        self.summary_path = os.path.join(self.logs_dir, "ap_summary.txt")
        
        # Create CSV header if file doesn't exist
        if not os.path.exists(self.csv_path):
            with open(self.csv_path, 'w', newline='') as f:
                writer = csv.writer(f)
                header = ['iteration', 'timestamp', 'mAP', 'AP50', 'AP75', 'APs', 'APm', 'APl']
                # Add per-class AP columns
                for class_name in class_names:
                    header.append(f'AP_{class_name}')
                writer.writerow(header)
        
        logger.info(f"Per-class AP recording enabled. Logs will be saved to: {self.logs_dir}")
        
        # Track if we've warned about per-class metrics
        self._warned_about_per_class = False
    
    def _get_metric(self, storage, metric_name):
        """
        Safely retrieve a metric from EventStorage.
        
        Note: Uses _latest_scalars which is a private attribute, but this is the
        standard way to access metrics in Detectron2 hooks. EventStorage doesn't
        provide a public API for reading scalars.
        
        Args:
            storage: EventStorage instance
            metric_name: Name of the metric to retrieve
            
        Returns:
            Metric value if found, -1.0 otherwise (for CSV compatibility)
        """
        try:
            # Access internal storage - standard pattern in Detectron2 hooks
            if hasattr(storage, '_latest_scalars') and metric_name in storage._latest_scalars:
                return storage._latest_scalars[metric_name][0]
        except (AttributeError, KeyError, IndexError, TypeError) as e:
            logger.debug(f"Could not access metric {metric_name}: {e}")
        return -1.0
    
    def after_step(self):
        """Called after each training iteration"""
        next_iter = self.trainer.iter + 1
        
        # Check if we should record at this iteration (after evaluation)
        if self.eval_period > 0 and next_iter % self.eval_period == 0:
            storage = get_event_storage()
            
            # Collect all AP metrics
            metrics = {}
            
            # Standard COCO metrics
            standard_metrics = ['bbox/AP', 'bbox/AP50', 'bbox/AP75', 
                              'bbox/APs', 'bbox/APm', 'bbox/APl']
            
            for metric_name in standard_metrics:
                metrics[metric_name] = self._get_metric(storage, metric_name)
            
            # Per-class AP metrics - try to discover the actual naming pattern
            # Note: Different COCO evaluator versions may use different naming schemes:
            # - "bbox/AP-{class_name}" (with potential sanitization)
            # - "bbox/AP-class{index}"
            # - Other custom formats
            per_class_ap = {}
            
            # First, try to discover what per-class metrics actually exist
            available_keys = []
            if hasattr(storage, '_latest_scalars'):
                available_keys = [k for k in storage._latest_scalars.keys() if k.startswith('bbox/AP-')]
            
            # Try to match classes to available metrics
            for i, class_name in enumerate(self.class_names):
                metric_value = -1.0
                
                # Try different possible metric name formats
                possible_keys = [
                    f"bbox/AP-{class_name}",                    # Direct name
                    f"bbox/AP-{class_name.lower()}",            # Lowercase
                    f"bbox/AP-{class_name.replace(' ', '_')}",  # Spaces to underscores
                    f"bbox/AP-{class_name.replace(' ', '-')}",  # Spaces to hyphens
                    f"bbox/AP-{class_name.replace(' ', '')}",   # No spaces
                    f"bbox/AP-class{i}",                        # Index-based
                ]
                
                # Try each possible key
                for key in possible_keys:
                    metric_value = self._get_metric(storage, key)
                    if metric_value != -1.0:
                        break
                
                per_class_ap[class_name] = metric_value
            
            # Warn if per-class metrics are mostly unavailable
            valid_count = sum(1 for v in per_class_ap.values() if v >= 0)
            if valid_count < len(self.class_names) * 0.5 and not self._warned_about_per_class:
                logger.warning(
                    f"Per-class AP metrics: Only {valid_count}/{len(self.class_names)} classes found. "
                    f"This may be due to COCO evaluator not storing per-class metrics, "
                    f"or class name formatting differences. Available AP metrics: {available_keys[:5]}..."
                )
                self._warned_about_per_class = True
            
            # Write to CSV
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            with open(self.csv_path, 'a', newline='') as f:
                writer = csv.writer(f)
                row = [
                    next_iter,
                    timestamp,
                    f"{metrics.get('bbox/AP', -1.0):.4f}",
                    f"{metrics.get('bbox/AP50', -1.0):.4f}",
                    f"{metrics.get('bbox/AP75', -1.0):.4f}",
                    f"{metrics.get('bbox/APs', -1.0):.4f}",
                    f"{metrics.get('bbox/APm', -1.0):.4f}",
                    f"{metrics.get('bbox/APl', -1.0):.4f}"
                ]
                # Add per-class AP values
                for class_name in self.class_names:
                    row.append(f"{per_class_ap.get(class_name, -1.0):.4f}")
                
                writer.writerow(row)
            
            # Write summary to text file
            with open(self.summary_path, 'a') as f:
                f.write("=" * 80 + "\n")
                f.write(f"Iteration: {next_iter} | {timestamp}\n")
                f.write("=" * 80 + "\n")
                f.write(f"Overall Metrics:\n")
                f.write(f"  mAP (0.5:0.95): {metrics.get('bbox/AP', -1.0):.4f}\n")
                f.write(f"  AP50:          {metrics.get('bbox/AP50', -1.0):.4f}\n")
                f.write(f"  AP75:          {metrics.get('bbox/AP75', -1.0):.4f}\n")
                f.write(f"  APs (small):   {metrics.get('bbox/APs', -1.0):.4f}\n")
                f.write(f"  APm (medium):  {metrics.get('bbox/APm', -1.0):.4f}\n")
                f.write(f"  APl (large):   {metrics.get('bbox/APl', -1.0):.4f}\n")
                f.write(f"\nPer-Class AP:\n")
                
                # Sort classes by AP for better readability
                sorted_classes = sorted(per_class_ap.items(), key=lambda x: x[1], reverse=True)
                for class_name, ap_value in sorted_classes:
                    if ap_value >= 0:
                        f.write(f"  {class_name:30s}: {ap_value:.4f}\n")
                    else:
                        f.write(f"  {class_name:30s}: N/A\n")
                
                f.write("\n")
            
            logger.info(f"Recorded AP metrics to {self.csv_path}")


class CocoTrainer(DefaultTrainer):
    """Custom trainer with COCO evaluation"""
    
    @classmethod
    def build_evaluator(cls, cfg, dataset_name, output_folder=None):
        if output_folder is None:
            output_folder = os.path.join(cfg.OUTPUT_DIR, "inference")
        return COCOEvaluator(dataset_name, output_dir=output_folder)
    
    def build_hooks(self):
        """Build hooks including best checkpoint saver and AP recorder"""
        hooks = super().build_hooks()
        
        # Add per-class AP recorder hook
        if self.cfg.TEST.EVAL_PERIOD > 0:
            metadata = MetadataCatalog.get(self.cfg.DATASETS.TEST[0])
            class_names = metadata.thing_classes if hasattr(metadata, 'thing_classes') else []
            
            hooks.insert(-1, PerClassAPRecorder(
                eval_period=self.cfg.TEST.EVAL_PERIOD,
                output_dir=self.cfg.OUTPUT_DIR,
                class_names=class_names
            ))
        
        # Add best checkpoint saver hook (insert before final hooks)
        if self.cfg.TEST.EVAL_PERIOD > 0:
            hooks.insert(-1, BestCheckpointSaver(
                eval_period=self.cfg.TEST.EVAL_PERIOD,
                checkpointer=self.checkpointer,
                val_dataset_name=self.cfg.DATASETS.TEST[0],
                patience=EARLY_STOPPING_PATIENCE,
                enabled=EARLY_STOPPING_ENABLED
            ))
        
        return hooks


def setup_config(num_classes, images_per_epoch):
    """Setup Detectron2 config for Faster R-CNN using global parameters"""
    cfg = get_cfg()
    
    # Load base Faster R-CNN model config
    cfg.merge_from_file(model_zoo.get_config_file("COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml"))
    
    # Dataset configuration
    cfg.DATASETS.TRAIN = ("birds_train",)
    cfg.DATASETS.TEST = ("birds_val",)
    cfg.DATALOADER.NUM_WORKERS = WORKERS
    
    # Image size configuration
    cfg.INPUT.MIN_SIZE_TRAIN = (IMG_SIZE_MIN,)
    cfg.INPUT.MAX_SIZE_TRAIN = IMG_SIZE_MAX
    cfg.INPUT.MIN_SIZE_TEST = IMG_SIZE_MIN
    cfg.INPUT.MAX_SIZE_TEST = IMG_SIZE_MAX
    
    # Model configuration
    cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url("COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml")
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = num_classes
    cfg.MODEL.ROI_HEADS.BATCH_SIZE_PER_IMAGE = 512
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.05  # COCO standard: low threshold, filtering happens in mAP calculation
    
    # Device configuration (single GPU or CPU)
    # Note: For multi-GPU training, use: python -m torch.distributed.launch --nproc_per_node=N train_faster_rcnn.py
    cfg.MODEL.DEVICE = "cpu" if DEVICE == "cpu" else f"cuda:{DEVICE}"
    
    # Calculate equivalent epochs from iterations
    iters_per_epoch = max(1, images_per_epoch // BATCH)
    equivalent_epochs = MAX_ITER / iters_per_epoch if iters_per_epoch > 0 else 0
    
    # Training configuration
    cfg.SOLVER.IMS_PER_BATCH = BATCH
    cfg.SOLVER.BASE_LR = BASE_LR
    cfg.SOLVER.MAX_ITER = MAX_ITER
    cfg.SOLVER.STEPS = (int(MAX_ITER * 0.7), int(MAX_ITER * 0.9))  # LR decay at 70% and 90%
    cfg.SOLVER.GAMMA = 0.1
    cfg.SOLVER.WARMUP_ITERS = min(1000, MAX_ITER // 10)
    cfg.SOLVER.CHECKPOINT_PERIOD = min(CHECKPOINT_PERIOD, MAX_ITER)
    
    # Validation configuration
    cfg.TEST.EVAL_PERIOD = min(EVAL_PERIOD, MAX_ITER)
    
    # Output configuration
    cfg.OUTPUT_DIR = OUTPUT_DIR
    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
    
    return cfg, iters_per_epoch, equivalent_epochs





def main():
    """Main training function"""
    logger.info("=" * 80)
    logger.info("Starting Faster R-CNN training with Detectron2")
    logger.info("=" * 80)
    
    # Register dataset
    from plots import register_custom_dataset
    num_classes, categories = register_custom_dataset(DATASET_ROOT)
    
    # Get training dataset size
    train_dataset = DatasetCatalog.get("birds_train")
    num_train_images = len(train_dataset)
    
    # Setup configuration
    cfg, iters_per_epoch, equivalent_epochs = setup_config(num_classes, num_train_images)
    
    # Log configuration
    logger.info("")
    logger.info("Training Configuration:")
    logger.info("-" * 80)
    logger.info(f"  Dataset root:         {DATASET_ROOT}")
    logger.info(f"  Output directory:     {cfg.OUTPUT_DIR}")
    logger.info(f"  Number of classes:    {num_classes}")
    logger.info(f"  Classes:              {categories}")
    logger.info(f"  Training images:      {num_train_images}")
    logger.info(f"  Image size:           {IMG_SIZE_MIN}-{IMG_SIZE_MAX}")
    logger.info(f"  Batch size:           {BATCH}")
    logger.info("")
    logger.info(f"  Total iterations:     {MAX_ITER}")
    logger.info(f"  Iterations per epoch: {iters_per_epoch}")
    logger.info(f"  Total epochs:         {equivalent_epochs:.2f}")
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
    
    # Create trainer and start training
    trainer = CocoTrainer(cfg)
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
        
        # Check if best model was saved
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
        
    except EarlyStoppingException as e:
        # Early stopping was triggered
        logger.info("")
        logger.info("=" * 80)
        logger.info("Training stopped early (early stopping triggered)")
        logger.info(f"Final iteration: {trainer.iter}")
        
        # Check best model info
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
        
    except Exception as e:
        logger.error("")
        logger.error("=" * 80)
        logger.error(f"Training failed with error: {e}")
        logger.error("=" * 80)
        raise


if __name__ == "__main__":
    main()
