"""
Faster R-CNN (Detectron2) — Computational Performance Test
Measures inference speed (preprocessing, model forward, post-processing)
and VRAM usage on speed_test images.
"""

import sys
import time
import glob
from pathlib import Path
from datetime import datetime

import numpy as np
import cv2
import torch

from detectron2.config import get_cfg
from detectron2 import model_zoo
from detectron2.modeling import build_model
from detectron2.checkpoint import DetectionCheckpointer
import detectron2.data.transforms as T

# ─── Config ───────────────────────────────────────────────────────────────────
WEIGHTS      = Path(r"D:\workspace\bird_detection\data\best_weights\Faster_R-CNN\model_best_stage2.pth")
SOURCE       = Path(r"D:\workspace\bird_detection\data\speed_test")
OUTPUT_FILE  = Path(r"D:\workspace\bird_detection\data\speed_test_results\Faster_R-CNN_results.txt")
NUM_CLASSES  = 27
IMG_SIZE_MIN = 800
IMG_SIZE_MAX = 1333
CONF_THRES   = 0.5
DEVICE       = "cuda:0"
WARMUP_RUNS  = 10


def build_cfg():
    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file("COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml"))
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = NUM_CLASSES
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = CONF_THRES
    cfg.MODEL.WEIGHTS = str(WEIGHTS)
    cfg.INPUT.MIN_SIZE_TEST = IMG_SIZE_MIN
    cfg.INPUT.MAX_SIZE_TEST = IMG_SIZE_MAX
    cfg.MODEL.DEVICE = DEVICE
    return cfg


def main():
    cfg = build_cfg()
    device = torch.device(cfg.MODEL.DEVICE)
    cuda_device = device.index if device.index is not None else 0

    # ── Load model ────────────────────────────────────────────────────────────
    model = build_model(cfg)
    DetectionCheckpointer(model).load(cfg.MODEL.WEIGHTS)
    model.eval()

    # Reset VRAM stats now that CUDA context is initialized
    torch.cuda.reset_peak_memory_stats(cuda_device)
    torch.cuda.empty_cache()

    # Detectron2 default test-time augmentation / transform
    aug = T.ResizeShortestEdge(
        [cfg.INPUT.MIN_SIZE_TEST, cfg.INPUT.MIN_SIZE_TEST],
        cfg.INPUT.MAX_SIZE_TEST,
    )

    # ── Collect image paths ───────────────────────────────────────────────────
    extensions = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif", "*.tiff")
    image_paths = sorted(
        p for ext in extensions for p in SOURCE.glob(ext)
    )
    assert len(image_paths) > 0, f"No images found in {SOURCE}"

    # ── Warmup ────────────────────────────────────────────────────────────────
    dummy_img = np.zeros((IMG_SIZE_MIN, IMG_SIZE_MIN, 3), dtype=np.uint8)
    dummy_input = aug.get_transform(dummy_img).apply_image(dummy_img)
    dummy_tensor = torch.as_tensor(dummy_input.astype("float32").transpose(2, 0, 1)).to(device)
    for _ in range(WARMUP_RUNS):
        with torch.inference_mode():
            model([{"image": dummy_tensor, "height": IMG_SIZE_MIN, "width": IMG_SIZE_MIN}])
    torch.cuda.synchronize()

    # Reset VRAM tracking after warmup
    torch.cuda.reset_peak_memory_stats(cuda_device)
    vram_before = torch.cuda.memory_allocated(cuda_device)

    # ── Timing arrays ─────────────────────────────────────────────────────────
    preprocess_times = []   # image read + resize + to-tensor
    inference_times  = []   # model forward (includes RPN, ROI heads, internal NMS)
    postprocess_times = []  # output transfer to CPU
    total_times      = []

    num_images = 0

    print(f"Running speed test on {SOURCE}  ({len(image_paths)} images) ...")
    wall_start = time.perf_counter()

    for img_path in image_paths:
        # ── Preprocessing (read + resize + tensor) ────────────────────────────
        torch.cuda.synchronize()
        t0 = time.perf_counter()

        original_image = cv2.imread(str(img_path))
        height, width = original_image.shape[:2]
        image = aug.get_transform(original_image).apply_image(original_image)
        image_tensor = torch.as_tensor(image.astype("float32").transpose(2, 0, 1)).to(device)

        torch.cuda.synchronize()
        t1 = time.perf_counter()

        # ── Model forward (RPN + ROI heads + NMS are inside) ──────────────────
        t2 = time.perf_counter()
        with torch.inference_mode():
            outputs = model([{"image": image_tensor, "height": height, "width": width}])
        torch.cuda.synchronize()
        t3 = time.perf_counter()

        # ── Post-processing (result extraction to CPU) ────────────────────────
        t4 = time.perf_counter()
        instances = outputs[0]["instances"]
        _ = instances.pred_boxes.tensor.cpu()
        _ = instances.scores.cpu()
        _ = instances.pred_classes.cpu()
        torch.cuda.synchronize()
        t5 = time.perf_counter()

        # ── Record (ms) ──────────────────────────────────────────────────────
        pre_ms  = (t1 - t0) * 1000
        inf_ms  = (t3 - t2) * 1000
        post_ms = (t5 - t4) * 1000
        tot_ms  = pre_ms + inf_ms + post_ms

        preprocess_times.append(pre_ms)
        inference_times.append(inf_ms)
        postprocess_times.append(post_ms)
        total_times.append(tot_ms)

        num_images += 1
        if num_images % 20 == 0:
            print(f"  processed {num_images} images ...")

    wall_end = time.perf_counter()
    wall_total = wall_end - wall_start

    # ── VRAM ──────────────────────────────────────────────────────────────────
    vram_peak = torch.cuda.max_memory_allocated(cuda_device)
    vram_current = torch.cuda.memory_allocated(cuda_device)
    vram_reserved_peak = torch.cuda.max_memory_reserved(cuda_device)
    vram_reserved_current = torch.cuda.memory_reserved(cuda_device)
    gpu_name = torch.cuda.get_device_name(cuda_device)

    # ── Statistics ────────────────────────────────────────────────────────────
    pre  = np.array(preprocess_times)
    inf  = np.array(inference_times)
    post = np.array(postprocess_times)
    tot  = np.array(total_times)

    def stat_block(name, arr):
        return (
            f"  {name}:\n"
            f"    Min    : {arr.min():.2f} ms\n"
            f"    Max    : {arr.max():.2f} ms\n"
            f"    Mean   : {arr.mean():.2f} ms\n"
            f"    Median : {np.median(arr):.2f} ms\n"
            f"    P90    : {np.percentile(arr, 90):.2f} ms\n"
            f"    P95    : {np.percentile(arr, 95):.2f} ms\n"
            f"    Std    : {arr.std():.2f} ms\n"
        )

    fps_wall  = num_images / wall_total
    fps_timed = 1000.0 / tot.mean()

    report_lines = [
        "=" * 70,
        "Faster R-CNN (Detectron2) — Computational Performance Test",
        "=" * 70,
        f"Date           : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Model          : Faster R-CNN  ResNet-50-FPN 3x (FP32)",
        f"Weights        : {WEIGHTS.name}",
        f"Image size     : {IMG_SIZE_MIN}–{IMG_SIZE_MAX} (shortest edge – max)",
        f"Device         : {gpu_name} ({DEVICE})",
        f"Images         : {num_images}",
        f"Warmup runs    : {WARMUP_RUNS}",
        f"Conf threshold : {CONF_THRES}",
        "",
        "-" * 70,
        "INFERENCE SPEED",
        "-" * 70,
        "",
        stat_block("Preprocessing (image read + resize + tensor transfer to GPU)", pre),
        stat_block("Model Forward (RPN + ROI heads + NMS, all on GPU)", inf),
        stat_block("Post-processing (result transfer to CPU)", post),
        stat_block("Total (pre + forward + post)", tot),
        f"  Wall-clock total                          : {wall_total:.2f} s",
        f"  Throughput (wall-clock, loop + I/O incl.)  : {fps_wall:.2f} FPS",
        f"  Throughput (from mean timed pre+fwd+post)  : {fps_timed:.2f} FPS",
        "",
        "-" * 70,
        "VRAM USAGE",
        "-" * 70,
        f"  Allocated (what tensors actually use):",
        f"    Baseline (after warmup) : {vram_before / 1024**2:.1f} MB  ({vram_before / 1024**3:.2f} GB)",
        f"    Peak                    : {vram_peak / 1024**2:.1f} MB  ({vram_peak / 1024**3:.2f} GB)",
        f"    Peak delta (− baseline) : {(vram_peak - vram_before) / 1024**2:.1f} MB  ({(vram_peak - vram_before) / 1024**3:.2f} GB)",
        f"    Current                 : {vram_current / 1024**2:.1f} MB  ({vram_current / 1024**3:.2f} GB)",
        f"",
        f"  Reserved (block held by PyTorch caching allocator; shown in nvidia-smi):",
        f"    Peak reserved           : {vram_reserved_peak / 1024**2:.1f} MB  ({vram_reserved_peak / 1024**3:.2f} GB)",
        f"    Current reserved        : {vram_reserved_current / 1024**2:.1f} MB  ({vram_reserved_current / 1024**3:.2f} GB)",
        "",
        "=" * 70,
    ]

    report = "\n".join(report_lines)

    # ── Write output ──────────────────────────────────────────────────────────
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE.write_text(report, encoding="utf-8")

    print("\n" + report)
    print(f"\nResults saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
