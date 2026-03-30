"""
YOLOv7 Computational Performance Test
Measures inference speed (preprocessing, model inference, post-processing)
and VRAM usage on speed_test images.
"""

import sys
import os
import time
from pathlib import Path
from datetime import datetime

import numpy as np
import cv2
import torch
import torch.backends.cudnn as cudnn

# Add yolov7 repo to path
YOLOV7_DIR = Path(__file__).parent / "yolov7"
sys.path.insert(0, str(YOLOV7_DIR))

from models.experimental import attempt_load
from utils.datasets import LoadImages
from utils.general import check_img_size, non_max_suppression, set_logging
from utils.torch_utils import select_device, time_synchronized, TracedModel

# ─── Config ───────────────────────────────────────────────────────────────────
WEIGHTS     = Path(r"D:\workspace\bird_detection\data\best_weights\YOLOV7\best_stage2.pt")
SOURCE      = Path(r"D:\workspace\bird_detection\data\speed_test")
OUTPUT_FILE = Path(r"D:\workspace\bird_detection\data\speed_test_results\YOLOv7_results.txt")
IMG_SIZE    = 800
DEVICE      = "0"
CONF_THRES  = 0.5
IOU_THRES   = 0.5
WARMUP_RUNS = 10   # warmup iterations before timing


def main():
    set_logging()
    device = select_device(DEVICE)
    half = device.type != 'cpu'

    # ── Load model ────────────────────────────────────────────────────────────
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.empty_cache()

    model = attempt_load(str(WEIGHTS), map_location=device)
    stride = int(model.stride.max())
    imgsz = check_img_size(IMG_SIZE, s=stride)
    model = TracedModel(model, device, IMG_SIZE)

    if half:
        model.half()

    # ── Dataloader ────────────────────────────────────────────────────────────
    dataset = LoadImages(str(SOURCE), img_size=imgsz, stride=stride)

    # ── Warmup ────────────────────────────────────────────────────────────────
    if device.type != 'cpu':
        dummy = torch.zeros(1, 3, imgsz, imgsz).to(device).type_as(next(model.parameters()))
        for _ in range(WARMUP_RUNS):
            model(dummy)
        torch.cuda.synchronize()

    # Reset VRAM tracking after warmup (model already loaded)
    torch.cuda.reset_peak_memory_stats(device)
    vram_before = torch.cuda.memory_allocated(device)

    # ── Timing arrays ─────────────────────────────────────────────────────────
    preprocess_times = []
    inference_times  = []
    nms_times        = []
    total_times      = []

    num_images = 0

    print(f"Running speed test on {SOURCE} ...")
    wall_start = time.perf_counter()

    for path, img, im0s, vid_cap in dataset:
        # ── Preprocessing ─────────────────────────────────────────────────────
        t_pre_start = time_synchronized()

        img = torch.from_numpy(img).to(device)
        img = img.half() if half else img.float()
        img /= 255.0
        if img.ndimension() == 3:
            img = img.unsqueeze(0)

        t_pre_end = time_synchronized()

        # ── Inference ─────────────────────────────────────────────────────────
        t_inf_start = time_synchronized()
        with torch.inference_mode():
            pred = model(img)[0]
        t_inf_end = time_synchronized()

        # ── Post-processing (NMS) ─────────────────────────────────────────────
        t_nms_start = time_synchronized()
        pred = non_max_suppression(pred, CONF_THRES, IOU_THRES)
        t_nms_end = time_synchronized()

        # ── Record ────────────────────────────────────────────────────────────
        pre_ms  = (t_pre_end - t_pre_start) * 1000
        inf_ms  = (t_inf_end - t_inf_start) * 1000
        nms_ms  = (t_nms_end - t_nms_start) * 1000
        tot_ms  = pre_ms + inf_ms + nms_ms

        preprocess_times.append(pre_ms)
        inference_times.append(inf_ms)
        nms_times.append(nms_ms)
        total_times.append(tot_ms)

        num_images += 1
        if num_images % 20 == 0:
            print(f"  processed {num_images} images ...")

    wall_end = time.perf_counter()
    wall_total = wall_end - wall_start

    # ── VRAM ──────────────────────────────────────────────────────────────────
    vram_peak = torch.cuda.max_memory_allocated(device)
    vram_current = torch.cuda.memory_allocated(device)
    vram_reserved_peak = torch.cuda.max_memory_reserved(device)
    vram_reserved_current = torch.cuda.memory_reserved(device)
    gpu_name = torch.cuda.get_device_name(device)

    # ── Statistics ────────────────────────────────────────────────────────────
    pre  = np.array(preprocess_times)
    inf  = np.array(inference_times)
    nms  = np.array(nms_times)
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

    fps_wall = num_images / wall_total
    fps_timed = 1000.0 / tot.mean()

    report_lines = [
        "=" * 70,
        "YOLOv7 — Computational Performance Test",
        "=" * 70,
        f"Date           : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Model          : YOLOv7 (traced, FP16)",
        f"Weights        : {WEIGHTS.name}",
        f"Image size     : {IMG_SIZE}",
        f"Device         : {gpu_name} (CUDA {DEVICE})",
        f"Images         : {num_images}",
        f"Warmup runs    : {WARMUP_RUNS}",
        f"Conf threshold : {CONF_THRES}",
        f"IoU threshold  : {IOU_THRES}",
        "",
        "-" * 70,
        "INFERENCE SPEED",
        "-" * 70,
        "",
        stat_block("Preprocessing (tensor transfer, cast, normalize; excludes image I/O)", pre),
        stat_block("Model Inference", inf),
        stat_block("Post-processing (NMS)", nms),
        stat_block("Total (pre + inf + nms)", tot),
        f"  Wall-clock total                          : {wall_total:.2f} s",
        f"  Throughput (wall-clock, loop + I/O incl.)  : {fps_wall:.2f} FPS",
        f"  Throughput (from mean timed pre+inf+nms)   : {fps_timed:.2f} FPS",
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
