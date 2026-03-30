"""
Deformable DETR — Computational Performance Test
Measures inference speed (preprocessing, model forward, post-processing)
and VRAM usage on speed_test images.
"""

import sys
import time
from pathlib import Path
from datetime import datetime

import numpy as np
import cv2
import torch
from PIL import Image
import torchvision.transforms.functional as TF

# Add Deformable-DETR repo to path
DDETR_DIR = Path(__file__).parent / "Deformable-DETR"
sys.path.insert(0, str(DDETR_DIR))

from models.deformable_detr import DeformableDETR, PostProcess
from models.backbone import build_backbone
from models.deformable_transformer import build_deforamble_transformer
from util.misc import NestedTensor, nested_tensor_from_tensor_list

# ─── Config ───────────────────────────────────────────────────────────────────
WEIGHTS      = Path(r"D:\workspace\bird_detection\data\best_weights\D-DETR\checkpoint_best_fine_tune.pth")
SOURCE       = Path(r"D:\workspace\bird_detection\data\speed_test")
OUTPUT_FILE  = Path(r"D:\workspace\bird_detection\data\speed_test_results\D-DETR_results.txt")
IMG_SHORT    = 800     # resize shortest edge
IMG_MAX      = 1024    # max longest edge
DEVICE       = "cuda:0"
WARMUP_RUNS  = 10
# ImageNet normalization (same as D-DETR training)
IMG_MEAN = [0.485, 0.456, 0.406]
IMG_STD  = [0.229, 0.224, 0.225]


def _get_size_with_aspect_ratio(image_size, size, max_size=None):
    """Reproduce D-DETR's resize logic (shortest edge = size, longest ≤ max_size)."""
    w, h = image_size
    if max_size is not None:
        min_orig = float(min(w, h))
        max_orig = float(max(w, h))
        if max_orig / min_orig * size > max_size:
            size = int(round(max_size * min_orig / max_orig))
    if (w <= h and w == size) or (h <= w and h == size):
        return h, w
    if w < h:
        ow = size
        oh = int(size * h / w)
    else:
        oh = size
        ow = int(size * w / h)
    return oh, ow


def build_model_from_checkpoint(checkpoint_path, device):
    """Build model + PostProcess and load checkpoint weights."""
    import argparse

    # Default args matching the D-DETR training defaults
    args = argparse.Namespace(
        backbone='resnet50',
        dilation=False,
        position_embedding='sine',
        position_embedding_scale=2 * np.pi,
        num_feature_levels=4,
        enc_layers=6,
        dec_layers=6,
        dim_feedforward=1024,
        hidden_dim=256,
        dropout=0.1,
        nheads=8,
        num_queries=300,
        dec_n_points=4,
        enc_n_points=4,
        masks=False,
        aux_loss=True,
        with_box_refine=False,
        two_stage=False,
        dataset_file='coco',
        device=str(device),
        lr_backbone=2e-5,
    )

    backbone = build_backbone(args)
    transformer = build_deforamble_transformer(args)

    # num_classes=91 matches COCO default used during training
    model = DeformableDETR(
        backbone, transformer,
        num_classes=91,
        num_queries=args.num_queries,
        num_feature_levels=args.num_feature_levels,
        aux_loss=args.aux_loss,
        with_box_refine=args.with_box_refine,
        two_stage=args.two_stage,
    )

    checkpoint = torch.load(str(checkpoint_path), map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint['model'], strict=False)
    model.to(device)
    model.eval()

    postprocessor = PostProcess().to(device).eval()
    return model, postprocessor


def preprocess_image(pil_img):
    """Resize + normalize a PIL image exactly like D-DETR val transform."""
    w, h = pil_img.size
    new_h, new_w = _get_size_with_aspect_ratio((w, h), IMG_SHORT, IMG_MAX)
    pil_img = TF.resize(pil_img, (new_h, new_w))
    img_tensor = TF.to_tensor(pil_img)                       # [3, H, W]  float32 0-1
    img_tensor = TF.normalize(img_tensor, IMG_MEAN, IMG_STD)  # ImageNet norm
    return img_tensor, (h, w)   # return original size for PostProcess


def main():
    device = torch.device(DEVICE)
    cuda_device = device.index if device.index is not None else 0

    # ── Load model ────────────────────────────────────────────────────────────
    model, postprocessor = build_model_from_checkpoint(WEIGHTS, device)

    # Reset VRAM stats now that CUDA context is initialized
    torch.cuda.reset_peak_memory_stats(cuda_device)
    torch.cuda.empty_cache()

    # ── Collect image paths ───────────────────────────────────────────────────
    extensions = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif", "*.tiff")
    image_paths = sorted(p for ext in extensions for p in SOURCE.glob(ext))
    assert len(image_paths) > 0, f"No images found in {SOURCE}"

    # ── Warmup ────────────────────────────────────────────────────────────────
    dummy = torch.zeros(1, 3, IMG_SHORT, IMG_SHORT, device=device)
    mask  = torch.zeros(1, IMG_SHORT, IMG_SHORT, dtype=torch.bool, device=device)
    dummy_nested = NestedTensor(dummy, mask)
    for _ in range(WARMUP_RUNS):
        with torch.inference_mode():
            model(dummy_nested)
    torch.cuda.synchronize()

    # Reset VRAM tracking after warmup
    torch.cuda.reset_peak_memory_stats(cuda_device)
    vram_before = torch.cuda.memory_allocated(cuda_device)

    # ── Timing arrays ─────────────────────────────────────────────────────────
    preprocess_times  = []   # image read + resize + normalize + to GPU
    inference_times   = []   # model forward
    postprocess_times = []   # PostProcess (top-k + box decode) + CPU transfer
    total_times       = []

    num_images = 0

    print(f"Running speed test on {SOURCE}  ({len(image_paths)} images) ...")
    wall_start = time.perf_counter()

    for img_path in image_paths:
        # ── Preprocessing ─────────────────────────────────────────────────────
        torch.cuda.synchronize()
        t0 = time.perf_counter()

        pil_img = Image.open(str(img_path)).convert("RGB")
        img_tensor, (orig_h, orig_w) = preprocess_image(pil_img)
        # nested_tensor_from_tensor_list handles padding + mask
        samples = nested_tensor_from_tensor_list([img_tensor]).to(device)

        torch.cuda.synchronize()
        t1 = time.perf_counter()

        # ── Model forward ─────────────────────────────────────────────────────
        t2 = time.perf_counter()
        with torch.inference_mode():
            outputs = model(samples)
        torch.cuda.synchronize()
        t3 = time.perf_counter()

        # ── Post-processing (top-k + box decode + CPU transfer) ───────────────
        t4 = time.perf_counter()
        target_sizes = torch.tensor([[orig_h, orig_w]], device=device)
        with torch.inference_mode():
            results = postprocessor(outputs, target_sizes)
        _ = results[0]['scores'].cpu()
        _ = results[0]['labels'].cpu()
        _ = results[0]['boxes'].cpu()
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
        "Deformable DETR — Computational Performance Test",
        "=" * 70,
        f"Date           : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Model          : Deformable DETR  ResNet-50 backbone (FP32)",
        f"Weights        : {WEIGHTS.name}",
        f"Image size     : {IMG_SHORT}–{IMG_MAX} (shortest edge – max)",
        f"Device         : {gpu_name} ({DEVICE})",
        f"Images         : {num_images}",
        f"Warmup runs    : {WARMUP_RUNS}",
        "",
        "-" * 70,
        "INFERENCE SPEED",
        "-" * 70,
        "",
        stat_block("Preprocessing (image read + resize + normalize + GPU transfer)", pre),
        stat_block("Model Forward (backbone + encoder + decoder)", inf),
        stat_block("Post-processing (top-k + box decode + CPU transfer)", post),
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
