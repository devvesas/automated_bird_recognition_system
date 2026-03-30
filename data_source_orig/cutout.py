"""
Cutout augmentation utility for bird images (review spec)

Purpose
    Generate augmented images by applying safe, bird-specific cutout patches to
    existing images to improve robustness against occlusion and background noise.

High-level behavior (aligned with flipper.py and jitter.py)
    - Process images in a given folder (non-recursive by default; recursive optional).
    - Respect a total image cap (default 1304). Do not exceed (existing + new outputs).
    - Select source images, ignoring already augmented ‘cutout’ outputs by name.
    - Skip images that already have corresponding cutout outputs to avoid duplicates.
    - If creating all planned outputs would exceed the cap, randomly sample to fit.
    - Save augmented images next to the originals as JPEG with a modified name.
    - Print a concise summary of counts and actions.

Inputs
    - Required: path to folder containing images.
  - Optional flags (planned; to be implemented):
        --per-image N        Number of augmented images to create per source (default 1).
        --seed S             Random seed for reproducibility (default: random).
        --cap N              Maximum total images allowed in the folder (default: 1304).
        --recursive          Process images in subfolders (default: off).
        --dry-run            Show planned actions without writing files.
        --apply-prob P       [Deprecated/ignored] First patch always applied; additional patches use fixed probabilities.
        --patches-min A      Minimum number of patches per applied image (default: 1).
        --patches-max B      Maximum number of patches per applied image (default: 3).
        --patch-area-min R   Min patch area as fraction of full image (default: 0.01 = 1%).
        --patch-area-max R   Max patch area as fraction of full image (default: 0.06 = 6%).
        --total-area-cap R   Max total erased area fraction (default: 0.12 = 12%).
        --ar-min R           Min patch aspect ratio h/w (default: 0.3).
        --ar-max R           Max patch aspect ratio h/w (default: 3.3).
        --fill MODE          Fill mode: noise | local-mean | mixed (default: mixed).
        --source-suffix S    Only use images whose basename ends with suffix S as sources.
                            Example: "_flipped" to use only *_flipped.* images. Default: none
                            (use non-flipped originals only; *_flipped.* are ignored as sources).
        --bbox FILE          Optional annotations to avoid covering the bird:
                            - COCO JSON with image file names and bbox [x,y,w,h], or
                            - CSV with columns: file,x,y,w,h (pixels)
        --bbox-format F      One of: coco | csv (inferred from extension if omitted).
        --bbox-overlap-max R Max allowed intersection area ratio with bbox per patch (default: 0.30).

Image detection and naming
    - Consider files with extensions: .jpg, .jpeg, .png, .bmp, .gif, .webp, .tif, .tiff
    - Normalize EXIF orientation before augmentation (so portrait stays portrait).
    - Save outputs as JPEG to ensure consistent viewing; quality ~95, optimize=True.
    - Naming convention:
        * For one augmentation per image (default): ORIGINALNAME_cutout.jpg
        * For multiple augmentations: ORIGINALNAME_cutout_1.jpg, ORIGINALNAME_cutout_2.jpg, ...
    - Existing cutout files are recognized by suffix _cutout(.jpg) or _cutout_#.jpg
      and are excluded from the candidate pool.
    - Files already jittered (_jitter) or flipped (_flipped) count toward total but are
      not considered as source images unless selected via --source-suffix.

Safe cutout guidelines (bird-specific)
  - Patches per image: at least 1, up to 4.
    * Patch count probabilities per image: first = 100%, second = 30%, third = 15%, fourth = 7.5%.
    - Patch area each: 1–6% of image area; cap total erased area ≤ 12%.
    - Aspect ratio (height/width): 0.3–3.3 (avoid super skinny/flat shapes).
    - Placement:
        * Uniform over the image, but if NO bbox is provided: avoid central 50% area
          (center box is the middle 50% of width and 50% of height).
        * If a bird bbox IS provided: ensure overlap of any patch with the bbox ≤ 30%.
  - Apply probability per image: the first patch is always applied; additional patches follow the probabilities above.
    - Fill choices: random noise or local mean (avoid pure black which can be too easy).

Transform details
    - Patch sampling:
        * Sample number of patches uniformly in [patches-min, patches-max].
        * For each patch, sample an area fraction in [patch-area-min, patch-area-max],
          then derive width and height consistent with aspect ratio constraints.
        * Reject and resample if outside image bounds, violates bbox rules, or would
          exceed total-area-cap when combined with prior patches for that image.
    - Placement without bbox:
        * Uniform over full image minus the central-50% rectangle.
    - Placement with bbox:
        * Uniform over full image; any proposed patch whose IoU-area-overlap with
          bbox exceeds --bbox-overlap-max is rejected and resampled.
    - Fill modes:
        * noise: add independent Gaussian noise per pixel/channel with σ≈4/255 (mild),
          quantized to 0..255.
        * local-mean: compute mean color from a small neighborhood around the patch
          (e.g., 11×11 box clipped to image) and fill with that RGB value.
        * mixed: choose noise 50% / local-mean 50% per patch.

Selection logic and limits
    - Compute current counts: plain, flipped, jittered, cutout; total = sum of all.
    - Determine remaining capacity = cap - total (≤ 0 means no-op).
    - Determine sources: default = plain (non-flipped, non-augmented), or filtered by
      --source-suffix. Jittered/cutout files are never sources.
    - For each source without enough cutout outputs, schedule up to --per-image outputs.
    - If scheduled outputs exceed remaining capacity, randomly sample to fit.
    - Write resulting images, reporting successes/failures.

Safety and fidelity
    - EXIF orientation normalized before processing; do not re-embed orientation
      that would cause viewer auto-rotation.
    - Convert to suitable mode for JPEG (RGB). Avoid overly large patches or totals.
    - Clamp pixel values after operations; ensure no banding or severe artifacts.

Dependencies
    - Required: Pillow (PIL)
    - Optional: numpy (for faster noise and mean computations); fallback to PIL-only.

Console output (example)
    --- Image Cutout ---
    Folder: <path>
    Sources: 950, Existing cutout: 100, Total: 1500, Cap: 1304
    Per-image: 1, Planned new: 128 (sampled to fit)
    [progress lines every N images]
    --- Summary ---
    Created: 120/128, Total after: 1620, Elapsed: 9.87s

Implementation status
    This file currently contains the behavior specification only for review.
    After confirmation, the implementation will:
      - parse CLI (including bbox loading), enumerate images, compute plan respecting the cap,
      - sample and apply cutout patches safely per the above rules, and
      - save JPEGs using the described naming and safety measures.
"""

import os
import sys
import time
import random
import argparse
import re
from typing import List, Tuple, Dict, Optional


try:
  import numpy as np  # Optional; used for noise and local mean
  _HAS_NUMPY = True
except Exception:
  np = None  # type: ignore
  _HAS_NUMPY = False


TARGET_TOTAL_DEFAULT = 1250

IMAGE_EXTS = {
  ".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp", ".tif", ".tiff",
}


def is_image_file(filename: str) -> bool:
  return os.path.splitext(filename)[1].lower() in IMAGE_EXTS


def is_jitter_name(filename: str) -> bool:
  name, _ = os.path.splitext(filename)
  lname = name.lower()
  return lname.endswith("_jitter") or "_jitter_" in lname


def is_flipped_name(filename: str) -> bool:
  name, _ = os.path.splitext(filename)
  return name.lower().endswith("_flipped")


def is_cutout_name(filename: str) -> bool:
  name, _ = os.path.splitext(filename)
  lname = name.lower()
  return lname.endswith("_cutout") or "_cutout_" in lname


def get_label_count_from_filename(filename: str) -> int:
  """Extract the label count from filename prefix (e.g., '3_bird.jpg' -> 3).
  Background images with 0_ prefix are treated as 1_ (no objects, but still count as 1 label).
  Returns 1 if no prefix is found (assumes at least 1 label per image)."""
  basename = os.path.basename(filename)
  match = re.match(r'^(\d+)_', basename)
  if match:
    count = int(match.group(1))
    # Treat 0_ (background images) as 1_ for counting purposes
    return 1 if count == 0 else count
  return 1  # Default to 1 label if no prefix


def normalize_exif(img):
  from PIL import ImageOps
  return ImageOps.exif_transpose(img)


def list_images(folder: str, recursive: bool = False) -> List[str]:
  paths: List[str] = []
  if recursive:
    for root, _, files in os.walk(folder):
      for f in files:
        if is_image_file(f):
          paths.append(os.path.join(root, f))
  else:
    for f in os.listdir(folder):
      p = os.path.join(folder, f)
      if os.path.isfile(p) and is_image_file(f):
        paths.append(p)
  return paths


def existing_cutout_indices(original_path: str) -> List[int]:
  directory = os.path.dirname(original_path)
  stem, _ = os.path.splitext(os.path.basename(original_path))
  present: List[int] = []
  for f in os.listdir(directory):
    if not is_image_file(f):
      continue
    name, _ = os.path.splitext(f)
    if name == f"{stem}_cutout":
      present.append(1)
    elif name.startswith(f"{stem}_cutout_"):
      tail = name[len(f"{stem}_cutout_") :]
      if tail.isdigit():
        present.append(int(tail))
  return sorted(set(present))


def dest_name_for(original_path: str, index: int, per_image: int) -> str:
  directory = os.path.dirname(original_path)
  stem, _ = os.path.splitext(os.path.basename(original_path))
  if per_image == 1:
    name = f"{stem}_cutout.jpg"
  else:
    name = f"{stem}_cutout_{index}.jpg"
  return os.path.join(directory, name)


def rect_intersection(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> int:
  ax1, ay1, ax2, ay2 = a
  bx1, by1, bx2, by2 = b
  ix1 = max(ax1, bx1)
  iy1 = max(ay1, by1)
  ix2 = min(ax2, bx2)
  iy2 = min(ay2, by2)
  w = max(0, ix2 - ix1)
  h = max(0, iy2 - iy1)
  return w * h


def central_rect(w: int, h: int) -> Tuple[int, int, int, int]:
  cx1 = int(0.25 * w)
  cy1 = int(0.25 * h)
  cx2 = int(0.75 * w)
  cy2 = int(0.75 * h)
  return (cx1, cy1, cx2, cy2)


def sample_patch(w: int, h: int, area_frac_range: Tuple[float, float], ar_range: Tuple[float, float], rng: random.Random) -> Tuple[int, int, int, int]:
  # Returns x1,y1,x2,y2 with integers, guaranteed within image bounds
  img_area = float(w * h)
  area_frac = rng.uniform(*area_frac_range)
  area = max(1.0, area_frac * img_area)
  # aspect ratio r = h/w within [ar_min, ar_max]
  r = rng.uniform(*ar_range)
  pw = int(max(1.0, (area / r) ** 0.5))
  ph = int(max(1.0, (area * r) ** 0.5))
  pw = min(pw, w)
  ph = min(ph, h)
  if w - pw > 0:
    x1 = rng.randint(0, w - pw)
  else:
    x1 = 0
  if h - ph > 0:
    y1 = rng.randint(0, h - ph)
  else:
    y1 = 0
  return (x1, y1, x1 + pw, y1 + ph)


def compute_local_mean_rgb(img, rect: Tuple[int, int, int, int], pad: int = 10) -> Tuple[int, int, int]:
  from PIL import ImageStat
  x1, y1, x2, y2 = rect
  w, h = img.size
  rx1 = max(0, x1 - pad)
  ry1 = max(0, y1 - pad)
  rx2 = min(w, x2 + pad)
  ry2 = min(h, y2 + pad)
  crop = img.crop((rx1, ry1, rx2, ry2))
  if _HAS_NUMPY:
    arr = np.asarray(crop).astype(np.float32)
    mean = arr.reshape(-1, 3).mean(axis=0)
    return (int(mean[0] + 0.5), int(mean[1] + 0.5), int(mean[2] + 0.5))
  else:
    st = ImageStat.Stat(crop)
    mean = st.mean[:3]
    return (int(mean[0] + 0.5), int(mean[1] + 0.5), int(mean[2] + 0.5))


def fill_patch(img, rect: Tuple[int, int, int, int], mode: str, rng: random.Random):
  from PIL import Image
  x1, y1, x2, y2 = rect
  w, h = x2 - x1, y2 - y1
  if w <= 0 or h <= 0:
    return img
  if img.mode != "RGB":
    img = img.convert("RGB")

  if mode == "local-mean":
    mean_rgb = compute_local_mean_rgb(img, rect)
    patch = Image.new("RGB", (w, h), mean_rgb)
  elif mode == "noise":
    # Use Gaussian noise around local mean to avoid pure black or fixed tones
    mean_rgb = compute_local_mean_rgb(img, rect)
    if _HAS_NUMPY:
      sigma = 25.0  # in 0..255 scale
      base = np.zeros((h, w, 3), dtype=np.float32)
      base[:, :, 0] = mean_rgb[0]
      base[:, :, 1] = mean_rgb[1]
      base[:, :, 2] = mean_rgb[2]
      noise = np.random.normal(0.0, sigma, (h, w, 3)).astype(np.float32)
      arr = np.clip(base + noise, 0.0, 255.0).astype(np.uint8)
      from PIL import Image as PILImage
      patch = PILImage.fromarray(arr, mode="RGB")
    else:
      # Fallback: uniform noise around mean within +-30
      from PIL import Image as PILImage
      def clamp(v):
        return max(0, min(255, v))
      arr = []
      for _ in range(h):
        row = []
        for _ in range(w):
          px = tuple(clamp(mean_rgb[c] + rng.randint(-30, 30)) for c in range(3))
          row.append(px)
        arr.append(row)
      patch = PILImage.new("RGB", (w, h))
      patch.putdata([px for row in arr for px in row])
  else:  # mixed
    # 50/50 choice between noise and local-mean
    chosen = "noise" if rng.random() < 0.5 else "local-mean"
    return fill_patch(img, rect, chosen, rng)

  img.paste(patch, (x1, y1))
  return img


def load_bboxes(path: str) -> Dict[str, List[Tuple[int, int, int, int]]]:
  """Load bboxes mapping from filename -> list of (x1,y1,x2,y2) in pixels.
  Supports COCO JSON (images: file_name, annotations: bbox [x,y,w,h]) or CSV (file,x,y,w,h).
  """
  mapping: Dict[str, List[Tuple[int, int, int, int]]] = {}
  if not path:
    return mapping
  if not os.path.exists(path):
    print(f"[WARN] BBox file not found: {path}")
    return mapping

  _, ext = os.path.splitext(path.lower())
  try:
    if ext == ".json":
      import json
      with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
      id_to_name: Dict[int, str] = {}
      for img in data.get("images", []):
        id_to_name[img.get("id")] = os.path.basename(img.get("file_name", ""))
      for ann in data.get("annotations", []):
        image_id = ann.get("image_id")
        bbox = ann.get("bbox")  # [x,y,w,h]
        if image_id in id_to_name and isinstance(bbox, (list, tuple)) and len(bbox) == 4:
          x, y, w, h = bbox
          rect = (int(x), int(y), int(x + w), int(y + h))
          name = id_to_name[image_id]
          mapping.setdefault(name, []).append(rect)
    elif ext == ".csv":
      import csv
      with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
          name = os.path.basename(row.get("file") or row.get("filename") or row.get("image"))
          if not name:
            continue
          x = float(row.get("x", 0))
          y = float(row.get("y", 0))
          w = float(row.get("w", 0) or row.get("width", 0))
          h = float(row.get("h", 0) or row.get("height", 0))
          rect = (int(x), int(y), int(x + w), int(y + h))
          mapping.setdefault(name, []).append(rect)
    else:
      print(f"[WARN] Unknown bbox format for: {path}")
  except Exception as e:
    print(f"[WARN] Failed to load bboxes from {path}: {e}")
  return mapping


def parse_args(argv: List[str]) -> argparse.Namespace:
  p = argparse.ArgumentParser(
    description="Cutout augmentation with capacity cap, bbox safety, and safe naming.",
    formatter_class=argparse.ArgumentDefaultsHelpFormatter,
  )
  p.add_argument("folder", help="Path to folder containing images")
  p.add_argument("--per-image", type=int, default=1, help="Augmented images per source")
  p.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility")
  p.add_argument("--cap", type=int, default=TARGET_TOTAL_DEFAULT, help="Maximum total images (folder-wide, including existing)")
  p.add_argument("--recursive", action="store_true", help="Process subfolders recursively")
  p.add_argument("--dry-run", action="store_true", help="Preview actions without writing files")
  p.add_argument("--apply-prob", type=float, default=0.5, help="[Deprecated] Ignored: first patch is always applied; further patches have fixed probabilities")
  p.add_argument("--patches-min", type=int, default=1, help="Minimum number of patches per image when applied")
  p.add_argument("--patches-max", type=int, default=3, help="Maximum number of patches per image when applied")
  p.add_argument("--patch-area-min", type=float, default=0.01, help="Min patch area fraction of image (1%=0.01)")
  p.add_argument("--patch-area-max", type=float, default=0.06, help="Max patch area fraction of image (6%=0.06)")
  p.add_argument("--total-area-cap", type=float, default=0.12, help="Max total erased area fraction (12%=0.12)")
  p.add_argument("--ar-min", type=float, default=0.3, help="Min patch aspect ratio h/w")
  p.add_argument("--ar-max", type=float, default=3.3, help="Max patch aspect ratio h/w")
  p.add_argument("--fill", choices=["noise", "local-mean", "mixed"], default="mixed", help="Fill mode for patches")
  p.add_argument("--source-suffix", type=str, default="", help="Only use images with this basename suffix as sources; e.g., '_flipped'. Empty = use non-flipped originals only")
  p.add_argument("--bbox", type=str, default="", help="Optional bbox file (COCO JSON or CSV with file,x,y,w,h)")
  p.add_argument("--bbox-overlap-max", type=float, default=0.30, help="Max allowed overlap ratio with bbox per patch")
  return p.parse_args(argv[1:])


def save_jpeg(img, dest_path: str) -> bool:
  try:
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    img.save(dest_path, format="JPEG", quality=95, optimize=True)
    return True
  except Exception as e:
    print(f"[WARN] Failed to save '{dest_path}': {e}")
    return False


def main(argv: List[str]) -> int:
  start_time = time.time()
  if len(argv) < 2:
    print("Usage: python cutout.py <folder> [--per-image N] [--apply-prob P] [--source-suffix S] [--cap N] [--dry-run] ...")
    return 1

  args = parse_args(argv)
  rng = random.Random(args.seed)

  folder = os.path.abspath(args.folder)
  if not os.path.exists(folder) or not os.path.isdir(folder):
    print(f"[ERROR] Invalid folder: {folder}")
    return 1

  all_paths = list_images(folder, recursive=args.recursive)
  # Classify
  jittered_files: List[str] = []
  flipped_files: List[str] = []
  cutout_files: List[str] = []
  plain_files: List[str] = []
  for p in all_paths:
    fname = os.path.basename(p)
    if is_jitter_name(fname):
      jittered_files.append(p)
    elif is_cutout_name(fname):
      cutout_files.append(p)
    elif is_flipped_name(fname):
      flipped_files.append(p)
    else:
      plain_files.append(p)

  total_current = len(jittered_files) + len(cutout_files) + len(flipped_files) + len(plain_files)
  remaining_capacity = max(0, args.cap - total_current)

  # Build source list based on --source-suffix
  suffix = (args.source_suffix or "").lower()
  sources: List[str] = []
  if suffix:
    def endswith_suffix(path: str) -> bool:
      stem, _ = os.path.splitext(os.path.basename(path))
      return stem.lower().endswith(suffix)
    for p in plain_files:
      if endswith_suffix(p):
        sources.append(p)
    for p in flipped_files:
      if endswith_suffix(p):
        sources.append(p)
  else:
    # Default: use only plain (non-flipped, non-augmented) images
    sources = list(plain_files)

  # Count labels in all current images
  original_labels = sum(get_label_count_from_filename(f) for f in sources)
  cutout_labels = sum(get_label_count_from_filename(f) for f in cutout_files)
  jittered_labels = sum(get_label_count_from_filename(f) for f in jittered_files)
  flipped_labels = sum(get_label_count_from_filename(f) for f in flipped_files)
  total_labels_current = original_labels + cutout_labels + jittered_labels + flipped_labels
  remaining_label_capacity = max(0, args.cap - total_labels_current)

  print("--- Image Cutout ---")
  print(f"Folder: {folder}")
  print(f"Source images:            {len(sources)} ({original_labels} labels)")
  print(f"Existing cutout:          {len(cutout_files)} ({cutout_labels} labels)")
  print(f"Existing jittered:        {len(jittered_files)} ({jittered_labels} labels)")
  print(f"Existing flipped:         {len(flipped_files)} ({flipped_labels} labels)")
  print(f"Total labels now:         {total_labels_current}")
  print(f"Label cap:                {args.cap}")
  print(f"Per-image outputs:        {args.per_image}")
  print(f"Patch probabilities:      1st=100%, 2nd=30%, 3rd=15%, 4th=7.5% (max 4)")
  print(f"Source suffix:            {'<none>' if not suffix else suffix}")
  print(f"Remaining label capacity: {remaining_label_capacity}")

  if remaining_label_capacity <= 0 or args.per_image <= 0:
    print("Nothing to do: no label capacity or per-image <= 0")
    print(f"Elapsed: {time.time() - start_time:.2f}s")
    return 0

  # Build planned outputs with label counts: (src_path, index, label_count)
  # Store as dict for easier lookup: (src_path, index) -> label_count
  cutout_candidates: Dict[Tuple[str, int], int] = {}
  for src in sources:
    present = existing_cutout_indices(src)
    if args.per_image == 1:
      needed = [] if 1 in present else [1]
    else:
      needed = [i for i in range(1, args.per_image + 1) if i not in present]
    for i in needed:
      label_count = get_label_count_from_filename(src)
      cutout_candidates[(src, i)] = label_count

  total_candidate_labels = sum(cutout_candidates.values())
  if not cutout_candidates:
    print("No new cutout outputs needed (all already exist).")
    print(f"Elapsed: {time.time() - start_time:.2f}s")
    return 0

  print(f"Cutout candidates:        {len(cutout_candidates)} images ({total_candidate_labels} labels)")

  # Sort candidates by label count (descending) - prioritize images with more labels
  sorted_candidates = sorted(cutout_candidates.items(), key=lambda x: x[1], reverse=True)

  # Select images to cutout based on remaining label capacity
  selected = []
  labels_to_add = 0
  for (src, idx), label_count in sorted_candidates:
    if labels_to_add + label_count <= remaining_label_capacity:
      selected.append((src, idx))
      labels_to_add += label_count
    elif labels_to_add < remaining_label_capacity:
      # Partial capacity remains but this image would exceed it
      # Skip to find smaller ones
      continue

  if not selected:
    print(f"Cannot cutout any images: smallest candidate has {sorted_candidates[-1][1]} labels, but only {remaining_label_capacity} labels remaining.")
    print(f"Elapsed: {time.time() - start_time:.2f}s")
    return 0

  # Try to fill remaining space with smaller images
  if labels_to_add < remaining_label_capacity and len(selected) < len(cutout_candidates):
    for (src, idx), label_count in reversed(sorted_candidates):
      if (src, idx) not in selected and labels_to_add + label_count <= remaining_label_capacity:
        selected.append((src, idx))
        labels_to_add += label_count

  planned = selected
  print(f"Will create {len(planned)} cutout images (adding {labels_to_add} labels, prioritizing higher label counts).")

  if args.dry_run:
    for idx, (src, i) in enumerate(planned[:20], start=1):
      print(f"[DRY-RUN {idx}/{len(planned)}] {os.path.basename(src)} -> {os.path.basename(dest_name_for(src, i, args.per_image))}")
    if len(planned) > 20:
      print(f"[DRY-RUN] ... and {len(planned) - 20} more")
    print("Dry run complete; no files written.")
    print(f"Elapsed: {time.time() - start_time:.2f}s")
    return 0

  # Load bboxes if provided
  bbox_map: Dict[str, List[Tuple[int, int, int, int]]] = {}
  if args.bbox:
    bbox_map = load_bboxes(args.bbox)

  successes = 0
  failures = 0
  labels_added = 0
  try:
    from PIL import Image
    from PIL import ImageFile
    ImageFile.LOAD_TRUNCATED_IMAGES = True
  except Exception as e:
    print(f"[ERROR] Pillow (PIL) is required but not available: {e}")
    return 1

  for count, (src, i) in enumerate(planned, start=1):
    dest = dest_name_for(src, i, args.per_image)
    try:
      with Image.open(src) as im:
        # EXIF normalize
        im = normalize_exif(im)
        if im.mode != "RGB":
          im = im.convert("RGB")
        W, H = im.size

        # Determine number of patches: 1st always, then 2nd with 30%, 3rd with 15%, 4th with 7.5%
        n_patches = 1
        if rng.random() < 0.30:
          n_patches += 1
          if rng.random() < 0.15:
            n_patches += 1
            if rng.random() < 0.075:
              n_patches += 1
        n_patches = min(4, n_patches)
        area_frac_range = (max(0.0, args.patch_area_min), max(args.patch_area_min, args.patch_area_max))
        ar_range = (max(1e-3, args.ar_min), max(args.ar_min, args.ar_max))
        total_area_limit = args.total_area_cap * (W * H)
        total_area_accum = 0.0

        # Center avoidance if no bbox
        center_rect = central_rect(W, H)
        # Collect accepted rects
        rects: List[Tuple[int, int, int, int]] = []

        # Attach bbox list (by base name)
        fname = os.path.basename(src)
        bboxes = bbox_map.get(fname, [])

        attempts = 0
        max_attempts = 60 * n_patches
        while len(rects) < n_patches and attempts < max_attempts:
          attempts += 1
          r = sample_patch(W, H, area_frac_range, ar_range, rng)
          x1, y1, x2, y2 = r
          pw = x2 - x1
          ph = y2 - y1
          if pw <= 0 or ph <= 0:
            continue
          area = pw * ph
          if total_area_accum + area > total_area_limit + 1e-6:
            continue

          # Avoid center if no bbox input
          if not bboxes:
            if rect_intersection(r, center_rect) > 0:
              continue
          else:
            # Ensure overlap with any bbox <= threshold relative to patch area
            ok = True
            for bb in bboxes:
              inter = rect_intersection(r, bb)
              if inter / float(area) > args.bbox_overlap_max:
                ok = False
                break
            if not ok:
              continue

          # Also avoid overlapping too much with existing rects (>50% of smaller area)
          ok = True
          for rr in rects:
            inter = rect_intersection(r, rr)
            if inter > 0 and inter / float(min(area, (rr[2]-rr[0])*(rr[3]-rr[1]))) > 0.5:
              ok = False
              break
          if not ok:
            continue

          rects.append(r)
          total_area_accum += area

        # If no rects were found, place a minimal fallback patch near a corner
        if not rects:
          # Minimal patch ~1% area using ar=1, placed at top-left while respecting center/bbox if possible
          area_frac = max(0.005, area_frac_range[0])
          area = area_frac * (W * H)
          side = int(max(1.0, area ** 0.5))
          side = min(side, W, H)
          # Try a few corner candidates
          candidates = [
            (0, 0, side, side),
            (W - side, 0, W, side),
            (0, H - side, side, H),
            (W - side, H - side, W, H),
          ]
          chosen = None
          for r in candidates:
            # Avoid center overlap if no bbox
            if not bboxes and rect_intersection(r, center_rect) > 0:
              continue
            # With bbox, ensure overlap <= threshold
            if bboxes:
              ok = True
              area = (r[2] - r[0]) * (r[3] - r[1])
              for bb in bboxes:
                inter = rect_intersection(r, bb)
                if inter / float(area) > args.bbox_overlap_max:
                  ok = False
                  break
              if not ok:
                continue
            chosen = r
            break
          if chosen is None:
            # Last resort: pick the smallest candidate regardless
            chosen = candidates[0]
          rects = [chosen]

        # Fill patches
        base_mode = args.fill
        for idx_r, r in enumerate(rects):
          # Ensure the first patch is clearly visible when using mixed by forcing noise fill
          if base_mode == "mixed":
            mode = "noise" if idx_r == 0 else ("noise" if rng.random() < 0.5 else "local-mean")
          else:
            mode = base_mode
          im = fill_patch(im, r, mode, rng)

      ok = save_jpeg(im, dest)
      if ok:
        successes += 1
        label_count = cutout_candidates[(src, i)]
        labels_added += label_count
        if successes <= 10 or successes % 50 == 0 or successes == len(planned):
          print(f"[{successes}/{len(planned)}] Created: {os.path.basename(dest)} (patches={len(rects)}, {label_count} labels)")
      else:
        failures += 1
    except Exception as e:
      print(f"[WARN] Failed to process '{src}': {e}")
      failures += 1

  new_total_labels = total_labels_current + labels_added
  new_total_images = total_current + successes
  print("--- Summary ---")
  print(f"Cutout successfully: {successes}/{len(planned)} images (failures: {failures})")
  print(f"Labels added:        {labels_added}")
  print(f"Total labels after:  {new_total_labels} (cap {args.cap})")
  print(f"Total images after:  {new_total_images}")
  print(f"Elapsed: {time.time() - start_time:.2f}s")
  return 0


if __name__ == "__main__":
  sys.exit(main(sys.argv))
