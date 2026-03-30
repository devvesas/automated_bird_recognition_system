"""
Photometric jitter augmentation utility

Purpose
	Generate augmented images by applying photometric variations to existing images
	to mimic different lighting conditions (useful for birds varying with light).

High-level behavior (similar to flipper.py)
	- Non-recursively process images in a given folder.
	- Respect a total image cap (default 1304). Do not exceed (original + existing aug + new aug).
	- Skip files that already have corresponding jittered outputs.
		- Do not use images matching the pattern `*_flipped.*` as sources (ignore flipped inputs).
	- If creating all possible jittered images would exceed the cap, randomly sample
	  a subset to match the remaining capacity.
	- Save augmented images next to the originals as JPEG with a modified name.
	- Print a concise summary of counts and actions.

Inputs
	- Required: path to folder containing images.
	- Optional flags:
		--per-image N        Number of augmented images to create per original (default 1).
		--seed S             Random seed for reproducibility (default: random).
		--strength LEVEL     Overall jitter strength: low | med | high | mixed (default: mixed).
		--source-suffix S    Only use images whose basename ends with suffix S as sources.
		                    Example: "_flipped" to use only *_flipped.* images. Default: none (use
		                    non-flipped originals only; *_flipped.* are ignored as sources).
		--grayscale-p P      Probability to apply random grayscale (default: 0.15).
		--noise-p P          Probability to add mild Gaussian noise (default: 0.35).
		--blur-p P           Probability to apply mild Gaussian blur (default: 0.30).
		--cap N              Maximum total images allowed in the folder (default: 1304).
		--recursive          If set, process images in subfolders as well (default: off).
		--dry-run            Show what would be created without writing files.

Image detection and naming
	- Consider files with extensions: .jpg, .jpeg, .png, .bmp, .gif, .webp, .tif, .tiff
	- Normalize EXIF orientation before augmentation (so portrait stays portrait).
	- Save outputs as JPEG to ensure consistent viewing; quality ~95, optimize=True.
	- Naming convention:
		* For one augmentation per image (default): ORIGINALNAME_jitter.jpg
		* For multiple augmentations: ORIGINALNAME_jitter_1.jpg, ORIGINALNAME_jitter_2.jpg, ...
		- Existing jittered files are recognized by suffix _jitter(.jpg) or _jitter_#.jpg
			and are excluded from the candidate pool.
		- Files already flipped by flipper (suffix `_flipped` before the extension) are
			not considered as source images for jitter (they are ignored as inputs).

Transformations (photometric only; geometric shape and size remain unchanged)
	Applied in a randomized order with parameter ranges depending on --strength:
	- Brightness jitter
		* Multiply luminance by a factor (low: 0.9–1.1, med: 0.8–1.2, high: 0.7–1.3)
	- Contrast jitter
		* Adjust global contrast (low: 0.9–1.1, med: 0.85–1.15, high: 0.75–1.25)
	- Saturation jitter
		* Modify color saturation (low: 0.9–1.1, med: 0.8–1.2, high: 0.7–1.3)
	- Hue jitter
		* Shift hue in small degrees (low: ±3°, med: ±6°, high: ±10°) with wrap-around.
	- Gamma correction
		* Apply gamma (low: 0.95–1.05, med: 0.9–1.1, high: 0.85–1.15)
	- White balance shift
		* Mild color temperature shift toward warmer/cooler tones via channel gains or
		  gray-world adjustment (subtle; preserves realism).
	- Random grayscale (probability --grayscale-p)
		* Convert to grayscale and optionally blend with original (~0.3–0.7 alpha) to keep detail.
	- Mild Gaussian noise (probability --noise-p)
		* Add channel-wise Gaussian noise (low: σ=2/255, med: σ=4/255, high: σ=6/255),
		  clamped to [0,1] before saving.
	- Mild Gaussian blur (probability --blur-p)
		* Apply small-radius blur (low: r=0.5, med: r=0.8, high: r=1.2). Keep bird detail.

	Notes on strength levels
		- low, med, high: use the parameter ranges listed above.
		- mixed: per-image selection with distribution 20% low, 70% med, 10% high.

Selection logic and limits
	- Compute current counts: originals, existing jittered, total.
	- Determine remaining capacity = cap - total.
	- For each original without enough jittered outputs, schedule up to --per-image outputs.
	- If scheduled outputs exceed remaining capacity, randomly sample to fit.
	- Write resulting images, reporting successes/failures.

Safety and fidelity
	- EXIF orientation normalized before processing; do not re-embed orientation
	  that would cause viewer auto-rotation.
	- Convert to suitable mode for JPEG (RGB). Avoid aggressive parameter ranges.
	- Clamp pixel values after operations; ensure no banding or severe artifacts.

Dependencies
	- Required: Pillow (PIL)
	- Optional: numpy (for faster noise operations); if missing, fall back to PIL-only.

Console output (example)
	--- Image Jitter ---
	Folder: <path>
	Originals: 1000, Existing jittered: 304, Total: 304, Cap: 1304
	Per-image: 1, Planned new: 228 (randomly sampled if needed)
	[progress lines every N images]
	--- Summary ---
	Created: 304/304, Total after: 1304, Elapsed: 12.34s

Implementation status
		Implemented as described:
			- Parses CLI, enumerates images, computes plan respecting the cap,
			- Applies the listed photometric transforms (with EXIF normalization), and
			- Saves JPEGs using the described naming and safety measures.
"""

import os
import sys
import time
import random
import argparse
import re
from typing import List, Tuple, Dict, Optional


try:
	import numpy as np  # Optional; used for noise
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


def clamp01_array(arr):
	return np.clip(arr, 0.0, 1.0)


def gamma_correction(img, gamma: float):
	from PIL import Image
	# Ensure RGB
	if img.mode != "RGB":
		img = img.convert("RGB")
	inv_gamma = 1.0 / max(gamma, 1e-6)
	# Build LUT for speed
	lut = [int((i / 255.0) ** gamma * 255.0 + 0.5) for i in range(256)]
	return img.point(lut * 3)


def adjust_hue(img, degrees: float):
	from PIL import Image
	# Hue shift by degrees, convert to HSV and shift H
	if img.mode != "RGB":
		img = img.convert("RGB")
	h = degrees / 360.0
	hsv = img.convert("HSV")
	h_band, s_band, v_band = hsv.split()
	# Shift hue
	def shift_hue(p):
		return int((p / 255.0 + h) % 1.0 * 255.0)
	h_band = h_band.point(shift_hue)
	hsv = Image.merge("HSV", (h_band, s_band, v_band))
	return hsv.convert("RGB")


def white_balance_shift(img, gain_r: float, gain_g: float, gain_b: float):
	from PIL import Image
	if img.mode != "RGB":
		img = img.convert("RGB")
	# Apply per-channel gains; clamp to [0,255]
	r, g, b = img.split()
	r = r.point(lambda p: max(0, min(255, int(p * gain_r))))
	g = g.point(lambda p: max(0, min(255, int(p * gain_g))))
	b = b.point(lambda p: max(0, min(255, int(p * gain_b))))
	return Image.merge("RGB", (r, g, b))


def random_grayscale_blend(img, alpha: float):
	from PIL import Image
	if img.mode != "RGB":
		img = img.convert("RGB")
	g = img.convert("L").convert("RGB")
	return Image.blend(img, g, alpha)


def add_gaussian_noise(img, sigma: float) -> Optional["Image.Image"]:
	# sigma is in [0, 1] domain (relative to 1.0)
	from PIL import Image
	if img.mode != "RGB":
		img = img.convert("RGB")
	if _HAS_NUMPY:
		arr = np.asarray(img).astype(np.float32) / 255.0
		noise = np.random.normal(0.0, sigma, arr.shape).astype(np.float32)
		arr = clamp01_array(arr + noise)
		arr = (arr * 255.0 + 0.5).astype(np.uint8)
		return Image.fromarray(arr, mode="RGB")
	else:
		# Fallback: skip noise if numpy isn't available
		print("[INFO] numpy not available; skipping noise operation.")
		return img


def gaussian_blur(img, radius: float):
	from PIL import ImageFilter
	return img.filter(ImageFilter.GaussianBlur(radius=radius))


def apply_jitter_pipeline(img, strength: str, p_gray: float, p_noise: float, p_blur: float, rng: random.Random):
	# Normalize EXIF first
	from PIL import Image, ImageEnhance
	img = normalize_exif(img)
	if img.mode != "RGB":
		img = img.convert("RGB")

	# Parameter ranges by strength
	strength = strength.lower()
	if strength == "low":
		br_range = (0.9, 1.1)
		ct_range = (0.9, 1.1)
		sat_range = (0.9, 1.1)
		hue_deg = 3
		gamma_range = (0.95, 1.05)
		noise_sigma = 2.0 / 255.0
		blur_radius = 0.5
		wb_gain = 0.05
	elif strength == "high":
		br_range = (0.7, 1.3)
		ct_range = (0.75, 1.25)
		sat_range = (0.7, 1.3)
		hue_deg = 10
		gamma_range = (0.85, 1.15)
		noise_sigma = 6.0 / 255.0
		blur_radius = 1.2
		wb_gain = 0.12
	else:  # medium
		br_range = (0.8, 1.2)
		ct_range = (0.85, 1.15)
		sat_range = (0.8, 1.2)
		hue_deg = 6
		gamma_range = (0.9, 1.1)
		noise_sigma = 4.0 / 255.0
		blur_radius = 0.8
		wb_gain = 0.08

	# Randomize operation order lightly by shuffling a sequence of ids
	ops = [
		"brightness", "contrast", "saturation", "hue", "gamma", "white_balance"
	]
	rng.shuffle(ops)

	for op in ops:
		if op == "brightness":
			factor = rng.uniform(*br_range)
			img = ImageEnhance.Brightness(img).enhance(factor)
		elif op == "contrast":
			factor = rng.uniform(*ct_range)
			img = ImageEnhance.Contrast(img).enhance(factor)
		elif op == "saturation":
			factor = rng.uniform(*sat_range)
			img = ImageEnhance.Color(img).enhance(factor)
		elif op == "hue":
			deg = rng.uniform(-hue_deg, hue_deg)
			img = adjust_hue(img, deg)
		elif op == "gamma":
			g = rng.uniform(*gamma_range)
			img = gamma_correction(img, g)
		elif op == "white_balance":
			# Choose slight warm or cool shift
			sign = -1.0 if rng.random() < 0.5 else 1.0
			# Bias R and B in opposite directions, keep G near 1
			gain_r = 1.0 + sign * wb_gain
			gain_g = 1.0
			gain_b = 1.0 - sign * wb_gain
			img = white_balance_shift(img, gain_r, gain_g, gain_b)

	# Probabilistic operations
	if rng.random() < p_gray:
		alpha = rng.uniform(0.3, 0.7)
		img = random_grayscale_blend(img, alpha)

	if rng.random() < p_noise:
		img = add_gaussian_noise(img, noise_sigma)

	if rng.random() < p_blur:
		img = gaussian_blur(img, blur_radius)

	if img.mode != "RGB":
		img = img.convert("RGB")
	return img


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


def classify_paths(paths: List[str]) -> Tuple[List[str], List[str]]:
	originals: List[str] = []
	jittered: List[str] = []
	for p in paths:
		fname = os.path.basename(p)
		if is_jitter_name(fname):
			jittered.append(p)
		elif is_flipped_name(fname):
			# Ignore flipped inputs as sources; they also count toward total
			pass
		else:
			originals.append(p)
	return originals, jittered


def dest_name_for(original_path: str, index: int, per_image: int) -> str:
	# index starts from 1
	directory = os.path.dirname(original_path)
	stem, _ = os.path.splitext(os.path.basename(original_path))
	if per_image == 1:
		name = f"{stem}_jitter.jpg"
	else:
		name = f"{stem}_jitter_{index}.jpg"
	return os.path.join(directory, name)


def existing_jitter_indices(original_path: str) -> List[int]:
	directory = os.path.dirname(original_path)
	stem, _ = os.path.splitext(os.path.basename(original_path))
	# Check for both _jitter.jpg and _jitter_#.jpg
	present: List[int] = []
	# Fast scan directory names only
	for f in os.listdir(directory):
		if not is_image_file(f):
			continue
		name, ext = os.path.splitext(f)
		if name == f"{stem}_jitter":
			present.append(1)
		elif name.startswith(f"{stem}_jitter_"):
			tail = name[len(f"{stem}_jitter_") :]
			if tail.isdigit():
				present.append(int(tail))
	present = sorted(set(present))
	return present


def save_jpeg(img, dest_path: str) -> bool:
	try:
		# Ensure directory exists
		os.makedirs(os.path.dirname(dest_path), exist_ok=True)
		# Do not propagate EXIF orientation
		img.save(dest_path, format="JPEG", quality=95, optimize=True)
		return True
	except Exception as e:
		print(f"[WARN] Failed to save '{dest_path}': {e}")
		return False


def parse_args(argv: List[str]) -> argparse.Namespace:
	p = argparse.ArgumentParser(
		description="Photometric jitter augmentation with capacity cap and safe naming.",
		formatter_class=argparse.ArgumentDefaultsHelpFormatter,
	)
	p.add_argument("folder", help="Path to folder containing images")
	p.add_argument("--per-image", type=int, default=1, help="Augmented images per original")
	p.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility")
	p.add_argument("--strength", choices=["low", "med", "high", "mixed"], default="mixed", help="Overall jitter strength or distribution")
	p.add_argument("--grayscale-p", type=float, default=0.15, help="Probability of grayscale blend")
	p.add_argument("--noise-p", type=float, default=0.35, help="Probability of adding Gaussian noise")
	p.add_argument("--blur-p", type=float, default=0.30, help="Probability of Gaussian blur")
	p.add_argument("--source-suffix", type=str, default="", help="Only use images with this basename suffix as sources; e.g., '_flipped'. Empty = use non-flipped originals only")
	p.add_argument("--cap", type=int, default=TARGET_TOTAL_DEFAULT, help="Maximum total images (folder-wide, including existing)")
	p.add_argument("--recursive", action="store_true", help="Process subfolders recursively")
	p.add_argument("--dry-run", action="store_true", help="Preview actions without writing files")
	return p.parse_args(argv[1:])


def main(argv: List[str]) -> int:
	start_time = time.time()

	if len(argv) < 2:
		print("Usage: python jitter.py <folder> [--per-image N] [--strength low|med|high|mixed] [--source-suffix S] [--cap N] [--dry-run] ...")
		return 1

	args = parse_args(argv)

	rng = random.Random(args.seed)

	folder = os.path.abspath(args.folder)
	if not os.path.exists(folder) or not os.path.isdir(folder):
		print(f"[ERROR] Invalid folder: {folder}")
		return 1

	all_paths = list_images(folder, recursive=args.recursive)
	# Partition files: jittered, flipped, plain (non-jittered, non-flipped)
	jittered_files: List[str] = []
	flipped_files: List[str] = []
	plain_files: List[str] = []
	for p in all_paths:
		fname = os.path.basename(p)
		if is_jitter_name(fname):
			jittered_files.append(p)
		elif is_flipped_name(fname):
			flipped_files.append(p)
		else:
			plain_files.append(p)

	total_current = len(jittered_files) + len(flipped_files) + len(plain_files)
	remaining_capacity = max(0, args.cap - total_current)

	print("--- Image Jitter ---")
	print(f"Folder: {folder}")
	# Determine sources based on --source-suffix
	suffix = (args.source_suffix or "").lower()
	sources: List[str] = []
	if suffix:
		# Use only images whose basestem ends with suffix (exclude jittered)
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
		# Default: use only plain (non-flipped, non-jittered) images
		sources = list(plain_files)

	# Count labels in all current images
	original_labels = sum(get_label_count_from_filename(f) for f in sources)
	jittered_labels = sum(get_label_count_from_filename(f) for f in jittered_files)
	flipped_labels = sum(get_label_count_from_filename(f) for f in flipped_files)
	total_labels_current = original_labels + jittered_labels + flipped_labels
	remaining_label_capacity = max(0, args.cap - total_labels_current)

	print(f"Source images:            {len(sources)} ({original_labels} labels)")
	print(f"Existing jittered:        {len(jittered_files)} ({jittered_labels} labels)")
	print(f"Existing flipped:         {len(flipped_files)} ({flipped_labels} labels)")
	print(f"Total labels now:         {total_labels_current}")
	print(f"Label cap:                {args.cap}")
	print(f"Per-image outputs:        {args.per_image}")
	print(f"Strength:                 {args.strength}")
	print(f"Source suffix:            {'<none>' if not suffix else suffix}")
	print(f"Remaining label capacity: {remaining_label_capacity}")

	if remaining_label_capacity <= 0 or args.per_image <= 0:
		print("Nothing to do: no label capacity or per-image <= 0")
		print(f"Elapsed: {time.time() - start_time:.2f}s")
		return 0

	# Build planned outputs with label counts: (src_path, index, label_count)
	# Store as dict for easier lookup: src_path -> label_count
	jitter_candidates: Dict[Tuple[str, int], int] = {}
	for src in sources:
		present = existing_jitter_indices(src)
		# Determine next indices needed
		if args.per_image == 1:
			needed_indices = [] if 1 in present else [1]
		else:
			needed_indices = [i for i in range(1, args.per_image + 1) if i not in present]
		for i in needed_indices:
			label_count = get_label_count_from_filename(src)
			jitter_candidates[(src, i)] = label_count

	total_candidate_labels = sum(jitter_candidates.values())
	if not jitter_candidates:
		print("No new jitter outputs needed (all already exist).")
		print(f"Elapsed: {time.time() - start_time:.2f}s")
		return 0

	print(f"Jitter candidates:        {len(jitter_candidates)} images ({total_candidate_labels} labels)")

	# Sort candidates by label count (descending) - prioritize images with more labels
	sorted_candidates = sorted(jitter_candidates.items(), key=lambda x: x[1], reverse=True)

	# Select images to jitter based on remaining label capacity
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
		print(f"Cannot jitter any images: smallest candidate has {sorted_candidates[-1][1]} labels, but only {remaining_label_capacity} labels remaining.")
		print(f"Elapsed: {time.time() - start_time:.2f}s")
		return 0

	# Try to fill remaining space with smaller images
	if labels_to_add < remaining_label_capacity and len(selected) < len(jitter_candidates):
		for (src, idx), label_count in reversed(sorted_candidates):
			if (src, idx) not in selected and labels_to_add + label_count <= remaining_label_capacity:
				selected.append((src, idx))
				labels_to_add += label_count

	planned = selected
	print(f"Will create {len(planned)} jittered images (adding {labels_to_add} labels, prioritizing higher label counts).")

	if args.dry_run:
		for idx, (src, i) in enumerate(planned[:20], start=1):
			print(f"[DRY-RUN {idx}/{len(planned)}] {os.path.basename(src)} -> {os.path.basename(dest_name_for(src, i, args.per_image))}")
		if len(planned) > 20:
			print(f"[DRY-RUN] ... and {len(planned) - 20} more")
		print("Dry run complete; no files written.")
		print(f"Elapsed: {time.time() - start_time:.2f}s")
		return 0

	successes = 0
	failures = 0
	labels_added = 0
	# Lazily import PIL to show helpful error if missing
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
				# Choose strength per image if mixed; distribution 20% low, 70% med, 10% high
				if args.strength == "mixed":
					r = rng.random()
					if r < 0.20:
						s_level = "low"
					elif r < 0.90:
						s_level = "med"
					else:
						s_level = "high"
				else:
					s_level = args.strength

				aug = apply_jitter_pipeline(
					im,
					strength=s_level,
					p_gray=args.grayscale_p,
					p_noise=args.noise_p,
					p_blur=args.blur_p,
					rng=rng,
				)
			ok = save_jpeg(aug, dest)
			if ok:
				successes += 1
				label_count = jitter_candidates[(src, i)]
				labels_added += label_count
				if successes <= 10 or successes % 50 == 0 or successes == len(planned):
					print(f"[{successes}/{len(planned)}] Created: {os.path.basename(dest)} ({label_count} labels)")
			else:
				failures += 1
		except Exception as e:
			print(f"[WARN] Failed to process '{src}': {e}")
			failures += 1

	new_total_labels = total_labels_current + labels_added
	new_total_images = total_current + successes
	print("--- Summary ---")
	print(f"Jittered successfully: {successes}/{len(planned)} images (failures: {failures})")
	print(f"Labels added:          {labels_added}")
	print(f"Total labels after:    {new_total_labels} (cap {args.cap})")
	print(f"Total images after:    {new_total_images}")
	print(f"Elapsed: {time.time() - start_time:.2f}s")
	return 0


if __name__ == "__main__":
	sys.exit(main(sys.argv))
