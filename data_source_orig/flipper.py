"""
This script "generates new images" by horizontally flipping existing ones.

Behavior based on the description:
- Takes all images from a folder (non-recursive), flips them horizontally,
  and saves them into the same folder with the modified name: ORIGINALNAME_flipped.jpg
- Decision to flip is based on LABEL COUNT, not image count. Images are prefixed
  with the number of birds (labels) in the image: 1_*, 2_*, etc.
- The total amount of LABELS (original + flipped) should not exceed the target.
  If flipping all would exceed this cap, only the required amount are flipped.
- When partial flipping is needed, images with HIGHER prefix numbers are prioritized
  (e.g., prefer 3_image.jpg over 1_image.jpg).
- If original + flipped labels do not exceed the target, all eligible originals are flipped.
- Takes full path to folder as the only CLI argument.
- Prints the results to the console.


"""

import os
import sys
import random
import time
import re
from typing import List, Tuple, Dict


TARGET_TOTAL_LABELS = 1250


IMAGE_EXTS = {
	".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp", ".tif", ".tiff",
}


def is_image_file(filename: str) -> bool:
	ext = os.path.splitext(filename)[1].lower()
	return ext in IMAGE_EXTS


def is_flipped_name(filename: str) -> bool:
	name, _ = os.path.splitext(filename)
	return name.lower().endswith("_flipped")


def flipped_target_path(path: str) -> str:
	directory = os.path.dirname(path)
	stem, _ = os.path.splitext(os.path.basename(path))
	# Always save flipped images as .jpg per description
	return os.path.join(directory, f"{stem}_flipped.jpg")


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


def list_images(folder: str) -> Tuple[List[str], List[str]]:
	all_files = [f for f in os.listdir(folder) if os.path.isfile(os.path.join(folder, f))]
	image_files = [f for f in all_files if is_image_file(f)]
	originals = [os.path.join(folder, f) for f in image_files if not is_flipped_name(f)]
	flipped = [os.path.join(folder, f) for f in image_files if is_flipped_name(f)]
	return originals, flipped


def flip_and_save(src_path: str, dest_path: str) -> bool:
	"""Flip an image horizontally and save as JPEG to dest_path. Returns True on success."""
	# Import Pillow lazily so the script can still show usage without Pillow installed
	try:
		from PIL import Image, ImageOps
	except Exception as e:  # pragma: no cover
		print(f"[ERROR] Pillow (PIL) is required but not available: {e}")
		return False

	try:
		with Image.open(src_path) as img:
			# Normalize orientation so portrait stays portrait after operations
			img = ImageOps.exif_transpose(img)

			# Flip horizontally
			try:
				flipped = img.transpose(Image.FLIP_LEFT_RIGHT)
			except AttributeError:
				# PIL>=9 uses Image.Transpose
				flipped = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)  # type: ignore[attr-defined]

			if flipped.mode in ("RGBA", "LA"):
				background = Image.new("RGB", flipped.size, (255, 255, 255))
				alpha = flipped.split()[-1]
				background.paste(flipped, mask=alpha)
				flipped = background
			elif flipped.mode == "P":
				flipped = flipped.convert("RGB")
			else:
				flipped = flipped.convert("RGB")

			# Do not propagate original EXIF orientation to avoid viewer auto-rotation.
			# If preserving EXIF is desired, we can add it here after resetting Orientation to 1.
			flipped.save(dest_path, format="JPEG", quality=95, optimize=True)
		return True
	except Exception as e:
		print(f"[WARN] Failed to flip '{src_path}': {e}")
		return False


def main(argv: List[str]) -> int:
	start_time = time.time()

	if len(argv) < 2:
		print("Usage: python flipper.py <folder-path>")
		print("- Flips images horizontally and saves as '*_flipped.jpg' without exceeding total 1304 images.")
		return 1

	folder = argv[1]
	folder = os.path.abspath(folder)

	if not os.path.exists(folder):
		print(f"[ERROR] Folder does not exist: {folder}")
		return 1
	if not os.path.isdir(folder):
		print(f"[ERROR] Not a folder: {folder}")
		return 1

	originals, flipped = list_images(folder)

	# Count labels in original and flipped images
	original_labels = sum(get_label_count_from_filename(f) for f in originals)
	flipped_labels = sum(get_label_count_from_filename(f) for f in flipped)
	total_labels_current = original_labels + flipped_labels

	# Determine which originals still need flipped counterparts
	# Store as dict: {src_path: label_count}
	flip_candidates: Dict[str, int] = {}
	for src in originals:
		dest = flipped_target_path(src)
		if not os.path.exists(dest):
			label_count = get_label_count_from_filename(src)
			flip_candidates[src] = label_count

	# Calculate how many labels can still be added
	remaining_label_capacity = TARGET_TOTAL_LABELS - total_labels_current
	total_candidate_labels = sum(flip_candidates.values())

	print("--- Image Flipper (Label-Based) ---")
	print(f"Folder: {folder}")
	print(f"Original images (non-flipped): {len(originals)} ({original_labels} labels)")
	print(f"Existing flipped images:        {len(flipped)} ({flipped_labels} labels)")
	print(f"Total labels now:               {total_labels_current}")
	print(f"Target total label cap:         {TARGET_TOTAL_LABELS}")
	print(f"Flip candidates:                {len(flip_candidates)} images ({total_candidate_labels} labels)")

	if remaining_label_capacity <= 0:
		print("No flipping performed: total labels already at or above target.")
		print(f"Elapsed: {time.time() - start_time:.2f}s")
		return 0

	if not flip_candidates:
		print("Nothing to flip: no candidates available.")
		print(f"Elapsed: {time.time() - start_time:.2f}s")
		return 0

	# Sort candidates by label count (descending) - prioritize images with more labels
	sorted_candidates = sorted(flip_candidates.items(), key=lambda x: x[1], reverse=True)

	# Select images to flip based on remaining label capacity
	selected = []
	labels_to_add = 0
	for src, label_count in sorted_candidates:
		if labels_to_add + label_count <= remaining_label_capacity:
			selected.append(src)
			labels_to_add += label_count
		elif labels_to_add < remaining_label_capacity:
			# Partial capacity remains but this image would exceed it
			# We can still add it if there's any room, or skip to find smaller ones
			continue

	if not selected:
		print(f"Cannot flip any images: smallest candidate has {sorted_candidates[-1][1]} labels, but only {remaining_label_capacity} labels remaining.")
		print(f"Elapsed: {time.time() - start_time:.2f}s")
		return 0

	if labels_to_add < remaining_label_capacity and len(selected) < len(flip_candidates):
		# Try to fill remaining space with smaller images
		for src, label_count in reversed(sorted_candidates):
			if src not in selected and labels_to_add + label_count <= remaining_label_capacity:
				selected.append(src)
				labels_to_add += label_count

	print(f"Will flip {len(selected)} images (adding {labels_to_add} labels, prioritizing higher label counts).")

	successes = 0
	labels_added = 0
	for idx, src in enumerate(selected, start=1):
		dest = flipped_target_path(src)
		ok = flip_and_save(src, dest)
		if ok:
			successes += 1
			label_count = flip_candidates[src]
			labels_added += label_count
			# Optional: print progress every 50 images or for small batches all
			if successes <= 10 or successes % 50 == 0 or successes == len(selected):
				print(f"[{successes}/{len(selected)}] Created: {os.path.basename(dest)} ({label_count} labels)")

	new_total_labels = total_labels_current + labels_added
	new_total_images = len(originals) + len(flipped) + successes
	print("--- Summary ---")
	print(f"Flipped successfully: {successes}/{len(selected)} images")
	print(f"Labels added:         {labels_added}")
	print(f"Total labels after:   {new_total_labels} (cap {TARGET_TOTAL_LABELS})")
	print(f"Total images after:   {new_total_images}")
	print(f"Elapsed: {time.time() - start_time:.2f}s")
	return 0


if __name__ == "__main__":
	sys.exit(main(sys.argv))