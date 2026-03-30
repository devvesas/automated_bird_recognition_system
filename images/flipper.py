"""
This script "generates new images" by horizontally flipping existing ones.

Behavior based on the description:
- Takes all images from a folder (non-recursive), flips them horizontally,
  and saves them into the same folder with the modified name: ORIGINALNAME_flipped.jpg
- First, images are counted. The total amount of images in the folder (original + flipped)
  should not exceed 1304. If flipping all would exceed this cap, only the required
  amount are flipped (randomly selected from those that don't yet have a flipped copy).
- If original + flipped does not exceed 1304, all eligible originals are flipped.
- Takes full path to folder as the only CLI argument.
- Prints the results to the console.
"""

import os
import sys
import random
import time
from typing import List, Tuple


TARGET_TOTAL = 1304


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

	# Determine which originals still need flipped counterparts
	flip_candidates = []
	for src in originals:
		dest = flipped_target_path(src)
		if not os.path.exists(dest):
			flip_candidates.append(src)

	total_current = len(originals) + len(flipped)
	remaining_capacity = TARGET_TOTAL - total_current

	print("--- Image Flipper ---")
	print(f"Folder: {folder}")
	print(f"Original images (non-flipped): {len(originals)}")
	print(f"Existing flipped images:        {len(flipped)}")
	print(f"Total images now:               {total_current}")
	print(f"Target total cap:               {TARGET_TOTAL}")
	print(f"Flip candidates (need flip):    {len(flip_candidates)}")

	if remaining_capacity <= 0:
		print("No flipping performed: total already at or above target.")
		print(f"Elapsed: {time.time() - start_time:.2f}s")
		return 0

	# Decide how many to flip
	to_flip_count = min(remaining_capacity, len(flip_candidates))
	if to_flip_count == 0:
		print("Nothing to flip: either no candidates or no remaining capacity.")
		print(f"Elapsed: {time.time() - start_time:.2f}s")
		return 0

	# Randomize selection when partial flipping is required
	if to_flip_count < len(flip_candidates):
		random.shuffle(flip_candidates)
		selected = flip_candidates[:to_flip_count]
		print(f"Will flip {to_flip_count} images (randomly selected to respect the cap).")
	else:
		selected = flip_candidates
		print(f"Will flip all {len(selected)} candidate images.")

	successes = 0
	for idx, src in enumerate(selected, start=1):
		dest = flipped_target_path(src)
		ok = flip_and_save(src, dest)
		if ok:
			successes += 1
			# Optional: print progress every 50 images or for small batches all
			if successes <= 10 or successes % 50 == 0 or successes == to_flip_count:
				print(f"[{successes}/{to_flip_count}] Created: {os.path.basename(dest)}")

	new_total = total_current + successes
	print("--- Summary ---")
	print(f"Flipped successfully: {successes}/{to_flip_count}")
	print(f"Total images after:   {new_total} (cap {TARGET_TOTAL})")
	print(f"Elapsed: {time.time() - start_time:.2f}s")
	return 0


if __name__ == "__main__":
	sys.exit(main(sys.argv))