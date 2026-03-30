"""
Image resizer

Description
  Recursively resize all images under a folder so that the longer side is at
  most a given size (default 1920px), preserving aspect ratio and overwriting
  the originals in place.

Defaults and behavior
  - Default folder: ../dataset/images relative to this script (expects train/val/test inside)
  - Default max longer side: 1920 px (configurable via --max-size)
  - Keep aspect ratio; only downscale images larger than the limit (smaller images are skipped)
  - Overwrite original files safely (write to temp then atomic replace)
  - Handle common formats: JPEG/PNG/WebP/TIFF/GIF (skips animated GIFs)
  - Normalize EXIF orientation before resizing to ensure correct width/height
  - Print summary at the end: processed/resized/skipped/errors and total image bytes
	before/after (MB) for the folder.

Examples
  python images_resizer.py                      # uses ../dataset/images and 1920px
  python images_resizer.py path/to/images --max-size 1600
  python images_resizer.py path/to/images --dry-run
"""

import os
import sys
import time
import stat
import argparse
from typing import List, Tuple


IMAGE_EXTS = {
	".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp", ".tif", ".tiff",
}


def is_image_file(filename: str) -> bool:
	return os.path.splitext(filename)[1].lower() in IMAGE_EXTS


def script_default_images_root() -> str:
	# Default to images/ folder next to this script
	here = os.path.dirname(os.path.abspath(__file__))
	return os.path.abspath(os.path.join(here, "images"))


def list_images_recursive(folder: str) -> List[str]:
	paths: List[str] = []
	for root, _, files in os.walk(folder):
		for f in files:
			if is_image_file(f):
				paths.append(os.path.join(root, f))
	return paths


def human_mb(bytes_count: int) -> float:
	return bytes_count / (1024.0 * 1024.0)


def total_image_bytes(folder: str) -> int:
	total = 0
	for root, _, files in os.walk(folder):
		for f in files:
			if not is_image_file(f):
				continue
			try:
				total += os.path.getsize(os.path.join(root, f))
			except OSError:
				pass
	return total


def compute_new_size(width: int, height: int, max_size: int) -> Tuple[int, int]:
	longer = max(width, height)
	if longer <= max_size:
		return width, height
	scale = max_size / float(longer)
	nw = max(1, int(round(width * scale)))
	nh = max(1, int(round(height * scale)))
	return nw, nh


def _try_make_writable(path: str) -> None:
	"""Try to make a file writable by removing read-only attribute."""
	try:
		if not os.path.exists(path):
			return
		mode = os.stat(path).st_mode
		# Add write permissions for user, group, and other
		new_mode = mode | stat.S_IWUSR | stat.S_IWRITE
		os.chmod(path, new_mode)
	except Exception:
		pass


def _atomic_replace_with_retries(tmp_path: str, dest_path: str, retries: int, wait_s: float) -> Tuple[bool, str]:
	last_err: Exception | None = None
	
	# First, ensure destination is writable before any attempt
	_try_make_writable(dest_path)
	
	for attempt in range(max(1, retries)):
		try:
			os.replace(tmp_path, dest_path)
			return True, ""
		except PermissionError as e:
			last_err = e
			# Windows: destination might be locked or read-only
			# Try harder to make it writable and close any handles
			_try_make_writable(dest_path)
			
			# On Windows, try deleting the destination first
			try:
				os.remove(dest_path)
			except Exception:
				pass
			
			# Also ensure temp file is writable
			_try_make_writable(tmp_path)
			
			# Wait longer on later retries
			wait_time = wait_s * (1 + attempt * 0.5)
			time.sleep(max(0.0, wait_time))
		except OSError as e:
			last_err = e
			_try_make_writable(dest_path)
			_try_make_writable(tmp_path)
			wait_time = wait_s * (1 + attempt * 0.5)
			time.sleep(max(0.0, wait_time))
	return False, f"{last_err}" if last_err else "replace failed"


def resize_image_inplace(path: str, max_size: int, jpeg_quality: int = 95, *, retries: int = 10, retry_wait: float = 0.2) -> Tuple[bool, str]:
	"""
	Resize image at path in place if needed.
	Returns (changed, error_message). changed=True if file was resized.
	"""
	try:
		from PIL import Image, ImageOps
	except Exception as e:  # pragma: no cover
		return False, f"Pillow (PIL) required: {e}"

	# Ensure file is writable before we start
	_try_make_writable(path)

	try:
		with Image.open(path) as im:
			# Get dimensions first without forcing full load
			w, h = im.size
			
			# Normalize EXIF orientation first (ensures width/height match visual)
			# But be defensive - only try if EXIF orientation exists
			try:
				exif = im.getexif()
				orientation = exif.get(0x0112) if exif else None
				
				if orientation and orientation > 1:
					im = ImageOps.exif_transpose(im)
					w, h = im.size  # Update after transpose
			except Exception:
				# EXIF transpose failed - continue with original orientation
				pass

			nw, nh = compute_new_size(w, h, max_size)
			if (nw, nh) == (w, h):
				return False, ""

			# Choose resample filter
			try:
				resample = Image.Resampling.LANCZOS  # Pillow>=9
			except AttributeError:
				resample = Image.LANCZOS  # type: ignore[attr-defined]

			# For JPEG saving we need RGB; for others we can keep mode (preserve alpha when possible)
			fmt = (im.format or "").upper()
			ext = os.path.splitext(path)[1].lower()

			# Skip animated GIFs (to avoid losing animation)
			if fmt == "GIF" and getattr(im, "is_animated", False):
				return False, "skip-animated-gif"

			resized = im.resize((nw, nh), resample=resample)

			# Save to temp then replace atomically
			tmp_path = path + ".tmp_resize"
			save_kwargs = {}
			if ext in (".jpg", ".jpeg") or fmt == "JPEG":
				if resized.mode not in ("RGB", "L"):
					resized = resized.convert("RGB")
				save_kwargs = {"format": "JPEG", "quality": jpeg_quality, "optimize": True}
			elif ext in (".png",) or fmt == "PNG":
				# Preserve alpha if present
				save_kwargs = {"format": "PNG", "optimize": True}
			elif ext in (".webp",) or fmt == "WEBP":
				# Use quality roughly similar to JPEG quality
				save_kwargs = {"format": "WEBP", "quality": jpeg_quality}
			elif ext in (".tif", ".tiff") or fmt in ("TIFF",):
				save_kwargs = {"format": "TIFF"}
			elif ext in (".bmp",) or fmt == "BMP":
				save_kwargs = {"format": "BMP"}
			elif ext in (".gif",) or fmt == "GIF":
				# Non-animated GIF: convert to palette if needed
				save_kwargs = {"format": "GIF"}
			else:
				# Fallback: keep original format if available, else JPEG
				if fmt:
					save_kwargs = {"format": fmt}
				else:
					if resized.mode not in ("RGB", "L"):
						resized = resized.convert("RGB")
					save_kwargs = {"format": "JPEG", "quality": jpeg_quality, "optimize": True}

			resized.save(tmp_path, **save_kwargs)
			
			# Explicitly close resized image to release handles
			try:
				resized.close()
			except Exception:
				pass
		
		# Image context manager closed - all handles should be released now
		# Small delay to ensure Windows releases file handles
		time.sleep(0.05)

		# Replace original with retry loop (handles Explorer preview/AV locks on Windows)
		ok, err = _atomic_replace_with_retries(tmp_path, path, retries=retries, wait_s=retry_wait)
		if not ok:
			# Best effort cleanup of temp file
			try:
				if os.path.exists(tmp_path):
					os.remove(tmp_path)
			except Exception:
				pass
			return False, err
		return True, ""
	except Exception as e:
		# Clean up any temp file if present
		try:
			tmp_path = path + ".tmp_resize"
			if os.path.exists(tmp_path):
				os.remove(tmp_path)
		except Exception:
			pass
		return False, str(e)


def parse_args(argv: List[str]) -> argparse.Namespace:
	p = argparse.ArgumentParser(
		description="Recursively resize images so the longer side <= max size, preserving aspect ratio and overwriting originals.",
		formatter_class=argparse.ArgumentDefaultsHelpFormatter,
	)
	default_folder = script_default_images_root()
	p.add_argument("folder", nargs="?", default=default_folder, help="Root folder containing images (processed recursively)")
	p.add_argument("--max-size", type=int, default=1920, help="Maximum size of the longer side in pixels")
	p.add_argument("--jpeg-quality", type=int, default=95, help="JPEG/WebP quality when recompressing")
	p.add_argument("--dry-run", action="store_true", help="Show what would change without writing")
	p.add_argument("--retries", type=int, default=10, help="Retries for replacing the original file (helps on Windows when files are locked)")
	p.add_argument("--retry-wait", type=float, default=0.2, help="Seconds to wait between retries")
	return p.parse_args(argv[1:])


def main(argv: List[str]) -> int:
	start = time.time()
	if len(argv) == 1:
		# Still allow defaults but show hint
		pass

	args = parse_args(argv)
	folder = os.path.abspath(args.folder)

	if not os.path.exists(folder) or not os.path.isdir(folder):
		print(f"[ERROR] Invalid folder: {folder}")
		return 1

	print("--- Image Resizer ---")
	print(f"Folder:                  {folder}")
	print(f"Max longer side:         {args.max_size}px")
	print(f"Dry run:                 {'yes' if args.dry_run else 'no'}")

	before_bytes = total_image_bytes(folder)
	images = list_images_recursive(folder)

	processed = 0
	resized_count = 0
	skipped = 0
	errors = 0
	skipped_reasons = {"small": 0, "animated_gif": 0}

	# Lazily check PIL availability once
	try:
		import PIL  # noqa: F401
	except Exception as e:
		print(f"[ERROR] Pillow (PIL) is required but not available: {e}")
		return 1

	for idx, path in enumerate(images, start=1):
		processed += 1
		if args.dry_run:
			# To decide skip vs resize, we need image size; open cheaply
			try:
				from PIL import Image, ImageOps
				with Image.open(path) as im:
					# Get size without fully loading the image first
					w, h = im.size
					
					# Try EXIF transpose with timeout protection
					# Don't force full image load if EXIF processing hangs
					try:
						# Check if image has EXIF orientation that needs handling
						exif = im.getexif()
						orientation = exif.get(0x0112) if exif else None
						
						# Only transpose if there's actually an orientation tag
						if orientation and orientation > 1:
							im = ImageOps.exif_transpose(im)
							w, h = im.size  # Update dimensions after transpose
					except Exception:
						# EXIF transpose failed or no EXIF data - use original dimensions
						pass
					
					nw, nh = compute_new_size(w, h, args.max_size)
					if (nw, nh) == (w, h):
						skipped += 1
						skipped_reasons["small"] += 1
					else:
						resized_count += 1
						if resized_count <= 10:
							print(f"[DRY] Would resize: {os.path.relpath(path, folder)} {w}x{h} -> {nw}x{nh}")
			except Exception as e:
				errors += 1
				if errors <= 10:
					print(f"[WARN] Failed to inspect '{path}': {e}")
			continue

		changed, err = resize_image_inplace(
			path,
			args.max_size,
			jpeg_quality=args.jpeg_quality,
			retries=args.retries,
			retry_wait=args.retry_wait,
		)
		if err == "skip-animated-gif":
			skipped += 1
			skipped_reasons["animated_gif"] += 1
			continue
		if err:
			errors += 1
			if errors <= 10:
				print(f"[WARN] Failed '{path}': {err}")
			continue
		if changed:
			resized_count += 1
			if resized_count <= 10 or resized_count % 100 == 0:
				print(f"[{resized_count}] Resized: {os.path.relpath(path, folder)}")
		else:
			skipped += 1
			skipped_reasons["small"] += 1

	after_bytes = total_image_bytes(folder) if not args.dry_run else before_bytes

	print("--- Summary ---")
	print(f"Processed:               {processed}")
	print(f"Resized (changed):       {resized_count}")
	print(f"Skipped (already small): {skipped_reasons['small']}")
	if skipped_reasons["animated_gif"]:
		print(f"Skipped (animated GIF):  {skipped_reasons['animated_gif']}")
	print(f"Errors:                  {errors}")
	print(f"Images size before:      {human_mb(before_bytes):.2f} MB")
	print(f"Images size after:       {human_mb(after_bytes):.2f} MB")
	if not args.dry_run:
		delta = before_bytes - after_bytes
		sign = "-" if delta >= 0 else "+"
		print(f"Bytes delta:             {sign}{abs(delta)} ({human_mb(abs(delta)):.2f} MB)")
	print(f"Elapsed:                 {time.time() - start:.2f}s")
	return 0


if __name__ == "__main__":
	sys.exit(main(sys.argv))