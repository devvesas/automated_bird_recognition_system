"""
Final copy of the dataset (mini subset by default)

Behavior
- Source: out/images/<species>/* and out/labels/<species>/*.txt relative to this file.
- Destination (default): ../dataset_mini/{images,labels}/{train,val,test}/
- Default mode: per-species fixed counts — copy 10 images to train, 1 to val, 1 to test (random, with labels).
	- Val/Test are taken from ORIGINAL images only; Train can include original and augmented images.
- Optional ratio mode retained: approximately 76:12:12 (train:val:test), originals only for val/test; train may include augmented.
- Detect augmented by filename suffixes: _flipped, _jitter, _cutout (including numbered variants like _jitter_1).
- Copy image and its corresponding label (same stem + .txt); skip any image with a missing label (warn).
- Provide --dry-run to preview actions without writing files.
- Print a per-split, per-species summary of counts: original vs augmented.

Notes
- Outputs are flattened per split; to avoid name collisions, images get species slugs appended when needed.
- We never place augmented images in val/test.
"""

from __future__ import annotations

import os
import re
import sys
import math
import shutil
import random
import argparse
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Iterable, Literal


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp", ".tif", ".tiff"}


def is_image_file(name: str) -> bool:
	return os.path.splitext(name)[1].lower() in IMAGE_EXTS


_AUGMENT_RE = re.compile(r"_(flipped|jitter|cutout)(?:_|$)", re.IGNORECASE)


def is_augmented_stem(stem: str) -> bool:
	return _AUGMENT_RE.search(stem) is not None


def list_species(root: str) -> List[str]:
	try:
		return sorted([d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))])
	except FileNotFoundError:
		return []


def ensure_dir(path: str) -> None:
	os.makedirs(path, exist_ok=True)


def copy_file(src: str, dst: str, dry_run: bool) -> None:
	ensure_dir(os.path.dirname(dst))
	if dry_run:
		return
	shutil.copy2(src, dst)


@dataclass
class Counts:
	original: int = 0
	augmented: int = 0
	missing_labels: int = 0


@dataclass
class SplitSummary:
	species: Dict[str, Counts] = field(default_factory=dict)

	def add(self, split: str, species_name: str, is_aug: bool, has_label: bool) -> None:
		c = self.species.setdefault(species_name, Counts())
		if not has_label:
			c.missing_labels += 1
			return
		if is_aug:
			c.augmented += 1
		else:
			c.original += 1

	def print(self, title: str) -> None:
		print(title)
		for sp in sorted(self.species.keys()):
			c = self.species[sp]
			print(f"  {sp}:")
			print(f"    original images:  {c.original}")
			print(f"    augmented images: {c.augmented}")
			print(f"    total images:     {c.original + c.augmented}")
			if c.missing_labels:
				print(f"    skipped (no label): {c.missing_labels}")


def _normalize_ratios(train_ratio: float, val_ratio: float, test_ratio: float) -> Tuple[float, float, float]:
	total = train_ratio + val_ratio + test_ratio
	return (train_ratio / total, val_ratio / total, test_ratio / total)


def compute_split_from_originals(n_originals: int, train_ratio: float, val_ratio: float, test_ratio: float) -> Tuple[int, int, int]:
	train_r, val_r, test_r = _normalize_ratios(train_ratio, val_ratio, test_ratio)
	val = int(round(n_originals * val_r))
	test = int(round(n_originals * test_r))
	if val + test > n_originals:
		overflow = val + test - n_originals
		reduce_test = min(test, overflow)
		test -= reduce_test
		overflow -= reduce_test
		if overflow:
			val -= min(val, overflow)
	train = max(0, n_originals - val - test)
	return train, val, test


def compute_split_targets_total(
	total_images: int,
	train_ratio: float,
	val_ratio: float,
	test_ratio: float,
	favor: Literal["val", "test"] = "test",
) -> Tuple[int, int, int]:
	"""Compute integer targets that sum to total_images (e.g., 991/157/156 for 1304).
	Strategy: round train and the favored split; assign remainder to the other.
	"""
	tr, vr, ter = _normalize_ratios(train_ratio, val_ratio, test_ratio)
	train = int(round(total_images * tr))
	if favor == "val":
		val = int(round(total_images * vr))
		test = total_images - train - val
	else:
		test = int(round(total_images * ter))
		val = total_images - train - test
	if val < 0:
		val = 0
	if test < 0:
		test = 0
	train = max(0, total_images - val - test)
	return train, val, test


def collect_images(species_img_dir: str) -> Tuple[List[str], List[str]]:
	originals: List[str] = []
	augmented: List[str] = []
	if not os.path.isdir(species_img_dir):
		return originals, augmented
	for name in os.listdir(species_img_dir):
		path = os.path.join(species_img_dir, name)
		if not os.path.isfile(path) or not is_image_file(name):
			continue
		stem, _ = os.path.splitext(name)
		(augmented if is_augmented_stem(stem) else originals).append(path)
	return originals, augmented


def corresponding_label_path(image_path: str, images_root: str, labels_root: str) -> str:
	# Replace images root with labels root and switch extension to .txt
	rel = os.path.relpath(image_path, images_root)
	stem, _ = os.path.splitext(rel)
	return os.path.join(labels_root, f"{stem}.txt")


def _slugify_species(name: str) -> str:
	s = name.strip().lower().replace(" ", "_")
	out = []
	for ch in s:
		if ch.isalnum() or ch in {"_", "-"}:
			out.append(ch)
	return "".join(out) or "species"


def _select_dest_basename(fname: str, species_name: str, used: set) -> str:
	"""Return a unique destination basename for a flattened split.
	If fname is free, use it. Otherwise append `__{species_slug}`. If still
	collides, append `__{species_slug}__N`.
	"""
	if fname not in used:
		return fname
	stem, ext = os.path.splitext(fname)
	slug = _slugify_species(species_name)
	cand = f"{stem}__{slug}{ext}"
	if cand not in used:
		return cand
	n = 2
	while True:
		cand_n = f"{stem}__{slug}__{n}{ext}"
		if cand_n not in used:
			return cand_n
		n += 1


def plan_and_copy(
	src_images_root: str,
	src_labels_root: str,
	dst_root: str,
	ratios: Tuple[float, float, float],  # train, val, test
	seed: int,
	dry_run: bool,
	split_from: Literal["originals", "total"] = "total",
	favor: Literal["val", "test"] = "test",
) -> None:
	rng = random.Random(seed)
	species_list = list_species(src_images_root)
	if not species_list:
		print(f"[ERROR] No species directories found in: {src_images_root}")
		return

	print("--- Final dataset copy ---")
	print(f"Source images: {src_images_root}")
	print(f"Source labels: {src_labels_root}")
	print(f"Destination:   {dst_root}")
	print(f"Ratios (train:val:test): {ratios[0]}:{ratios[1]}:{ratios[2]}")
	print(f"Seed: {seed}")
	print(f"Dry run: {'yes' if dry_run else 'no'}")
	print(f"Split from: {split_from} ({'fixed by total per species' if split_from=='total' else 'proportional to originals'})")
	if split_from == "total":
		print(f"Favor rounding extra -> {favor}")

	# Prepare summaries and used-name sets for flattened outputs
	summary_train = SplitSummary()
	summary_val = SplitSummary()
	summary_test = SplitSummary()
	used_names: Dict[str, set] = {"train": set(), "val": set(), "test": set()}
	# Seed with existing files in destination to avoid overwriting on re-runs
	for split in ("train", "val", "test"):
		dst_split_dir = os.path.join(dst_root, "images", split)
		if os.path.isdir(dst_split_dir):
			try:
				for fn in os.listdir(dst_split_dir):
					p = os.path.join(dst_split_dir, fn)
					if os.path.isfile(p):
						used_names[split].add(fn)
			except Exception:
				pass

	for sp in species_list:
		sp_img_dir = os.path.join(src_images_root, sp)
		originals, augmented = collect_images(sp_img_dir)

		# Shuffle originals deterministically
		rng.shuffle(originals)

		tr_r, va_r, te_r = ratios
		n_orig = len(originals)
		total_images = n_orig + len(augmented)

		if split_from == "total":
			# Compute targets from total and fulfill with originals only
			train_t, val_t, test_t = compute_split_targets_total(total_images, tr_r, va_r, te_r, favor)
			val_n = min(val_t, n_orig)
			test_n = min(test_t, max(0, n_orig - val_n))
			if val_n < val_t or test_n < test_t:
				needed = val_t + test_t
				print(f"[WARN] {sp}: Only {n_orig} originals for val+test (need {needed}). Allocating val={val_n}, test={test_n}.")
			val_imgs = originals[:val_n]
			test_imgs = originals[val_n:val_n + test_n]
			train_imgs_from_orig = originals[val_n + test_n:]
			train_imgs = train_imgs_from_orig + augmented
		else:
			# Legacy: compute from originals only
			train_from_orig, val_n, test_n = compute_split_from_originals(n_orig, tr_r, va_r, te_r)
			val_imgs = originals[:val_n]
			test_imgs = originals[val_n:val_n + test_n]
			train_imgs_from_orig = originals[val_n + test_n:]
			train_imgs = train_imgs_from_orig + augmented

		# Copy function per split
		def handle_split(imgs: Iterable[str], split: str, split_summary: SplitSummary) -> None:
			for ipath in imgs:
				rel = os.path.relpath(ipath, src_images_root)
				species_name = rel.split(os.sep)[0]
				fname = os.path.basename(ipath)
				stem, _ = os.path.splitext(fname)
				is_aug = is_augmented_stem(stem)
				lbl_src = corresponding_label_path(ipath, src_images_root, src_labels_root)
				has_label = os.path.exists(lbl_src)

				# Register summary regardless; if missing label we skip copy
				split_summary.add(split, species_name, is_aug, has_label)
				if not has_label:
					print(f"[WARN] Missing label for image, skipping: {rel}")
					continue

				# Choose flattened unique destination basename for this split
				new_basename = _select_dest_basename(fname, species_name, used_names[split])
				used_names[split].add(new_basename)

				# Destination paths (flattened)
				dst_img = os.path.join(dst_root, "images", split, new_basename)
				new_stem, _ = os.path.splitext(new_basename)
				dst_lbl = os.path.join(dst_root, "labels", split, f"{new_stem}.txt")

				# Copy image and label
				copy_file(ipath, dst_img, dry_run)
				copy_file(lbl_src, dst_lbl, dry_run)

		handle_split(train_imgs, "train", summary_train)
		handle_split(val_imgs, "val", summary_val)
		handle_split(test_imgs, "test", summary_test)

	# Print summaries
	print()
	summary_train.print("Train:")
	print()
	summary_val.print("Val:")
	print("    Note: augmented should ideally be 0 here.")
	print()
	summary_test.print("Test:")
	print("    Note: augmented should ideally be 0 here.")


def plan_and_copy_counts(
	src_images_root: str,
	src_labels_root: str,
	dst_root: str,
	train_count: int,
	val_count: int,
	test_count: int,
	seed: int,
	dry_run: bool,
) -> None:
	"""Copy a fixed number of images per species: train/val/test counts.
	- Val/Test from originals only
	- Train from remaining originals + augmented
	- Copy corresponding labels; skip images missing labels (warn)
	- Flatten outputs per split while avoiding filename collisions
	"""
	rng = random.Random(seed)
	species_list = list_species(src_images_root)
	if not species_list:
		print(f"[ERROR] No species directories found in: {src_images_root}")
		return

	print("--- Final dataset copy (fixed counts) ---")
	print(f"Source images: {src_images_root}")
	print(f"Source labels: {src_labels_root}")
	print(f"Destination:   {dst_root}")
	print(f"Counts per species (train/val/test): {train_count}/{val_count}/{test_count}")
	print(f"Seed: {seed}")
	print(f"Dry run: {'yes' if dry_run else 'no'}")

	summary_train = SplitSummary()
	summary_val = SplitSummary()
	summary_test = SplitSummary()
	used_names: Dict[str, set] = {"train": set(), "val": set(), "test": set()}
	# Seed with existing files to avoid overwriting on re-runs
	for split in ("train", "val", "test"):
		dst_split_dir = os.path.join(dst_root, "images", split)
		if os.path.isdir(dst_split_dir):
			try:
				for fn in os.listdir(dst_split_dir):
					p = os.path.join(dst_split_dir, fn)
					if os.path.isfile(p):
						used_names[split].add(fn)
			except Exception:
				pass

	def handle_split(imgs: Iterable[str], split: str, split_summary: SplitSummary) -> None:
		for ipath in imgs:
			rel = os.path.relpath(ipath, src_images_root)
			species_name = rel.split(os.sep)[0]
			fname = os.path.basename(ipath)
			stem, _ = os.path.splitext(fname)
			is_aug = is_augmented_stem(stem)
			lbl_src = corresponding_label_path(ipath, src_images_root, src_labels_root)
			has_label = os.path.exists(lbl_src)

			split_summary.add(split, species_name, is_aug, has_label)
			if not has_label:
				print(f"[WARN] Missing label for image, skipping: {rel}")
				continue

			new_basename = _select_dest_basename(fname, species_name, used_names[split])
			used_names[split].add(new_basename)

			dst_img = os.path.join(dst_root, "images", split, new_basename)
			new_stem, _ = os.path.splitext(new_basename)
			dst_lbl = os.path.join(dst_root, "labels", split, f"{new_stem}.txt")

			copy_file(ipath, dst_img, dry_run)
			copy_file(lbl_src, dst_lbl, dry_run)

	for sp in species_list:
		sp_img_dir = os.path.join(src_images_root, sp)
		originals, augmented = collect_images(sp_img_dir)

		# Shuffle deterministically
		rng.shuffle(originals)
		rng.shuffle(augmented)

		# Select val and test strictly from originals
		val_n = min(val_count, len(originals))
		val_imgs = originals[:val_n]
		rem_after_val = originals[val_n:]
		test_n = min(test_count, len(rem_after_val))
		test_imgs = rem_after_val[:test_n]
        
		if val_n < val_count or test_n < test_count:
			print(f"[WARN] {sp}: Not enough originals to fulfill val/test (wanted {val_count}/{test_count}, got {val_n}/{test_n}).")

		# Remaining originals available for train
		remaining_originals = rem_after_val[test_n:]
		train_pool = remaining_originals + augmented
		rng.shuffle(train_pool)
		train_imgs = train_pool[: min(train_count, len(train_pool))]
		if len(train_imgs) < train_count:
			print(f"[WARN] {sp}: Only {len(train_imgs)} images available for train (requested {train_count}).")

		handle_split(train_imgs, "train", summary_train)
		handle_split(val_imgs, "val", summary_val)
		handle_split(test_imgs, "test", summary_test)

	print()
	summary_train.print("Train:")
	print()
	summary_val.print("Val:")
	print("    Note: augmented should be 0 here.")
	print()
	summary_test.print("Test:")
	print("    Note: augmented should be 0 here.")


def parse_args(argv: List[str]) -> argparse.Namespace:
	parser = argparse.ArgumentParser(
		description=(
			"Copy final dataset into train/val/test. Default: per-species fixed counts (10/1/1). "
			"Optional ratio mode (76/12/12) preserved; originals only for val/test; train may include augmented."
		),
		formatter_class=argparse.ArgumentDefaultsHelpFormatter,
	)
	script_dir = os.path.dirname(os.path.abspath(__file__))
	default_src = os.path.join(script_dir, "out")
	default_dataset = os.path.abspath(os.path.join(script_dir, os.pardir, "dataset_mini"))

	parser.add_argument("--source-dir", default=default_src, help="Path to 'out' containing images/ and labels/")
	parser.add_argument("--dataset-dir", default=default_dataset, help="Destination dataset root with images/ and labels/")
	# Mode selection
	parser.add_argument("--mode", choices=["counts", "ratios"], default="counts", help="Use fixed per-class counts or ratio split")
	# Counts mode (defaults to 10/1/1)
	parser.add_argument("--train-count", type=int, default=10, help="Number of images per species for train")
	parser.add_argument("--val-count", type=int, default=1, help="Number of original images per species for val")
	parser.add_argument("--test-count", type=int, default=1, help="Number of original images per species for test")
	# Ratios mode
	parser.add_argument("--ratios", default="76,12,12", help="Ratios train,val,test as percents or floats (used in ratios mode)")
	parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible splits")
	parser.add_argument("--dry-run", action="store_true", help="Preview what would be copied without writing files")
	parser.add_argument("--split-from", choices=["originals", "total"], default="total", help="Ratios mode: compute val/test from originals or from total images per species")
	parser.add_argument("--favor", choices=["val", "test"], default="test", help="Ratios mode: when rounding, which split gets the +1 (e.g., 991/157/156)")
	return parser.parse_args(argv[1:])


def main(argv: List[str]) -> int:
	args = parse_args(argv)
	source_dir = os.path.abspath(args.source_dir)
	dataset_dir = os.path.abspath(args.dataset_dir)

	images_root = os.path.join(source_dir, "images")
	labels_root = os.path.join(source_dir, "labels")

	if not os.path.isdir(images_root) or not os.path.isdir(labels_root):
		print(f"[ERROR] Expected images/ and labels/ under: {source_dir}")
		return 1

	# Parse ratios (if needed)
	ratios: Tuple[float, float, float]
	if args.mode == "ratios":
		try:
			parts = [p.strip() for p in str(args.ratios).split(",")]
			if len(parts) != 3:
				raise ValueError
			ratios = tuple(float(p) for p in parts)  # type: ignore[assignment]
		except Exception:
			print("[ERROR] --ratios must be 'a,b,c' (e.g., 76,12,12)")
			return 1

	# Ensure destination structure exists
	for split in ("train", "val", "test"):
		ensure_dir(os.path.join(dataset_dir, "images", split))
		ensure_dir(os.path.join(dataset_dir, "labels", split))

	if args.mode == "counts":
		plan_and_copy_counts(
			src_images_root=images_root,
			src_labels_root=labels_root,
			dst_root=dataset_dir,
			train_count=max(0, int(args.train_count)),
			val_count=max(0, int(args.val_count)),
			test_count=max(0, int(args.test_count)),
			seed=args.seed,
			dry_run=args.dry_run,
		)
	else:
		plan_and_copy(
			src_images_root=images_root,
			src_labels_root=labels_root,
			dst_root=dataset_dir,
			ratios=ratios,  # train,val,test
			seed=args.seed,
			dry_run=args.dry_run,
			split_from=args.split_from,
			favor=args.favor,
		)
	return 0


if __name__ == "__main__":
	sys.exit(main(sys.argv))
