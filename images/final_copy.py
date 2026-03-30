"""
Final copy of the dataset

Behavior
- Source: out/images/<species>/* and out/labels/<species>/*.txt relative to this file.
- Destination: ../dataset/{images,labels}/{train,val,test}/<species>/
- Split ratio per species: approximately 76:12:12 (train:val:test).
- CRITICAL: Images from the same source (e.g., abc123.jpg, abc123_flipped.jpg, abc123_jitter.jpg) are grouped together and ALL go to the same split to prevent data leakage.
- Groups are split, not individual images.
- Prefer groups containing only original images for val/test when possible, but if insufficient originals exist, augmented groups may be used.
- Detect augmented by filename suffixes: _flipped, _jitter, _cutout (including numbered variants like _jitter_1).
- Copy image and its corresponding label (same stem + .txt); skip any image with a missing label (warn).
- Provide --dry-run to preview actions without writing files.
- Print a per-split, per-species summary of counts: original vs augmented.

Notes
- To avoid name collisions between species, we flatten images into each split directory.
- If a species has too few image groups, val/test may be 0 or very small.
- Groups containing augmented images may appear in val/test if there aren't enough original-only groups.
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


def extract_base_identifier(stem: str) -> str:
	"""Extract the base identifier by removing augmentation suffixes.
	E.g., 'abc123_flipped' -> 'abc123', 'abc123_jitter_2' -> 'abc123'
	"""
	# Remove all known augmentation patterns
	base = stem
	# Remove patterns like _flipped, _jitter, _cutout and any trailing numbers
	base = re.sub(r"_(flipped|jitter|cutout)(?:_\d+)?$", "", base, flags=re.IGNORECASE)
	# Keep removing until no more matches (for cases like _jitter_1_cutout)
	while True:
		new_base = re.sub(r"_(flipped|jitter|cutout)(?:_\d+)?$", "", base, flags=re.IGNORECASE)
		if new_base == base:
			break
		base = new_base
	return base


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


def compute_fixed_split_targets(
	total_images: int,
	train_ratio: float,
	val_ratio: float,
	test_ratio: float,
	favor: Literal["val", "test"] = "test",
) -> Tuple[int, int, int]:
	"""Compute fixed integer targets that sum to total_images.
	These targets will be the same for ALL species.
	Strategy: round train and the favored split; assign remainder to the other.
	"""
	total = train_ratio + val_ratio + test_ratio
	tr, vr, ter = train_ratio / total, val_ratio / total, test_ratio / total
	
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


def allocate_groups_to_target(
	groups: List[ImageGroup],
	target: int,
	allow_overshoot: bool = False
) -> Tuple[List[ImageGroup], int]:
	"""Allocate groups until we reach target image count.
	Returns: (selected_groups, actual_image_count)
	Raises ValueError if target cannot be reached.
	"""
	selected = []
	count = 0
	
	for group in groups:
		group_size = len(group.image_paths)
		if count + group_size <= target:
			selected.append(group)
			count += group_size
			if count == target:
				break
		elif allow_overshoot:
			# Add this group even though it overshoots
			selected.append(group)
			count += group_size
			break
	
	return selected, count


@dataclass
class ImageGroup:
	"""A group of images from the same source (original + augmentations)."""
	base_id: str
	image_paths: List[str] = field(default_factory=list)
	has_original: bool = False  # True if group contains at least one non-augmented image


def collect_image_groups(species_img_dir: str) -> Dict[str, ImageGroup]:
	"""Collect images grouped by their base identifier.
	Returns a dict mapping base_id -> ImageGroup.
	"""
	groups: Dict[str, ImageGroup] = {}
	if not os.path.isdir(species_img_dir):
		return groups
	
	for name in os.listdir(species_img_dir):
		path = os.path.join(species_img_dir, name)
		if not os.path.isfile(path) or not is_image_file(name):
			continue
		stem, _ = os.path.splitext(name)
		base_id = extract_base_identifier(stem)
		is_orig = not is_augmented_stem(stem)
		
		if base_id not in groups:
			groups[base_id] = ImageGroup(base_id=base_id)
		
		groups[base_id].image_paths.append(path)
		if is_orig:
			groups[base_id].has_original = True
	
	return groups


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
	max_images: int,
	favor: Literal["val", "test"] = "test",
) -> None:
	rng = random.Random(seed)
	species_list = list_species(src_images_root)
	if not species_list:
		print(f"[ERROR] No species directories found in: {src_images_root}")
		return

	print("--- Final dataset copy (FIXED targets per species) ---")
	print(f"Source images: {src_images_root}")
	print(f"Source labels: {src_labels_root}")
	print(f"Destination:   {dst_root}")
	print(f"Max images per species: {max_images}")
	print(f"Ratios (train:val:test): {ratios[0]}:{ratios[1]}:{ratios[2]}")
	print(f"Seed: {seed}")
	print(f"Dry run: {'yes' if dry_run else 'no'}")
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

	# Compute fixed targets (same for all species)
	max_images_per_species = 1304  # From your data
	train_target, val_target, test_target = compute_fixed_split_targets(
		max_images_per_species, ratios[0], ratios[1], ratios[2], favor
	)
	
	print(f"Fixed targets per species: train={train_target}, val={val_target}, test={test_target}")
	print()

	for sp in species_list:
		sp_img_dir = os.path.join(src_images_root, sp)
		groups_dict = collect_image_groups(sp_img_dir)
		
		if not groups_dict:
			print(f"[INFO] {sp}: No images found, skipping.")
			continue
		
		# Calculate total images available
		total_imgs = sum(len(g.image_paths) for g in groups_dict.values())
		target_total = train_target + val_target + test_target
		
		if total_imgs < target_total:
			raise ValueError(
				f"[ERROR] {sp}: Insufficient images! Has {total_imgs}, needs {target_total}. "
				f"More augmentation required."
			)
		
		# Separate groups: those with originals vs those with only augmented
		groups_with_orig = [g for g in groups_dict.values() if g.has_original]
		groups_only_aug = [g for g in groups_dict.values() if not g.has_original]
		
		# Shuffle both lists deterministically
		rng.shuffle(groups_with_orig)
		rng.shuffle(groups_only_aug)
		
		# All available groups
		all_groups = groups_with_orig + groups_only_aug
		
		# Strategy: Prioritize original groups for val/test
		# Allocate val first, then test, then train gets the rest
		val_groups: List[ImageGroup] = []
		test_groups: List[ImageGroup] = []
		train_groups: List[ImageGroup] = []
		
		# Try to fill val with original groups first
		val_groups, val_count = allocate_groups_to_target(groups_with_orig, val_target, allow_overshoot=True)
		used_groups = set(g.base_id for g in val_groups)
		
		# Remaining original groups
		remaining_orig = [g for g in groups_with_orig if g.base_id not in used_groups]
		
		# Try to fill test with remaining original groups
		test_groups, test_count = allocate_groups_to_target(remaining_orig, test_target, allow_overshoot=True)
		used_groups.update(g.base_id for g in test_groups)
		
		# If val or test are under target, fill from augmented groups
		available_aug = [g for g in groups_only_aug if g.base_id not in used_groups]
		
		if val_count < val_target and available_aug:
			needed = val_target - val_count
			additional, add_count = allocate_groups_to_target(available_aug, needed, allow_overshoot=True)
			val_groups.extend(additional)
			val_count += add_count
			used_groups.update(g.base_id for g in additional)
			available_aug = [g for g in available_aug if g.base_id not in used_groups]
			
		if test_count < test_target and available_aug:
			needed = test_target - test_count
			additional, add_count = allocate_groups_to_target(available_aug, needed, allow_overshoot=True)
			test_groups.extend(additional)
			test_count += add_count
			used_groups.update(g.base_id for g in additional)
			available_aug = [g for g in available_aug if g.base_id not in used_groups]
		
		# Everything else goes to train
		train_groups = [g for g in all_groups if g.base_id not in used_groups]
		train_count = sum(len(g.image_paths) for g in train_groups)
		
		# Verify we hit targets (approximately)
		if val_count < val_target * 0.95 or test_count < test_target * 0.95:
			raise ValueError(
				f"[ERROR] {sp}: Cannot reach targets! val={val_count}/{val_target}, "
				f"test={test_count}/{test_target}. Need more/smaller augmentation groups."
			)
		
		if train_count < train_target * 0.95:
			raise ValueError(
				f"[ERROR] {sp}: Cannot reach train target! train={train_count}/{train_target}. "
				f"Need more augmentation."
			)
		
		# Report if using augmented groups in val/test
		val_aug_count = sum(1 for g in val_groups if not g.has_original)
		test_aug_count = sum(1 for g in test_groups if not g.has_original)
		if val_aug_count > 0 or test_aug_count > 0:
			print(f"[INFO] {sp}: Using augmented groups in val={val_aug_count}, test={test_aug_count}")

		# Copy function per split (now operates on groups)
		def handle_split_groups(groups: List[ImageGroup], split: str, split_summary: SplitSummary) -> None:
			for group in groups:
				for ipath in group.image_paths:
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

		handle_split_groups(train_groups, "train", summary_train)
		handle_split_groups(val_groups, "val", summary_val)
		handle_split_groups(test_groups, "test", summary_test)

	# Print summaries
	print()
	print(f"Target counts: train={train_target}, val={val_target}, test={test_target}")
	print()
	summary_train.print("Train:")
	print()
	summary_val.print("Val:")
	print("    Note: augmented images appear here only if their source group was assigned to val.")
	print()
	summary_test.print("Test:")
	print("    Note: augmented images appear here only if their source group was assigned to test.")


def parse_args(argv: List[str]) -> argparse.Namespace:
	parser = argparse.ArgumentParser(
		description="Copy final dataset with FIXED image counts per species (e.g., 991/156/157), grouping source images together to prevent data leakage.",
		formatter_class=argparse.ArgumentDefaultsHelpFormatter,
	)
	script_dir = os.path.dirname(os.path.abspath(__file__))
	default_src = os.path.join(script_dir, "out")
	default_dataset = os.path.abspath(os.path.join(script_dir, os.pardir, "dataset"))

	parser.add_argument("--source-dir", default=default_src, help="Path to 'out' containing images/ and labels/")
	parser.add_argument("--dataset-dir", default=default_dataset, help="Destination dataset root with images/ and labels/")
	parser.add_argument("--ratios", default="76,12,12", help="Ratios train,val,test as percents or floats")
	parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible splits")
	parser.add_argument("--dry-run", action="store_true", help="Preview what would be copied without writing files")
	parser.add_argument("--max-images", type=int, default=1304, help="Maximum images per species (used to compute fixed targets)")
	parser.add_argument("--favor", choices=["val", "test"], default="test", help="When rounding 76/12/12 to integers, which split gets the +1 (e.g., 991/157/156)")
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

	# Parse ratios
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

	plan_and_copy(
		src_images_root=images_root,
		src_labels_root=labels_root,
		dst_root=dataset_dir,
		ratios=ratios,  # train,val,test
		seed=args.seed,
		dry_run=args.dry_run,
		max_images=args.max_images,
		favor=args.favor,
	)
	return 0


if __name__ == "__main__":
	sys.exit(main(sys.argv))
