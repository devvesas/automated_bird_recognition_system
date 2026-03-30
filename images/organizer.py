"""
Organize images into separate folders based on their categories.

Implementation based on the comments:
 - Load filtered.csv from this folder
 - Images in ./out are named by their "ML Catalog Number" (e.g., 42307671.jpg)
 - For each file in ./out, look up its ML Catalog Number in the CSV and read the "MATCHED_FILTER" column
 - Move the image to ./out/<MATCHED_FILTER>/<filename>
 - Record files whose ML Catalog Number is not found and print them at the end
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path
from shutil import move
from typing import Dict, List, Tuple


def load_mapping(csv_path: Path) -> Dict[str, str]:
	"""
	Load mapping from ML Catalog Number -> MATCHED_FILTER.

	Args:
		csv_path: Path to filtered.csv containing columns "ML Catalog Number" and "MATCHED_FILTER".

	Returns:
		Dict mapping catalog number (as string) to category name.
	"""
	mapping: Dict[str, str] = {}
	if not csv_path.is_file():
		raise FileNotFoundError(f"CSV file not found: {csv_path}")

	# Use utf-8-sig to handle potential BOM and ensure unicode characters are read.
	with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
		reader = csv.DictReader(f)
		required = {"ML Catalog Number", "MATCHED_FILTER"}
		missing = [c for c in required if c not in reader.fieldnames]
		if missing:
			raise ValueError(
				"filtered.csv is missing required columns: " + ", ".join(missing)
			)

		for row in reader:
			key = str(row["ML Catalog Number"]).strip()
			val = str(row["MATCHED_FILTER"]).strip()
			if key:  # Ignore empty keys
				mapping[key] = val

	return mapping


def organize_images(
	out_dir: Path, mapping: Dict[str, str], *, allowed_exts: Tuple[str, ...] = (".jpg", ".jpeg", ".png")
) -> Tuple[int, List[Path]]:
	"""
	Move images from out_dir to category subfolders based on mapping.

	Args:
		out_dir: Path to the directory containing images (and where category folders will be created).
		mapping: Dict mapping ML Catalog Number -> category (MATCHED_FILTER).
		allowed_exts: File extensions to consider as images (case-insensitive).

	Returns:
		A tuple (moved_count, unmatched_files)
	"""
	if not out_dir.exists():
		raise FileNotFoundError(f"Out directory not found: {out_dir}")

	moved = 0
	unmatched: List[Path] = []
	allowed = tuple(e.lower() for e in allowed_exts)

	# Only process top-level files; skip directories (which may be category folders created earlier)
	for entry in out_dir.iterdir():
		if not entry.is_file():
			continue
		if entry.suffix.lower() not in allowed:
			continue

		catalog = entry.stem.strip()
		# Quick sanity: require the stem to be digits (as per naming convention)
		if not catalog.isdigit():
			unmatched.append(entry)
			continue

		category = mapping.get(catalog)
		if not category:
			unmatched.append(entry)
			continue

		target_dir = out_dir / category
		target_dir.mkdir(parents=True, exist_ok=True)
		target_path = target_dir / entry.name

		# If target exists (e.g., from a previous copy), remove the source to avoid duplicates.
		if target_path.exists():
			try:
				entry.unlink()
				moved += 1
			except Exception:
				# If deletion fails, leave it and continue
				pass
			continue

		# Move the file into the category folder
		move(str(entry), str(target_path))
		moved += 1

	return moved, unmatched


def main(argv: List[str] | None = None) -> int:
	base_dir = Path(__file__).resolve().parent
	csv_path = base_dir / "filtered.csv"
	out_dir = base_dir / "out"

	try:
		mapping = load_mapping(csv_path)
	except Exception as e:
		print(f"Error loading CSV: {e}", file=sys.stderr)
		return 1

	moved_count, unmatched = organize_images(out_dir, mapping)

	print(f"Moved {moved_count} images into category folders under '{out_dir}'.")
	if unmatched:
		print(f"\nUnmatched images ({len(unmatched)}):")
		for p in unmatched:
			print(f" - {p.name}")
	else:
		print("All images matched a category.")

	return 0


if __name__ == "__main__":
	raise SystemExit(main())
