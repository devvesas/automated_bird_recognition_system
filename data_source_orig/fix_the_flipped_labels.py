"""Fix YOLO labels for horizontally flipped images by adjusting x_center to 1 - x_center.

Behavior:
- Looks under 'labels/<species>' for files named '*_flipped.txt' (non-recursive per species).
- For each line in such files, assumes YOLO format: 'class x_center y_center width height'.
- Rewrites x_center -> 1 - x_center; other columns remain unchanged.
- Ignores blank lines, preserves them unchanged. Lines with fewer than 5 tokens are preserved and counted as errors.
- Prints a per-species summary and a final total.

CLI:
- Optional '--root' to point at a custom root directory (default: current working directory).
- Optional '--dry-run' to show what would be changed without writing.

Notes:
- Values are expected to be within [0,1]. If x_center is outside this range, the transformed value is still computed
  and the line is updated, but a warning counter is incremented.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List


@dataclass
class SpeciesStats:
	files_seen: int = 0
	files_changed: int = 0
	lines_updated: int = 0
	malformed_lines: int = 0
	out_of_range: int = 0


def parse_args(argv: List[str]) -> argparse.Namespace:
	p = argparse.ArgumentParser(description="Fix YOLO labels for flipped images (x_center := 1 - x_center)")
	p.add_argument("--root", type=Path, default=Path("."), help="Root directory containing images and labels folders (default: current directory)")
	p.add_argument("--dry-run", action="store_true", help="Show changes but do not write files")
	return p.parse_args(argv)


def is_flipped_label(path: Path) -> bool:
	return path.suffix.lower() == ".txt" and path.stem.lower().endswith("_flipped")


def process_label_file(path: Path, dry_run: bool, stats: SpeciesStats) -> bool:
	"""Process a single *_flipped.txt file. Returns True if file content changed."""
	try:
		lines = path.read_text(encoding="utf-8").splitlines()
	except Exception as e:
		print(f"[warn] Failed to read {path}: {e}", file=sys.stderr)
		return False

	new_lines: List[str] = []
	changed = False
	for line in lines:
		if not line.strip():
			new_lines.append(line)
			continue
		parts = [p for p in line.strip().split() if p != ""]
		if len(parts) < 5:
			# Malformed, keep as-is
			new_lines.append(line)
			stats.malformed_lines += 1
			continue
		cls, x_str, y, w, h, *rest = parts
		try:
			x_val = float(x_str)
		except ValueError:
			new_lines.append(line)
			stats.malformed_lines += 1
			continue
		new_x = 1.0 - x_val
		if x_val < 0.0 or x_val > 1.0:
			stats.out_of_range += 1
		rebuilt = f"{cls} {new_x:.6f} {y} {w} {h}"
		if rebuilt != line:
			changed = True
			stats.lines_updated += 1
		new_lines.append(rebuilt)

	if changed and not dry_run:
		try:
			path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
		except Exception as e:
			print(f"[warn] Failed to write {path}: {e}", file=sys.stderr)
			return False
	return changed


def main(argv: List[str]) -> int:
	args = parse_args(argv)
	root: Path = args.root
	labels_root = root / "labels"

	if not labels_root.exists() or not labels_root.is_dir():
		print(f"[error] Labels root not found: {labels_root}")
		return 1

	total_files_seen = 0
	total_files_changed = 0
	total_lines_updated = 0
	total_malformed = 0
	total_oor = 0

	species_dirs = sorted([p for p in labels_root.iterdir() if p.is_dir()])
	if not species_dirs:
		print(f"[info] No species folders under: {labels_root}")
		return 0

	for species_dir in species_dirs:
		stats = SpeciesStats()
		label_files = [p for p in species_dir.iterdir() if p.is_file() and is_flipped_label(p)]
		for lf in label_files:
			stats.files_seen += 1
			changed = process_label_file(lf, dry_run=args.dry_run, stats=stats)
			if changed:
				stats.files_changed += 1

		total_files_seen += stats.files_seen
		total_files_changed += stats.files_changed
		total_lines_updated += stats.lines_updated
		total_malformed += stats.malformed_lines
		total_oor += stats.out_of_range

		print(
			f"{species_dir.name}: files={stats.files_seen}, changed={stats.files_changed}, "
			f"lines-updated={stats.lines_updated}, malformed={stats.malformed_lines}, OORx={stats.out_of_range}"
		)

	print("\nSummary:")
	print(
		f"TOTAL files={total_files_seen}, changed={total_files_changed}, "
		f"lines-updated={total_lines_updated}, malformed={total_malformed}, OORx={total_oor}"
	)

	if args.dry_run:
		print("\nNote: --dry-run, no files were modified.")

	return 0


if __name__ == "__main__":
	raise SystemExit(main(sys.argv[1:]))