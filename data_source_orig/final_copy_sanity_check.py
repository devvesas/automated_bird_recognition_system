#!/usr/bin/env python3
"""
Sanity-check the final dataset copy.
Verifies that every image has a corresponding label file in each split.
"""

import sys
from pathlib import Path
from typing import Dict, List, Tuple


# Configuration
OUTPUT_DIR = "./out"
LABEL_EXTENSION = ".txt"
SPLITS = ["train", "val", "test"]


def verify_split(split: str, output_base: Path) -> Tuple[bool, Dict[str, int]]:
    """
    Verify that all images in a split have corresponding labels.
    
    Args:
        split: The split name (train/val/test)
        output_base: Base path to the output directory
        
    Returns:
        Tuple of (success, stats_dict)
        where stats_dict contains: images, labels, matched, missing, orphans
    """
    images_dir = output_base / "images" / split
    labels_dir = output_base / "labels" / split
    
    # Initialize stats
    stats = {
        'images': 0,
        'labels': 0,
        'matched': 0,
        'missing': 0,
        'orphans': 0
    }
    
    # Get all image files
    if not images_dir.exists():
        print(f"[{split}] Warning: Images directory does not exist: {images_dir}")
        return True, stats
    
    image_files = [f for f in images_dir.iterdir() if f.is_file()]
    stats['images'] = len(image_files)
    
    # Get all label files
    if not labels_dir.exists():
        print(f"[{split}] Warning: Labels directory does not exist: {labels_dir}")
        return False if stats['images'] > 0 else True, stats
    
    label_files = [f for f in labels_dir.iterdir() if f.is_file() and f.suffix == LABEL_EXTENSION]
    stats['labels'] = len(label_files)
    
    # Create sets of stems for comparison
    image_stems = {f.stem for f in image_files}
    label_stems = {f.stem for f in label_files}
    
    # Find missing labels (images without labels)
    missing_labels = image_stems - label_stems
    stats['missing'] = len(missing_labels)
    
    # Find orphan labels (labels without images)
    orphan_labels = label_stems - image_stems
    stats['orphans'] = len(orphan_labels)
    
    # Calculate matched pairs
    stats['matched'] = len(image_stems & label_stems)
    
    # Report missing labels
    success = True
    if missing_labels:
        success = False
        for stem in sorted(missing_labels):
            # Find the actual image file with this stem
            img_file = next((f for f in image_files if f.stem == stem), None)
            if img_file:
                expected_label = labels_dir / f"{stem}{LABEL_EXTENSION}"
                print(f"[{split}][MISSING LABEL] {img_file.name} -> {expected_label.relative_to(output_base)} (not found)")
    
    # Report orphan labels
    if orphan_labels:
        success = False
        for stem in sorted(orphan_labels):
            label_file = labels_dir / f"{stem}{LABEL_EXTENSION}"
            print(f"[{split}][ORPHAN LABEL] {label_file.relative_to(output_base)} (no matching image)")
    
    return success, stats


def main():
    """Main execution function."""
    print("=" * 70)
    print("Dataset Sanity Check - Verifying image-label pairs")
    print("=" * 70)
    
    output_base = Path(OUTPUT_DIR)
    
    if not output_base.exists():
        print(f"\nError: Output directory does not exist: {output_base.absolute()}")
        sys.exit(1)
    
    print(f"\nChecking directory: {output_base.absolute()}\n")
    
    all_success = True
    total_stats = {
        'images': 0,
        'labels': 0,
        'matched': 0,
        'missing': 0,
        'orphans': 0
    }
    
    # Check each split
    for split in SPLITS:
        success, stats = verify_split(split, output_base)
        
        # Print split summary
        print(f"[{split}] images={stats['images']} labels={stats['labels']} "
              f"matched={stats['matched']} missing={stats['missing']} orphans={stats['orphans']}")
        
        # Accumulate totals
        for key in total_stats:
            total_stats[key] += stats[key]
        
        if not success:
            all_success = False
    
    # Print final result
    print("\n" + "=" * 70)
    if all_success:
        print("✓ Sanity check PASSED")
        print(f"Total: {total_stats['images']} images, {total_stats['labels']} labels, "
              f"{total_stats['matched']} matched pairs")
        print("=" * 70)
        sys.exit(0)
    else:
        print("✗ Sanity check FAILED")
        print(f"Total: {total_stats['images']} images, {total_stats['labels']} labels")
        print(f"Issues: {total_stats['missing']} missing labels, {total_stats['orphans']} orphan labels")
        print("=" * 70)
        print("\nPlease review the errors listed above.")
        sys.exit(1)


if __name__ == "__main__":
    main()
