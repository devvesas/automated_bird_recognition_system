#!/usr/bin/env python3
"""
Combine all bird species datasets into unified train/val/test folders.
"""

import os
import shutil
import re
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Tuple

# Configuration
IMAGES_DIR = "./images"
LABELS_DIR = "./labels"
OUTPUT_DIR = "./out"

# Split targets (bird object counts)
TRAIN_TARGET = 875
VAL_TARGET = 187
TEST_TARGET = 188

# Augmentation suffix patterns to identify variants of the same base image
AUGMENTATION_SUFFIXES = ["_flipped", "_jitter", "_cutout"]


def extract_bird_count(filename: str) -> int:
    """
    Extract the bird count from the filename prefix.
    Files prefixed with 0_ are counted as 1 bird.
    """
    match = re.match(r'^(\d+)_', filename)
    if match:
        count = int(match.group(1))
        return 1 if count == 0 else count
    return 0


def get_base_filename(filename: str) -> str:
    """
    Get the base filename without augmentation suffixes.
    Example: "3_uuid_flipped.jpg" -> "3_uuid.jpg"
    """
    stem = Path(filename).stem
    ext = Path(filename).suffix
    
    for suffix in AUGMENTATION_SUFFIXES:
        if stem.endswith(suffix):
            stem = stem[:-len(suffix)]
            break
    
    return stem + ext


def group_augmented_images(image_files: List[str]) -> Dict[str, List[str]]:
    """
    Group images by their base filename (including augmented variants).
    Returns a dict mapping base filename to list of all variants.
    """
    groups = defaultdict(list)
    
    for img_file in image_files:
        base = get_base_filename(img_file)
        groups[base].append(img_file)
    
    return groups


def copy_file_with_check(src_path: Path, dest_path: Path, file_type: str):
    """Copy a file and verify the source exists."""
    if not src_path.exists():
        raise RuntimeError(
            f"Missing {file_type} file: {src_path}\n"
            f"Cannot proceed without all required files."
        )
    
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_path, dest_path)


def copy_image_group(
    species: str,
    image_group: List[str],
    split: str,
    images_base: Path,
    labels_base: Path,
    output_images: Path,
    output_labels: Path
) -> Tuple[int, int]:
    """
    Copy a group of images (base + augmented variants) and their labels.
    Returns: (number of images copied, total bird count)
    """
    images_copied = 0
    total_birds = 0
    
    for img_file in image_group:
        # Get bird count from this image
        bird_count = extract_bird_count(img_file)
        
        # Construct paths
        img_src = images_base / species / img_file
        label_file = Path(img_file).stem + ".txt"
        label_src = labels_base / species / label_file
        
        img_dest = output_images / split / img_file
        label_dest = output_labels / split / label_file
        
        # Copy image and label
        copy_file_with_check(img_src, img_dest, "image")
        copy_file_with_check(label_src, label_dest, "label")
        
        images_copied += 1
        total_birds += bird_count
    
    return images_copied, total_birds


def process_species(species: str, images_base: Path, labels_base: Path, 
                   output_images: Path, output_labels: Path) -> Dict[str, Tuple[int, int]]:
    """
    Process one species and split into train/val/test.
    Returns: dict with split stats (images_count, birds_count)
    """
    print(f"\nProcessing species: {species}")
    
    # Get all image files for this species
    species_img_dir = images_base / species
    if not species_img_dir.exists():
        print(f"  Warning: No images directory found for {species}")
        return {}
    
    image_files = [f.name for f in species_img_dir.iterdir() if f.is_file()]
    
    if not image_files:
        print(f"  Warning: No images found for {species}")
        return {}
    
    # Group augmented images together
    image_groups = group_augmented_images(image_files)
    
    # Calculate bird count for each group (use the base image's count)
    group_info = []
    for base_file, variants in image_groups.items():
        bird_count = extract_bird_count(base_file)
        group_info.append((bird_count, base_file, variants))
    
    # Sort by bird count descending (most birds first)
    group_info.sort(key=lambda x: x[0], reverse=True)
    
    # Split into train/val/test
    stats = {
        'train': [0, 0],  # [images_count, birds_count]
        'val': [0, 0],
        'test': [0, 0]
    }
    
    train_birds = 0
    val_birds = 0
    test_birds = 0
    
    for bird_count, base_file, variants in group_info:
        # Determine which split this group belongs to
        if train_birds < TRAIN_TARGET:
            split = 'train'
            train_birds += bird_count * len(variants)
        elif val_birds < VAL_TARGET:
            split = 'val'
            val_birds += bird_count * len(variants)
        else:
            split = 'test'
            test_birds += bird_count * len(variants)
        
        # Copy the entire group
        imgs_copied, birds_added = copy_image_group(
            species, variants, split,
            images_base, labels_base,
            output_images, output_labels
        )
        
        stats[split][0] += imgs_copied
        stats[split][1] += birds_added
    
    # Print species summary
    print(f"  Train: {stats['train'][0]} images, {stats['train'][1]} birds")
    print(f"  Val:   {stats['val'][0]} images, {stats['val'][1]} birds")
    print(f"  Test:  {stats['test'][0]} images, {stats['test'][1]} birds")
    
    return stats


def main():
    """Main execution function."""
    print("=" * 70)
    print("Bird Dataset Split - Combining all species into train/val/test")
    print("=" * 70)
    
    # Setup paths
    images_base = Path(IMAGES_DIR)
    labels_base = Path(LABELS_DIR)
    output_base = Path(OUTPUT_DIR)
    output_images = output_base / "images"
    output_labels = output_base / "labels"
    
    # Create output directory structure
    for split in ['train', 'val', 'test']:
        (output_images / split).mkdir(parents=True, exist_ok=True)
        (output_labels / split).mkdir(parents=True, exist_ok=True)
    
    print(f"\nInput directories:")
    print(f"  Images: {images_base.absolute()}")
    print(f"  Labels: {labels_base.absolute()}")
    print(f"\nOutput directory: {output_base.absolute()}")
    
    # Get all species subdirectories
    if not images_base.exists():
        raise RuntimeError(f"Images directory not found: {images_base.absolute()}")
    
    species_dirs = [d.name for d in images_base.iterdir() if d.is_dir()]
    
    if not species_dirs:
        raise RuntimeError(f"No species subdirectories found in {images_base.absolute()}")
    
    print(f"\nFound {len(species_dirs)} species: {', '.join(species_dirs)}")
    
    # Process each species
    total_stats = {
        'train': [0, 0],
        'val': [0, 0],
        'test': [0, 0]
    }
    
    for species in sorted(species_dirs):
        try:
            species_stats = process_species(
                species, images_base, labels_base,
                output_images, output_labels
            )
            
            # Accumulate totals
            for split in ['train', 'val', 'test']:
                if split in species_stats:
                    total_stats[split][0] += species_stats[split][0]
                    total_stats[split][1] += species_stats[split][1]
        
        except Exception as e:
            print(f"\n❌ Error processing species '{species}': {e}")
            raise SystemExit(1)
    
    # Print final summary
    print("\n" + "=" * 70)
    print("FINAL SUMMARY")
    print("=" * 70)
    print(f"Train: {total_stats['train'][0]} images, {total_stats['train'][1]} birds")
    print(f"Val:   {total_stats['val'][0]} images, {total_stats['val'][1]} birds")
    print(f"Test:  {total_stats['test'][0]} images, {total_stats['test'][1]} birds")
    print(f"\nTotal: {sum(s[0] for s in total_stats.values())} images, "
          f"{sum(s[1] for s in total_stats.values())} birds")
    print("\n✓ Dataset split completed successfully!")


if __name__ == "__main__":
    main()
