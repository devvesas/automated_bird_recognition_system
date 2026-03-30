import os
import shutil
import random
from pathlib import Path
from collections import defaultdict


def get_classes_from_dataset(labels_dir):
    """
    Get all unique class IDs present in a dataset.
    
    Args:
        labels_dir: Path to labels directory
    
    Returns:
        Set of class IDs found
    """
    classes = set()
    labels_path = Path(labels_dir)
    
    if not labels_path.exists():
        return classes
    
    for label_file in labels_path.glob('*.txt'):
        try:
            with open(label_file, 'r') as f:
                for line in f:
                    line = line.strip()
                    if line:
                        parts = line.split()
                        if len(parts) >= 5:
                            class_id = int(parts[0])
                            classes.add(class_id)
        except Exception as e:
            print(f"Error reading {label_file}: {e}")
    
    return classes


def count_annotations_per_class(labels_dir):
    """
    Count the number of annotations for each class in a dataset.
    
    Args:
        labels_dir: Path to labels directory
    
    Returns:
        Dictionary mapping class_id to count of annotations
    """
    class_counts = defaultdict(int)
    labels_path = Path(labels_dir)
    
    if not labels_path.exists():
        return class_counts
    
    for label_file in labels_path.glob('*.txt'):
        try:
            with open(label_file, 'r') as f:
                for line in f:
                    line = line.strip()
                    if line:
                        parts = line.split()
                        if len(parts) >= 5:
                            class_id = int(parts[0])
                            class_counts[class_id] += 1
        except Exception as e:
            print(f"Error reading {label_file}: {e}")
    
    return class_counts


def find_images_by_class(images_dir, labels_dir, target_class, avoid_png=True):
    """
    Find all images containing a specific class.
    
    Args:
        images_dir: Path to images directory
        labels_dir: Path to labels directory
        target_class: Class ID to search for
        avoid_png: If True, skip PNG files
    
    Returns:
        List of image file stems that contain the target class
    """
    images_path = Path(images_dir)
    labels_path = Path(labels_dir)
    
    matching_stems = []
    
    # Get all label files
    for label_file in labels_path.glob('*.txt'):
        stem = label_file.stem
        
        # Check if image exists and is not PNG
        image_file = None
        if avoid_png:
            # Look for non-PNG images
            for ext in ['.jpg', '.jpeg', '.JPG', '.JPEG']:
                img_path = images_path / f"{stem}{ext}"
                if img_path.exists():
                    image_file = img_path
                    break
        else:
            # Look for any image
            for ext in ['.jpg', '.jpeg', '.png', '.bmp', '.JPG', '.JPEG', '.PNG']:
                img_path = images_path / f"{stem}{ext}"
                if img_path.exists():
                    image_file = img_path
                    break
        
        if not image_file:
            continue
        
        # Check if label contains target class
        try:
            with open(label_file, 'r') as f:
                for line in f:
                    line = line.strip()
                    if line:
                        parts = line.split()
                        if len(parts) >= 5:
                            class_id = int(parts[0])
                            if class_id == target_class:
                                matching_stems.append(stem)
                                break
        except Exception as e:
            print(f"Error reading {label_file}: {e}")
    
    return matching_stems


def find_image_file(images_dir, stem):
    """
    Find the actual image file with given stem.
    
    Args:
        images_dir: Path to images directory
        stem: Filename without extension
    
    Returns:
        Path object if found, None otherwise
    """
    images_path = Path(images_dir)
    image_extensions = ['.jpg', '.jpeg', '.JPG', '.JPEG', '.png', '.bmp', '.PNG']
    
    for ext in image_extensions:
        image_file = images_path / f"{stem}{ext}"
        if image_file.exists():
            return image_file
    
    return None


def copy_image_label_pair(src_images_dir, src_labels_dir, dst_images_dir, dst_labels_dir, stem):
    """
    Copy both image and label file to destination.
    
    Returns:
        True if successful, False otherwise
    """
    # Find and copy image
    image_file = find_image_file(src_images_dir, stem)
    if not image_file:
        print(f"Warning: Image not found for {stem}")
        return False
    
    # Skip if it's a PNG (shouldn't happen if we filtered correctly, but double-check)
    if image_file.suffix.lower() == '.png':
        print(f"Skipping PNG file: {image_file.name}")
        return False
    
    dst_image = Path(dst_images_dir) / image_file.name
    
    # Skip if already exists
    if dst_image.exists():
        print(f"Skipping existing file: {image_file.name}")
        return False
    
    try:
        shutil.copy2(image_file, dst_image)
    except Exception as e:
        print(f"Error copying image {image_file}: {e}")
        return False
    
    # Copy label
    src_label = Path(src_labels_dir) / f"{stem}.txt"
    dst_label = Path(dst_labels_dir) / f"{stem}.txt"
    
    if not src_label.exists():
        print(f"Warning: Label not found for {stem}")
        # Remove the copied image
        if dst_image.exists():
            dst_image.unlink()
        return False
    
    try:
        shutil.copy2(src_label, dst_label)
    except Exception as e:
        print(f"Error copying label {src_label}: {e}")
        # Remove the copied image if label copy failed
        if dst_image.exists():
            dst_image.unlink()
        return False
    
    return True


def main():
    # Paths
    current_train_labels = 'out/labels/train'
    current_val_labels = 'out/labels/val'
    
    original_dataset = r'D:\workspace\bird_detection\data\dataset_YOLO'
    original_train_images = Path(original_dataset) / 'images' / 'train'
    original_train_labels = Path(original_dataset) / 'labels' / 'train'
    original_val_images = Path(original_dataset) / 'images' / 'val'
    original_val_labels = Path(original_dataset) / 'labels' / 'val'
    
    dst_train_images = 'out/images/train'
    dst_train_labels = 'out/labels/train'
    dst_val_images = 'out/images/val'
    dst_val_labels = 'out/labels/val'
    
    # Configuration
    min_train_target = 50  # Minimum annotations per class in train set
    min_val_target = 20    # Minimum annotations per class in val set
    
    print("Copy Replay Images Script")
    print("=" * 70)
    print(f"Original dataset: {original_dataset}")
    print(f"Current dataset: out/")
    print(f"Minimum target per class: {min_train_target} train, {min_val_target} val")
    print(f"Avoiding PNG files: Yes\n")
    
    # Check if original dataset exists
    if not original_train_images.exists():
        print(f"ERROR: Original dataset not found at {original_train_images}")
        return
    
    if not Path(current_train_labels).exists():
        print(f"ERROR: Current dataset not found at {current_train_labels}")
        print("Please run train_val_split.py first to create the out/ directory")
        return
    
    # Get annotation counts from current dataset
    print("Analyzing current dataset...")
    current_train_counts = count_annotations_per_class(current_train_labels)
    current_val_counts = count_annotations_per_class(current_val_labels)
    
    print(f"Current train set has {len(current_train_counts)} classes")
    print(f"Current val set has {len(current_val_counts)} classes")
    
    # Get classes from original dataset
    print("\nAnalyzing original dataset...")
    original_train_classes = get_classes_from_dataset(original_train_labels)
    original_val_classes = get_classes_from_dataset(original_val_labels)
    original_classes = original_train_classes | original_val_classes
    
    print(f"Original dataset has {len(original_classes)} classes: {sorted(original_classes)}")
    
    # Determine which classes need topping up
    classes_to_process = set()
    train_needed = {}
    val_needed = {}
    
    for class_id in original_classes:
        train_count = current_train_counts.get(class_id, 0)
        val_count = current_val_counts.get(class_id, 0)
        
        if train_count < min_train_target:
            train_needed[class_id] = min_train_target - train_count
            classes_to_process.add(class_id)
        
        if val_count < min_val_target:
            val_needed[class_id] = min_val_target - val_count
            classes_to_process.add(class_id)
    
    if not classes_to_process:
        print("\nAll classes meet minimum targets! No copying needed.")
        return
    
    print(f"\nClasses needing top-up ({len(classes_to_process)}): {sorted(classes_to_process)}")
    print("\n" + "=" * 70)
    print("Starting replay copy process...\n")
    
    # Process each class that needs topping up
    total_copied_train = 0
    total_copied_val = 0
    
    random.seed(42)  # For reproducibility
    
    for class_id in sorted(classes_to_process):
        current_train = current_train_counts.get(class_id, 0)
        current_val = current_val_counts.get(class_id, 0)
        need_train = train_needed.get(class_id, 0)
        need_val = val_needed.get(class_id, 0)
        
        print(f"Processing class {class_id}:")
        print(f"  Current: {current_train} train, {current_val} val")
        print(f"  Need: {need_train} train, {need_val} val")
        
        # Find images with this class in original dataset
        train_candidates = find_images_by_class(original_train_images, original_train_labels, class_id, avoid_png=True)
        val_candidates = find_images_by_class(original_val_images, original_val_labels, class_id, avoid_png=True)
        
        print(f"  Found {len(train_candidates)} train candidates, {len(val_candidates)} val candidates")
        
        # Copy train samples
        train_copied = 0
        if need_train > 0 and train_candidates:
            # Randomly select samples (or take all if not enough)
            num_to_copy = min(need_train, len(train_candidates))
            selected = random.sample(train_candidates, num_to_copy)
            
            for stem in selected:
                if copy_image_label_pair(original_train_images, original_train_labels, 
                                        dst_train_images, dst_train_labels, stem):
                    train_copied += 1
        
        # Copy val samples
        val_copied = 0
        if need_val > 0 and val_candidates:
            # Randomly select samples (or take all if not enough)
            num_to_copy = min(need_val, len(val_candidates))
            selected = random.sample(val_candidates, num_to_copy)
            
            for stem in selected:
                if copy_image_label_pair(original_val_images, original_val_labels,
                                        dst_val_images, dst_val_labels, stem):
                    val_copied += 1
        
        print(f"  Copied: {train_copied} train, {val_copied} val")
        print(f"  New totals: {current_train + train_copied} train, {current_val + val_copied} val")
        total_copied_train += train_copied
        total_copied_val += val_copied
        
        if train_copied < need_train:
            print(f"  WARNING: Only copied {train_copied}/{need_train} needed train samples")
        if val_copied < need_val:
            print(f"  WARNING: Only copied {val_copied}/{need_val} needed val samples")
        print()
    
    # Final summary
    print("=" * 70)
    print("Replay copy complete!")
    print("=" * 70)
    print(f"Total annotations copied to train: {total_copied_train}")
    print(f"Total annotations copied to val: {total_copied_val}")
    print(f"Total annotations copied: {total_copied_train + total_copied_val}")
    print(f"Classes processed: {len(classes_to_process)}")
    
    # Show updated statistics
    print("\nUpdated dataset class distribution:")
    updated_train_counts = count_annotations_per_class(dst_train_labels)
    updated_val_counts = count_annotations_per_class(dst_val_labels)
    
    print("\nClasses below target:")
    below_target = False
    for class_id in sorted(original_classes):
        train_count = updated_train_counts.get(class_id, 0)
        val_count = updated_val_counts.get(class_id, 0)
        
        if train_count < min_train_target or val_count < min_val_target:
            print(f"  Class {class_id}: {train_count} train (target {min_train_target}), {val_count} val (target {min_val_target})")
            below_target = True
    
    if not below_target:
        print("  All classes meet minimum targets!")


if __name__ == '__main__':
    main()
