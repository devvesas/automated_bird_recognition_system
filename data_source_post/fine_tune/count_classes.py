import os
import json
from pathlib import Path
from collections import defaultdict


def count_classes(labels_dir, images_dir):
    """
    Count occurrences of each class across all label files.
    Images without labels are counted as background images.
    
    Args:
        labels_dir: Path to labels directory
        images_dir: Path to images directory
    
    Returns:
        Dictionary with class_id as key and count as value
    """
    class_counts = defaultdict(int)
    labels_path = Path(labels_dir)
    images_path = Path(images_dir)
    
    if not labels_path.exists():
        print(f"Labels directory not found: {labels_dir}")
        return class_counts
    
    if not images_path.exists():
        print(f"Images directory not found: {images_dir}")
        return class_counts
    
    # Get all image files (common formats)
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
    image_files = set()
    for ext in image_extensions:
        image_files.update(f.stem for f in images_path.glob(f'*{ext}'))
    
    # Track which images have labels
    labeled_images = set()
    
    # Process all .txt files
    for label_file in labels_path.glob('*.txt'):
        labeled_images.add(label_file.stem)
        try:
            with open(label_file, 'r') as f:
                for line in f:
                    line = line.strip()
                    if line:
                        # YOLO format: class_id x_center y_center width height
                        parts = line.split()
                        if len(parts) >= 5:
                            class_id = int(parts[0])
                            class_counts[class_id] += 1
        except Exception as e:
            print(f"Error reading {label_file}: {e}")
    
    # Count images without labels as background (using -1 as class ID)
    background_images = image_files - labeled_images
    if background_images:
        class_counts[-1] = len(background_images)
    
    return class_counts


def main():
    # annotated source set directories
    labels_dir = 'labels/train'
    images_dir = 'images/train'

    # splitted train / val set directories
    labels_dir_train = 'out/labels/train'
    images_dir_train = 'out/images/train'
    labels_dir_val = 'out/labels/val'
    images_dir_val = 'out/images/val'
    
    # Count original dataset
    print("=" * 60)
    print("ORIGINAL DATASET")
    print("=" * 60)
    print(f"Counting classes in: {labels_dir}")
    print(f"Checking images in: {images_dir}\n")
    
    class_counts = count_classes(labels_dir, images_dir)
    
    if class_counts:
        print("Class Distribution:")
        print("-" * 30)
        total = 0
        for class_id in sorted(class_counts.keys()):
            count = class_counts[class_id]
            if class_id == -1:
                print(f"{'BG':>3s} : {count} (background - no labels)")
            else:
                print(f"{class_id:3d} : {count}")
            total += count
        
        print("-" * 30)
        print(f"Total annotations: {total}")
        print(f"Unique classes: {len(class_counts)}")
    else:
        print("No classes found.")
    
    # Count train split
    print("\n" + "=" * 60)
    print("TRAIN SET (after split)")
    print("=" * 60)
    print(f"Counting classes in: {labels_dir_train}")
    print(f"Checking images in: {images_dir_train}\n")
    
    class_counts_train = count_classes(labels_dir_train, images_dir_train)
    
    if class_counts_train:
        print("Class Distribution:")
        print("-" * 30)
        total_train = 0
        for class_id in sorted(class_counts_train.keys()):
            count = class_counts_train[class_id]
            if class_id == -1:
                print(f"{'BG':>3s} : {count} (background - no labels)")
            else:
                print(f"{class_id:3d} : {count}")
            total_train += count
        
        print("-" * 30)
        print(f"Total annotations: {total_train}")
        print(f"Unique classes: {len(class_counts_train)}")
        
        # Export to JSON (convert int keys to strings for JSON compatibility)
        json_data = {str(k): v for k, v in class_counts_train.items()}
        json_file = 'train_classes.json'
        with open(json_file, 'w') as f:
            json.dump(json_data, f, indent=2)
        print(f"\nExported train set classes to: {json_file}")
    else:
        print("No classes found (dataset may not be split yet).")
    
    # Count val split
    print("\n" + "=" * 60)
    print("VALIDATION SET (after split)")
    print("=" * 60)
    print(f"Counting classes in: {labels_dir_val}")
    print(f"Checking images in: {images_dir_val}\n")
    
    class_counts_val = count_classes(labels_dir_val, images_dir_val)
    
    if class_counts_val:
        print("Class Distribution:")
        print("-" * 30)
        total_val = 0
        for class_id in sorted(class_counts_val.keys()):
            count = class_counts_val[class_id]
            if class_id == -1:
                print(f"{'BG':>3s} : {count} (background - no labels)")
            else:
                print(f"{class_id:3d} : {count}")
            total_val += count
        
        print("-" * 30)
        print(f"Total annotations: {total_val}")
        print(f"Unique classes: {len(class_counts_val)}")
    else:
        print("No classes found (dataset may not be split yet).")
    
    # Summary
    if class_counts_train and class_counts_val:
        print("\n" + "=" * 60)
        print("SPLIT SUMMARY")
        print("=" * 60)
        total_combined = total_train + total_val
        print(f"Train annotations: {total_train} ({total_train/total_combined*100:.1f}%)")
        print(f"Val annotations:   {total_val} ({total_val/total_combined*100:.1f}%)")
        print(f"Total annotations: {total_combined}")
        print("=" * 60)


if __name__ == '__main__':
    main()
