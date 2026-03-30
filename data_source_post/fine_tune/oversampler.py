import os
import json
import math
import shutil
from pathlib import Path
from collections import defaultdict


def find_images_with_classes(labels_dir, images_dir, target_classes):
    """
    Find image files that contain specific class IDs in their labels.
    
    Args:
        labels_dir: Path to labels directory
        images_dir: Path to images directory
        target_classes: Set of class IDs to look for
    
    Returns:
        Dictionary mapping class_id to list of image file stems
    """
    labels_path = Path(labels_dir)
    images_path = Path(images_dir)
    
    if not labels_path.exists():
        print(f"Labels directory not found: {labels_dir}")
        return {}
    
    if not images_path.exists():
        print(f"Images directory not found: {images_dir}")
        return {}
    
    # Map class IDs to image stems
    class_to_images = defaultdict(set)
    
    # Process all label files
    for label_file in labels_path.glob('*.txt'):
        classes_in_file = set()
        
        try:
            with open(label_file, 'r') as f:
                for line in f:
                    line = line.strip()
                    if line:
                        parts = line.split()
                        if len(parts) >= 5:
                            class_id = int(parts[0])
                            if class_id in target_classes:
                                classes_in_file.add(class_id)
        except Exception as e:
            print(f"Error reading {label_file}: {e}")
            continue
        
        # Add this image to all classes found in it
        for class_id in classes_in_file:
            class_to_images[class_id].add(label_file.stem)
    
    return class_to_images


def find_image_file(images_dir, stem):
    """
    Find the actual image file with given stem (without extension).
    
    Args:
        images_dir: Path to images directory
        stem: Filename without extension
    
    Returns:
        Path object if found, None otherwise
    """
    images_path = Path(images_dir)
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.JPG', '.JPEG', '.PNG']
    
    for ext in image_extensions:
        image_file = images_path / f"{stem}{ext}"
        if image_file.exists():
            return image_file
    
    return None


def oversample_class(images_dir, labels_dir, image_stems, num_copies, class_id):
    """
    Create duplicates of images and labels for a specific class.
    
    Args:
        images_dir: Path to images directory
        labels_dir: Path to labels directory
        image_stems: List of image file stems to duplicate
        num_copies: Number of copies to create for each file
        class_id: Class ID being oversampled (for logging)
    """
    images_path = Path(images_dir)
    labels_path = Path(labels_dir)
    
    copied_count = 0
    
    for stem in image_stems:
        # Find the image file
        image_file = find_image_file(images_dir, stem)
        if not image_file:
            print(f"Warning: Image not found for {stem}")
            continue
        
        # Check if label file exists
        label_file = labels_path / f"{stem}.txt"
        if not label_file.exists():
            print(f"Warning: Label not found for {stem}")
            continue
        
        # Create copies
        for i in range(1, num_copies + 1):
            new_stem = f"{stem}_{i}"
            
            # Copy image
            new_image_file = images_path / f"{new_stem}{image_file.suffix}"
            try:
                shutil.copy2(image_file, new_image_file)
            except Exception as e:
                print(f"Error copying image {image_file} -> {new_image_file}: {e}")
                continue
            
            # Copy label
            new_label_file = labels_path / f"{new_stem}.txt"
            try:
                shutil.copy2(label_file, new_label_file)
                copied_count += 1
            except Exception as e:
                print(f"Error copying label {label_file} -> {new_label_file}: {e}")
                # Remove the image copy if label copy failed
                if new_image_file.exists():
                    new_image_file.unlink()
                continue
    
    return copied_count


def calculate_oversample_multiplier(count):
    """
    Calculate the number of copies to create based on class count.
    
    Rules:
        1-10 labels   -> 3x (2 copies)
        11-20 labels  -> 2x (1 copy)
        21-40 labels  -> 1.5x (round up, so 0-1 copies depending on rounding)
        41-60 labels  -> 1.2x (round up)
        >60 labels    -> no oversampling
    
    Returns:
        Number of additional copies to create (multiplier - 1, since original exists)
    """
    if count <= 10:
        return 2  # 3x total (original + 2 copies)
    elif count <= 20:
        return 1  # 2x total (original + 1 copy)
    elif count <= 40:
        return math.ceil(1.5) - 1  # 1.5x -> 2 total, so 1 copy
    elif count <= 60:
        return math.ceil(1.2) - 1  # 1.2x -> 2 total, so 1 copy
    else:
        return 0  # No oversampling needed


def load_class_counts(json_file='train_classes.json'):
    """
    Load class counts from JSON file.
    
    Args:
        json_file: Path to the JSON file with class counts
    
    Returns:
        Dictionary mapping class_id (int) to count (int)
    """
    if not os.path.exists(json_file):
        print(f"Error: {json_file} not found. Run count_classes.py first.")
        return None
    
    with open(json_file, 'r') as f:
        data = json.load(f)
    
    # Convert string keys back to integers
    return {int(k): v for k, v in data.items()}


def build_oversample_config(class_counts):
    """
    Build oversampling configuration based on class counts.
    
    Args:
        class_counts: Dictionary mapping class_id to count
    
    Returns:
        Dictionary mapping class_id to number of copies to create
    """
    config = {}
    
    for class_id, count in class_counts.items():
        # Skip background class (-1)
        if class_id == -1:
            continue
        
        copies = calculate_oversample_multiplier(count)
        if copies > 0:
            config[class_id] = copies
    
    return config


def main():
    images_dir = 'out/images/train'
    labels_dir = 'out/labels/train'
    json_file = 'train_classes.json'
    
    print("Starting oversampling process...")
    print(f"Images directory: {images_dir}")
    print(f"Labels directory: {labels_dir}")
    print(f"Class counts file: {json_file}\n")
    
    # Load class counts from JSON
    class_counts = load_class_counts(json_file)
    if class_counts is None:
        return
    
    print("Class counts loaded from JSON:")
    print("-" * 40)
    for class_id in sorted(class_counts.keys()):
        count = class_counts[class_id]
        if class_id == -1:
            print(f"  BG (background): {count}")
        else:
            print(f"  Class {class_id:2d}: {count}")
    print("-" * 40)
    
    # Build dynamic oversampling configuration
    oversample_config = build_oversample_config(class_counts)
    
    if not oversample_config:
        print("\nNo classes need oversampling (all classes have >60 samples).")
        return
    
    print("\nOversampling rules:")
    print("  1-10 labels  -> 3x (2 copies)")
    print("  11-20 labels -> 2x (1 copy)")
    print("  21-40 labels -> 1.5x rounded up (1 copy)")
    print("  41-60 labels -> 1.2x rounded up (1 copy)")
    print("  >60 labels   -> no oversampling")
    print(f"\nGenerated oversampling configuration: {oversample_config}\n")
    
    # Find images containing target classes
    target_classes = set(oversample_config.keys())
    class_to_images = find_images_with_classes(labels_dir, images_dir, target_classes)
    
    if not class_to_images:
        print("No images found with target classes.")
        return
    
    # Display what was found
    print("Images found per class:")
    for class_id in sorted(oversample_config.keys()):
        count = len(class_to_images.get(class_id, []))
        copies = oversample_config[class_id]
        total_new = count * copies
        print(f"  Class {class_id:2d}: {count:3d} images -> will create {total_new:3d} copies ({copies}x each)")
    
    print("\nStarting duplication...\n")
    
    # Perform oversampling
    total_created = 0
    for class_id, num_copies in sorted(oversample_config.items()):
        image_stems = class_to_images.get(class_id, [])
        if not image_stems:
            print(f"Class {class_id}: No images to oversample")
            continue
        
        print(f"Processing class {class_id}: {len(image_stems)} images, {num_copies} copies each...")
        created = oversample_class(images_dir, labels_dir, image_stems, num_copies, class_id)
        total_created += created
        print(f"  Created {created} copies")
    
    print(f"\n{'='*50}")
    print(f"Oversampling complete!")
    print(f"Total file pairs created: {total_created}")
    print(f"{'='*50}")


if __name__ == '__main__':
    main()
