import os
import shutil
import random
from pathlib import Path
from collections import defaultdict


def get_image_group(stem):
    """
    Get the base name for an image, removing copy suffixes like _1, _2, etc.
    
    Args:
        stem: Image filename without extension
    
    Returns:
        Tuple of (base_stem, copy_number or None)
    """
    # Check if it ends with _N where N is a small number (1-2 digits).
    # Timestamps like HHMMSS (6 digits) must NOT be treated as copy numbers.
    parts = stem.rsplit('_', 1)
    if len(parts) == 2 and parts[1].isdigit() and len(parts[1]) <= 2:
        return parts[0], int(parts[1])
    return stem, None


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
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.JPG', '.JPEG', '.PNG']
    
    for ext in image_extensions:
        image_file = images_path / f"{stem}{ext}"
        if image_file.exists():
            return image_file
    
    return None


def get_class_for_image(label_file):
    """
    Get all classes present in a label file.
    
    Args:
        label_file: Path to label file
    
    Returns:
        Set of class IDs, or {-1} for background (no labels/empty file)
    """
    classes = set()
    
    if not label_file.exists():
        return {-1}  # Background
    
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
        return {-1}
    
    if not classes:
        return {-1}  # Empty label file = background
    
    return classes


def group_contains_train_only_class(group_members, labels_path, train_only_classes):
    """
    Check if any member of the group contains a train-only class.
    
    Args:
        group_members: List of image stems in the group
        labels_path: Path to labels directory
        train_only_classes: Set of class IDs that should stay in train
    
    Returns:
        True if group contains any train-only class, False otherwise
    """
    for stem in group_members:
        label_file = labels_path / f"{stem}.txt"
        classes = get_class_for_image(label_file)
        if classes & train_only_classes:  # Intersection
            return True
    return False


def organize_images_by_groups(images_dir, labels_dir):
    """
    Organize images into groups (original + copies) and categorize by class.
    
    Returns:
        Dictionary mapping class_id to list of image groups (each group is a list of stems)
    """
    images_path = Path(images_dir)
    labels_path = Path(labels_dir)
    
    # Get all image files
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.JPG', '.JPEG', '.PNG'}
    all_images = []
    for ext in image_extensions:
        all_images.extend([f.stem for f in images_path.glob(f'*{ext}')])
    
    # Group images by base name
    groups = defaultdict(list)
    for stem in all_images:
        base_stem, copy_num = get_image_group(stem)
        groups[base_stem].append(stem)
    
    # Organize groups by class
    class_to_groups = defaultdict(list)
    
    for base_stem, group_members in groups.items():
        # Sort group members (original first, then copies in order)
        group_members.sort(key=lambda x: get_image_group(x)[1] if get_image_group(x)[1] is not None else -1)
        
        # Get classes from the first member (should be the same for all copies)
        first_member = group_members[0]
        label_file = labels_path / f"{first_member}.txt"
        classes = get_class_for_image(label_file)
        
        # Add group to all its classes
        for class_id in classes:
            class_to_groups[class_id].append(group_members)
    
    return class_to_groups


def copy_directory_structure(src_dir, dst_dir):
    """
    Create output directory structure.
    """
    dst_path = Path(dst_dir)
    
    # Create directories
    (dst_path / 'images' / 'train').mkdir(parents=True, exist_ok=True)
    (dst_path / 'images' / 'val').mkdir(parents=True, exist_ok=True)
    (dst_path / 'labels' / 'train').mkdir(parents=True, exist_ok=True)
    (dst_path / 'labels' / 'val').mkdir(parents=True, exist_ok=True)


def copy_file_pair(src_images_dir, src_labels_dir, dst_images_dir, dst_labels_dir, stem):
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
    
    dst_image = Path(dst_images_dir) / image_file.name
    try:
        shutil.copy2(image_file, dst_image)
    except Exception as e:
        print(f"Error copying image {image_file}: {e}")
        return False
    
    # Copy label (may not exist for background images)
    src_label = Path(src_labels_dir) / f"{stem}.txt"
    dst_label = Path(dst_labels_dir) / f"{stem}.txt"
    
    if src_label.exists():
        try:
            shutil.copy2(src_label, dst_label)
        except Exception as e:
            print(f"Error copying label {src_label}: {e}")
            # Remove the copied image if label copy failed
            if dst_image.exists():
                dst_image.unlink()
            return False
    
    return True


def move_file_pair(src_images_dir, src_labels_dir, dst_images_dir, dst_labels_dir, stem):
    """
    Move both image and label file to destination.
    
    Returns:
        True if successful, False otherwise
    """
    # Move image
    image_file = find_image_file(src_images_dir, stem)
    if not image_file:
        print(f"Warning: Image not found for {stem}")
        return False
    
    dst_image = Path(dst_images_dir) / image_file.name
    try:
        shutil.move(str(image_file), str(dst_image))
    except Exception as e:
        print(f"Error moving image {image_file}: {e}")
        return False
    
    # Move label (may not exist for background images)
    src_label = Path(src_labels_dir) / f"{stem}.txt"
    dst_label = Path(dst_labels_dir) / f"{stem}.txt"
    
    if src_label.exists():
        try:
            shutil.move(str(src_label), str(dst_label))
        except Exception as e:
            print(f"Error moving label {src_label}: {e}")
            return False
    
    return True


def main():
    src_images_dir = 'images/train'
    src_labels_dir = 'labels/train'
    out_dir = 'out'
    val_split = 0.15  # 15% for validation
    min_groups_for_val = 20  # Classes with fewer groups than this are train-only
    
    print("Train/Val Split Script")
    print("=" * 60)
    print(f"Source images: {src_images_dir}")
    print(f"Source labels: {src_labels_dir}")
    print(f"Output directory: {out_dir}")
    print(f"Validation split: {val_split * 100:.0f}%")
    
    # Create output directory structure
    print("Creating output directory structure...")
    copy_directory_structure(src_images_dir, out_dir)
    
    # Organize images into groups by class
    print("Analyzing images and grouping...")
    class_to_groups = organize_images_by_groups(src_images_dir, src_labels_dir)
    
    # Classes with too few samples - keep all in train
    train_only_classes = {
        class_id for class_id, groups in class_to_groups.items()
        if class_id != -1 and len(groups) < min_groups_for_val
    }
    print(f"Train-only classes (< {min_groups_for_val} groups): {sorted(train_only_classes)}\n")
    
    # Display statistics
    print("\nDataset composition:")
    for class_id in sorted(class_to_groups.keys()):
        groups = class_to_groups[class_id]
        total_images = sum(len(group) for group in groups)
        if class_id == -1:
            print(f"  Class BG (background): {len(groups)} image groups, {total_images} total images")
        else:
            print(f"  Class {class_id:2d}: {len(groups)} image groups, {total_images} total images")
    
    # First, copy all files to train
    print("\nCopying all files to train directory...")
    train_images_dir = Path(out_dir) / 'images' / 'train'
    train_labels_dir = Path(out_dir) / 'labels' / 'train'
    
    all_stems = set()
    for groups in class_to_groups.values():
        for group in groups:
            all_stems.update(group)
    
    copied = 0
    for stem in all_stems:
        if copy_file_pair(src_images_dir, src_labels_dir, train_images_dir, train_labels_dir, stem):
            copied += 1
    
    print(f"Copied {copied} file pairs to train directory")
    
    # Select groups for validation
    print("\nSelecting validation sets...")
    val_images_dir = Path(out_dir) / 'images' / 'val'
    val_labels_dir = Path(out_dir) / 'labels' / 'val'
    
    random.seed(42)  # For reproducibility (set once before all selections)
    total_moved = 0
    val_stats = {}
    moved_stems = set()  # Track already-moved stems to avoid duplicate warnings
    
    for class_id in sorted(class_to_groups.keys()):
        groups = class_to_groups[class_id]
        
        # Skip classes with too few samples - keep all in train
        if class_id in train_only_classes:
            num_val_groups = 0
            val_groups = []
        else:
            # Filter out groups that contain any train-only class
            eligible_groups = [g for g in groups 
                             if not group_contains_train_only_class(g, Path(src_labels_dir), train_only_classes)]
            
            if not eligible_groups:
                # All groups contain train-only classes, skip validation for this class
                num_val_groups = 0
                val_groups = []
            else:
                # For all other classes, use 15% split
                num_val_groups = max(1, int(len(eligible_groups) * val_split))
                
                # Randomly select groups for validation from eligible groups
                val_groups = random.sample(eligible_groups, num_val_groups)
        
        # Move selected groups to validation
        moved_count = 0
        for group in val_groups:
            for stem in group:
                if stem in moved_stems:
                    moved_count += 1  # Already moved by another class
                elif move_file_pair(train_images_dir, train_labels_dir, val_images_dir, val_labels_dir, stem):
                    moved_stems.add(stem)
                    moved_count += 1
        
        total_moved += moved_count
        val_stats[class_id] = {
            'groups': num_val_groups,
            'images': moved_count,
            'total_groups': len(groups),
            'total_images': sum(len(g) for g in groups)
        }
        
        class_name = 'BG (background)' if class_id == -1 else f'{class_id:2d}'
        print(f"  Class {class_name}: {num_val_groups}/{len(groups)} groups ({moved_count} images) -> val")
    
    print(f"\nTotal images moved to validation: {total_moved}")
    
    # Display final statistics
    print("\n" + "=" * 60)
    print("Split Summary:")
    print("=" * 60)
    
    train_count = len(list(Path(train_images_dir).glob('*.*')))
    val_count = len(list(Path(val_images_dir).glob('*.*')))
    total = train_count + val_count
    
    print(f"Train: {train_count} images ({train_count/total*100:.1f}%)")
    print(f"Val:   {val_count} images ({val_count/total*100:.1f}%)")
    print(f"Total: {total} images")
    
    print("\nValidation split by class:")
    for class_id in sorted(val_stats.keys()):
        stats = val_stats[class_id]
        pct = stats['images'] / stats['total_images'] * 100 if stats['total_images'] > 0 else 0
        class_name = 'BG' if class_id == -1 else f'{class_id:2d}'
        print(f"  Class {class_name}: {stats['images']}/{stats['total_images']} images ({pct:.1f}%) - "
              f"{stats['groups']}/{stats['total_groups']} groups")
    
    print("\n" + "=" * 60)
    print("Split complete!")
    print(f"Output directory: {out_dir}")
    print("=" * 60)


if __name__ == '__main__':
    main()
