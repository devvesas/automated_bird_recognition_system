import os
import argparse
from pathlib import Path


def has_class_28(label_file_path):
    """
    Check if a label file contains class 28.
    Returns True if class 28 is found in the file.
    """
    try:
        with open(label_file_path, 'r') as f:
            for line in f:
                line = line.strip()
                if line:
                    # YOLO format: class_id x_center y_center width height
                    parts = line.split()
                    if len(parts) >= 5:
                        class_id = int(parts[0])
                        if class_id == 28:
                            return True
        return False
    except Exception as e:
        print(f"Error reading {label_file_path}: {e}")
        return False


def find_bad_images(images_dir, labels_dir):
    """
    Find all bad images (images with labels containing class 28).
    
    Args:
        images_dir: Path to images/train directory
        labels_dir: Path to labels/train directory
    
    Returns:
        List of tuples (image_path, label_path) for bad images
    """
    bad_images = []
    
    # Get all image files
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
    images_path = Path(images_dir)
    
    if not images_path.exists():
        print(f"Images directory not found: {images_dir}")
        return bad_images
    
    for image_file in images_path.iterdir():
        if image_file.suffix.lower() in image_extensions:
            # Get corresponding label file
            label_filename = image_file.stem + '.txt'
            label_path = Path(labels_dir) / label_filename
            
            # Check if label file exists and contains class 28
            if label_path.exists():
                if has_class_28(label_path):
                    bad_images.append((str(image_file), str(label_path)))
    
    return bad_images


def remove_bad_images(bad_images, dry_run=True):
    """
    Remove bad images and their corresponding label files.
    
    Args:
        bad_images: List of tuples (image_path, label_path)
        dry_run: If True, only print what would be removed without actually removing
    """
    if not bad_images:
        print("No bad images found.")
        return
    
    print(f"\n{'[DRY RUN] ' if dry_run else ''}Found {len(bad_images)} bad image(s):\n")
    
    for image_path, label_path in bad_images:
        print(f"  Image: {image_path}")
        print(f"  Label: {label_path}")
        print()
        
        if not dry_run:
            try:
                # Remove image file
                if os.path.exists(image_path):
                    os.remove(image_path)
                    print(f"  ✓ Removed image: {image_path}")
                
                # Remove label file
                if os.path.exists(label_path):
                    os.remove(label_path)
                    print(f"  ✓ Removed label: {label_path}")
                
                print()
            except Exception as e:
                print(f"  ✗ Error removing files: {e}\n")
    
    if dry_run:
        print(f"\n[DRY RUN] {len(bad_images)} image(s) and their labels would be removed.")
        print("Run without --dry-run to actually remove the files.")
    else:
        print(f"\n✓ Successfully removed {len(bad_images)} bad image(s) and their labels.")


def main():
    parser = argparse.ArgumentParser(
        description='Remove bad images (class 28) from YOLO dataset'
    )
    parser.add_argument(
        '--images-dir',
        type=str,
        default='images/train',
        help='Path to images directory (default: images/train)'
    )
    parser.add_argument(
        '--labels-dir',
        type=str,
        default='labels/train',
        help='Path to labels directory (default: labels/train)'
    )
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='Show what would be removed without actually removing files'
    )
    
    args = parser.parse_args()
    
    # Find bad images
    print(f"Scanning for bad images (class 28)...")
    print(f"  Images directory: {args.images_dir}")
    print(f"  Labels directory: {args.labels_dir}")
    
    bad_images = find_bad_images(args.images_dir, args.labels_dir)
    
    # Remove bad images
    remove_bad_images(bad_images, dry_run=args.dry_run)


if __name__ == '__main__':
    main()
