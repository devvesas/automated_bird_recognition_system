import os
from pathlib import Path


def create_empty_labels(images_dir: str, labels_dir: str):
    """
    Create empty label files for images that don't have corresponding labels.
    
    Args:
        images_dir: Directory containing images
        labels_dir: Directory where label files should exist
    """
    images_path = Path(images_dir)
    labels_path = Path(labels_dir)
    
    if not images_path.exists():
        raise ValueError(f"Images directory does not exist: {images_dir}")
    
    # Create labels directory if it doesn't exist
    labels_path.mkdir(parents=True, exist_ok=True)
    
    # Get all image files (common formats)
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
    image_files = [f for f in images_path.iterdir() 
                   if f.is_file() and f.suffix.lower() in image_extensions]
    
    created_count = 0
    existing_count = 0
    
    print(f"Scanning {len(image_files)} images in {images_dir}")
    print(f"Label directory: {labels_dir}\n")
    
    for image_file in image_files:
        # Get corresponding label file name (same name but .txt extension)
        label_file = labels_path / (image_file.stem + '.txt')
        
        if not label_file.exists():
            # Create empty label file
            label_file.touch()
            created_count += 1
            print(f"Created: {label_file.name}")
        else:
            existing_count += 1
    
    print(f"\n{'='*60}")
    print(f"Summary:")
    print(f"  Total images: {len(image_files)}")
    print(f"  Existing labels: {existing_count}")
    print(f"  Created empty labels: {created_count}")
    print(f"{'='*60}")


if __name__ == "__main__":
    images_dir = r"D:\workspace\bird_detection\data\final_set\images"
    labels_dir = r"D:\workspace\bird_detection\data\test_results\labels"
    
    create_empty_labels(images_dir, labels_dir)
