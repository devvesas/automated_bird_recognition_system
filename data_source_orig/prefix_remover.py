# look for labels in a $pwd/labels/**/*.txt
# delete any prefix numbers in the filename
# e.g. 3_7913f97c-aba2-4d06-b29b-05a5b6570e3c.jpg
# will be renamed to 7913f97c-aba2-4d06-b29b-05a5b6570e3c.jpg

import os
from pathlib import Path
import re


def has_numeric_prefix(filename):
    """Check if filename has a numeric prefix pattern like '3_' or '12_'."""
    return bool(re.match(r'^\d+_', filename))


def remove_prefix(filename):
    """Remove numeric prefix from filename."""
    return re.sub(r'^\d+_', '', filename)


def find_corresponding_image(label_path, images_base_dir):
    """Find the corresponding image file for a given label file."""
    # Extract the species directory from the label path
    species_dir_name = label_path.parent.name
    label_name = label_path.stem  # filename without extension
    
    # Look in the corresponding species subdirectory
    species_dir_path = images_base_dir / species_dir_name
    
    if species_dir_path.exists() and species_dir_path.is_dir():
        # Look for image files with common extensions
        for ext in ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif']:
            image_path = species_dir_path / f"{label_name}{ext}"
            if image_path.exists():
                return image_path
    
    return None


def main():
    # Get current working directory
    cwd = Path.cwd()
    labels_dir = cwd / "labels"
    images_dir = cwd / "images"
    
    if not labels_dir.exists():
        print(f"Error: Labels directory not found at {labels_dir}")
        return
    
    if not images_dir.exists():
        print(f"Warning: Images directory not found at {images_dir}")
        print("Will only rename label files.")
    
    # Find all .txt files in labels directory and subdirectories
    label_files = list(labels_dir.rglob("*.txt"))
    
    if not label_files:
        print("No label files found.")
        return
    
    print(f"Found {len(label_files)} label files.")
    renamed_count = 0
    skipped_count = 0
    
    for label_path in label_files:
        # Check if file has numeric prefix
        if not has_numeric_prefix(label_path.name):
            skipped_count += 1
            continue
        
        # Create new name without prefix
        new_label_name = remove_prefix(label_path.name)
        new_label_path = label_path.parent / new_label_name
        
        # Check if target file already exists
        if new_label_path.exists():
            print(f"Warning: Cannot rename {label_path.name} - {new_label_name} already exists")
            skipped_count += 1
            continue
        
        # Rename label file
        try:
            label_path.rename(new_label_path)
            print(f"Renamed: {label_path.name} -> {new_label_name}")
            renamed_count += 1
            
            # Find and rename corresponding image file
            if images_dir.exists():
                image_path = find_corresponding_image(label_path, images_dir)
                if image_path and has_numeric_prefix(image_path.name):
                    new_image_name = remove_prefix(image_path.name)
                    new_image_path = image_path.parent / new_image_name
                    
                    # Check if target image already exists
                    if not new_image_path.exists():
                        image_path.rename(new_image_path)
                        print(f"  Also renamed image: {image_path.name} -> {new_image_name}")
                    else:
                        print(f"  Warning: Cannot rename image {image_path.name} - {new_image_name} already exists")
        
        except Exception as e:
            print(f"Error processing {label_path.name}: {e}")
    
    print(f"\nSummary:")
    print(f"  Renamed: {renamed_count}")
    print(f"  Skipped (no prefix or conflict): {skipped_count}")
    print(f"  Total: {len(label_files)}")


if __name__ == "__main__":
    main()