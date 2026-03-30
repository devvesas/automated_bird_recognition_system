# look for labels in a $pwd/labels/**/*.txt
# and count how many labels of each class there are
# each line in a label text file presents one object
# most files have one object per file, some have multiple
# values are meaningless for this script, we only care about line numbers
# This script will prefix the filename with the number of objects in it
# e.g. 7913f97c-aba2-4d06-b29b-05a5b6570e3c.jpg with 3 objects
# will be renamed to 3_7913f97c-aba2-4d06-b29b-05a5b6570e3c.jpg
# the corresponding image file will also be renamed so that it matches
# the label file.
# corresponding image file is assumed to be in ../images/<SPECIES>/* with same name but .jpg or similar extension

import os
from pathlib import Path
import re


def count_objects_in_label_file(label_path):
    """Count the number of objects (lines) in a label file."""
    with open(label_path, 'r') as f:
        lines = [line.strip() for line in f if line.strip()]
    return len(lines)


def find_corresponding_image(label_path, images_base_dir):
    """Find the corresponding image file for a given label file."""

    #print(f"Searching for image for label: {label_path}")
    
    # extract the species directory from the label path
    species_dir_name = label_path.parent.name

    #print(f"Species directory: {species_dir_name}")

    label_name = label_path.stem  # filename without extension
    
    # Look in the corresponding species subdirectory
    species_dir_path = images_base_dir / species_dir_name
    
    if species_dir_path.exists() and species_dir_path.is_dir():
        # Look for image files with common extensions
        for ext in ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif']:
            image_path = species_dir_path / f"{label_name}{ext}"
            print(f"Looking for image: {image_path}")
            if image_path.exists():
                return image_path
    else:
        print(f"Species directory not found: {species_dir_path}")
              
    return None


def already_prefixed(filename):
    """Check if filename already has a number prefix."""
    return bool(re.match(r'^\d+_', filename))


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
    print(f"Searching for images in: {images_dir}")
    renamed_count = 0
    skipped_count = 0
    no_image_count = 0
    
    for label_path in label_files:
        # Skip if already prefixed
        if already_prefixed(label_path.name):
            skipped_count += 1
            continue
        
        # Check for corresponding image first
        image_path = None
        if images_dir.exists():
            image_path = find_corresponding_image(label_path, images_dir)
            if not image_path:
                print(f"Skipping {label_path.name}: No corresponding image found")
                no_image_count += 1
                continue
        
        # Count objects in the label file
        num_objects = count_objects_in_label_file(label_path)
        
        # Create new name with prefix
        new_label_name = f"{num_objects}_{label_path.name}"
        new_label_path = label_path.parent / new_label_name
        
        # Rename label file
        try:
            label_path.rename(new_label_path)
            print(f"Renamed: {label_path.name} -> {new_label_name}")
            
            # Rename corresponding image file
            if image_path:
                new_image_name = f"{num_objects}_{image_path.name}"
                new_image_path = image_path.parent / new_image_name
                image_path.rename(new_image_path)
                print(f"  Also renamed image: {image_path.name} -> {new_image_name}")
            
            renamed_count += 1
        
        except Exception as e:
            print(f"Error processing {label_path.name}: {e}")
    
    print(f"\nSummary:")
    print(f"  Renamed: {renamed_count}")
    print(f"  Skipped (already prefixed): {skipped_count}")
    print(f"  Skipped (no image found): {no_image_count}")
    print(f"  Total: {len(label_files)}")


if __name__ == "__main__":
    main()
