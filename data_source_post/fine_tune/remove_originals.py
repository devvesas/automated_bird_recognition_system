"""
Remove original images from images/train that have oversampled copies (_1).

Only removes e.g. name.jpg if name_1.jpg exists.
Also removes the corresponding label file from labels/train.
"""

import os
from pathlib import Path


def main():
    images_dir = Path('images/train')
    labels_dir = Path('labels/train')

    # Collect all jpg stems (without extension)
    all_files = {f.stem: f for f in images_dir.iterdir() if f.suffix.lower() == '.jpg'}

    to_remove = []
    for stem, filepath in all_files.items():
        # Check if a _1 copy exists — if so, this is the original to remove
        copy_stem = f"{stem}_1"
        if copy_stem in all_files:
            to_remove.append((stem, filepath))

    print(f"Found {len(to_remove)} originals with copies to remove.\n")

    if not to_remove:
        print("Nothing to remove.")
        return

    for stem, filepath in sorted(to_remove):
        print(f"  Removing: {filepath.name}")
        filepath.unlink()

        label_file = labels_dir / f"{stem}.txt"
        if label_file.exists():
            label_file.unlink()

    print(f"\nRemoved {len(to_remove)} images (and their labels).")


if __name__ == '__main__':
    main()
