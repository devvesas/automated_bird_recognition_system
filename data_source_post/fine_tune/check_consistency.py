import os
from pathlib import Path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

DIRS_TO_CHECK = [
    ("images/train", "labels/train"),
    ("out/images/train", "out/labels/train"),
    ("out2/images/train", "out2/labels/train"),
]


def check_pair(images_dir: Path, labels_dir: Path):
    """Returns (n_images, n_labels, n_matched, n_orphan_labels, n_background) or None if skipped."""
    if not images_dir.exists() or not labels_dir.exists():
        print(f"  Skipping (folder not found)")
        return None

    # Collect stems
    image_stems = {}
    for f in images_dir.iterdir():
        if f.suffix.lower() in IMAGE_EXTENSIONS:
            image_stems[f.stem] = f.name

    label_stems = {}
    for f in labels_dir.iterdir():
        if f.suffix.lower() == ".txt":
            label_stems[f.stem] = f.name

    # Labels without a matching image
    orphan_labels = sorted(set(label_stems) - set(image_stems))
    # Images without a matching label (background images)
    background_images = sorted(set(image_stems) - set(label_stems))
    # Matched pairs
    matched = sorted(set(label_stems) & set(image_stems))

    print(f"  Total images:  {len(image_stems)}")
    print(f"  Total labels:  {len(label_stems)}")
    print(f"  Matched pairs: {len(matched)}")
    print()

    if orphan_labels:
        print(f"  Labels WITHOUT a matching image ({len(orphan_labels)}):")
        for stem in orphan_labels:
            print(f"    {label_stems[stem]}")
    else:
        print("  All labels have a matching image.")

    print()

    if background_images:
        print(f"  Background images (no matching label) ({len(background_images)}):")
        for stem in background_images:
            print(f"    {image_stems[stem]}")
    else:
        print("  No background images found.")

    return (len(image_stems), len(label_stems), len(matched), len(orphan_labels), len(background_images))


def main():
    results = {}
    for img_dir, lbl_dir in DIRS_TO_CHECK:
        print(f"=== {img_dir} / {lbl_dir} ===")
        result = check_pair(Path(img_dir), Path(lbl_dir))
        if result is not None:
            results[f"{img_dir} / {lbl_dir}"] = result
        print()

    # Summary
    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"{'Folder':<40} {'Imgs':>6} {'Lbls':>6} {'Match':>6} {'Orph':>6} {'BG':>6}")
    print("-" * 60)
    tot_img = tot_lbl = tot_match = tot_orph = tot_bg = 0
    for name, (n_img, n_lbl, n_match, n_orph, n_bg) in results.items():
        print(f"{name:<40} {n_img:>6} {n_lbl:>6} {n_match:>6} {n_orph:>6} {n_bg:>6}")
        tot_img += n_img
        tot_lbl += n_lbl
        tot_match += n_match
        tot_orph += n_orph
        tot_bg += n_bg
    print("-" * 60)
    print(f"{'TOTAL':<40} {tot_img:>6} {tot_lbl:>6} {tot_match:>6} {tot_orph:>6} {tot_bg:>6}")


if __name__ == "__main__":
    main()
