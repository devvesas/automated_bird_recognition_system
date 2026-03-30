"""
Find the top 10 images with the most different species in a single image.

Usage:
    python top_species_per_image.py
    python top_species_per_image.py -i my_data.csv
    python top_species_per_image.py -n 5          # top 5 instead of 10
"""

import argparse
import csv
import os
from collections import defaultdict

from class_names import load_class_names, class_label

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def main():
    parser = argparse.ArgumentParser(
        description="Find top N images with the most different species"
    )
    parser.add_argument(
        "-i", "--input", type=str, default="detections.csv",
        help="Input CSV file (default: detections.csv)"
    )
    parser.add_argument(
        "-n", "--top", type=int, default=10,
        help="Number of top images to show (default: 10)"
    )
    args = parser.parse_args()

    csv_path = os.path.join(SCRIPT_DIR, args.input)
    names = load_class_names()

    # imageName -> set of distinct classes
    species_per_image = defaultdict(set)

    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            species_per_image[row["imageName"]].add(int(row["class"]))

    # Sort by number of distinct species, descending
    ranked = sorted(
        species_per_image.items(),
        key=lambda item: len(item[1]),
        reverse=True,
    )

    top = ranked[: args.top]

    print(f"Top {len(top)} images with most different species:\n")
    for rank, (image, classes) in enumerate(top, 1):
        sorted_classes = sorted(classes)
        labels = ", ".join(class_label(c, names) for c in sorted_classes)
        print(f"  {rank:>2}. {image}")
        print(f"      Species ({len(classes)}): {labels}")
        print()


if __name__ == "__main__":
    main()
