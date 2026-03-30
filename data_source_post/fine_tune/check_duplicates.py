"""Check if any files in the fine-tune set's train images also exist in the final set images."""

from pathlib import Path

DIR_A = Path(r"D:\workspace\bird_detection\data_source_post\fine_tune_set1\images\train")
DIR_B = Path(r"D:\workspace\bird_detection\data\final_set\images")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def collect_filenames(directory: Path) -> set[str]:
    return {
        f.name
        for f in directory.rglob("*")
        if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
    }


def main():
    if not DIR_A.exists():
        print(f"Directory not found: {DIR_A}")
        return
    if not DIR_B.exists():
        print(f"Directory not found: {DIR_B}")
        return

    print(f"Scanning:\n  A: {DIR_A}\n  B: {DIR_B}\n")

    names_a = collect_filenames(DIR_A)
    names_b = collect_filenames(DIR_B)

    duplicates = names_a & names_b

    print(f"Files in A: {len(names_a)}")
    print(f"Files in B: {len(names_b)}")
    print(f"Duplicates: {len(duplicates)}")

    if duplicates:
        print("\nDuplicate filenames:")
        for name in sorted(duplicates):
            print(f"  {name}")
    else:
        print("\nNo duplicate filenames found.")


if __name__ == "__main__":
    main()
