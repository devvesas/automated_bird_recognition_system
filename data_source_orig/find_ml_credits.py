import os
import re

images_root = os.path.join(os.path.dirname(__file__), "images")

# ML Catalog Number: prefix_<purely_numeric_id>[_flipped|_jitter].<ext>
# NOT ML: UUID format (has hyphens), IMG_ pattern, hex hashes
ml_pattern = re.compile(r"^\d+_(\d+)(?:_(?:flipped|jitter|cutout\d*))?\.(?:jpg|jpeg|png)$", re.IGNORECASE)

ml_ids = set()

for species in os.listdir(images_root):
    species_dir = os.path.join(images_root, species)
    if not os.path.isdir(species_dir):
        continue
    for fname in os.listdir(species_dir):
        m = ml_pattern.match(fname)
        if m:
            ml_ids.add(m.group(1))

sorted_ids = sorted(ml_ids, key=lambda x: int(x))

print(f"Total unique ML Catalog Numbers found: {len(sorted_ids)}")

output_path = os.path.join(os.path.dirname(__file__), "ml_credits.md")
with open(output_path, "w", encoding="utf-8") as f:
    f.write("# Macaulay Library Image Credits\n\n")
    f.write("Following images were used to train the model\n\n")
    for ml_id in sorted_ids:
        f.write(f"- ML{ml_id}\n")

print(f"Credits written to: {output_path}")
