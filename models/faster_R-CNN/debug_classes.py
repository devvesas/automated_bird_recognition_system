"""Debug script to check class alignment"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from train_faster_rcnn import register_custom_dataset, DATASET_ROOT
from detectron2.data import DatasetCatalog, MetadataCatalog

# Register dataset
num_classes, categories = register_custom_dataset()

# Get metadata
metadata = MetadataCatalog.get("birds_val")
class_names = metadata.thing_classes

print("=" * 80)
print("Class names from metadata:")
print("=" * 80)
for i, name in enumerate(class_names):
    print(f"{i:2d}: {name}")

print("\n" + "=" * 80)
print("Verifying against JSON:")
print("=" * 80)

# Load JSON directly
with open(f"{DATASET_ROOT}/annotations/instances_val.json", 'r') as f:
    coco_data = json.load(f)
    
print(f"Categories in JSON (count: {len(coco_data['categories'])}):")
for cat in sorted(coco_data['categories'], key=lambda x: x['id']):
    print(f"{cat['id']:2d}: {cat['name']}")

print("\n" + "=" * 80)
print("Sample annotations:")
print("=" * 80)

val_dataset = DatasetCatalog.get("birds_val")
print(f"Dataset size: {len(val_dataset)}")

# Find first image with annotations
found = False
for idx in range(len(val_dataset)):
    sample = val_dataset[idx]
    if 'annotations' in sample and len(sample['annotations']) > 0:
        print(f"\nFirst image with annotations (index {idx}):")
        print(f"File: {sample['file_name']}")
        print(f"Number of annotations: {len(sample['annotations'])}")
        for i, ann in enumerate(sample['annotations'][:3]):
            cat_id = ann['category_id']
            print(f"  Ann {i}: category_id={cat_id}, class={class_names[cat_id] if 0 <= cat_id < len(class_names) else f'OUT OF RANGE! (valid: 0-{len(class_names)-1})'}")
        found = True
        break

if not found:
    print("\nNO IMAGES WITH ANNOTATIONS FOUND!")
