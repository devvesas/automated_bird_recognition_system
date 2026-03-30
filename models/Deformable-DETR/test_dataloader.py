"""
Quick test to verify DETR dataloader works correctly
"""

import os
import json
from PIL import Image
from transformers import DetrImageProcessor

# Test configuration
DATASET_ROOT = "D:/workspace/bird_detection/data/dataset_COCO-DETR"
IMG_SIZE_MIN = 800
IMG_SIZE_MAX = 1333

# Initialize processor
processor = DetrImageProcessor.from_pretrained(
    "facebook/detr-resnet-50",
    size={"shortest_edge": IMG_SIZE_MIN, "longest_edge": IMG_SIZE_MAX}
)

# Load a sample annotation
ann_file = os.path.join(DATASET_ROOT, "annotations", "instances_train.json")
with open(ann_file, 'r') as f:
    coco_data = json.load(f)

# Find an image with annotations
img_with_ann = None
for img in coco_data['images']:
    img_id = img['id']
    annotations = [ann for ann in coco_data['annotations'] if ann['image_id'] == img_id]
    if annotations:
        img_with_ann = img
        break

if not img_with_ann:
    print("No images with annotations found!")
    exit(1)

first_img = img_with_ann
img_id = first_img['id']
img_path = os.path.join(DATASET_ROOT, "train", first_img['file_name'])

print(f"Testing with image: {first_img['file_name']}")
print(f"Image ID: {img_id}")

# Load image
image = Image.open(img_path).convert("RGB")
print(f"Image size: {image.size}")

# Get annotations for this image
annotations = [ann for ann in coco_data['annotations'] if ann['image_id'] == img_id]
print(f"Number of annotations: {len(annotations)}")

if annotations:
    print(f"Sample annotation: {annotations[0]}")

# Create target in DETR format
target = {
    "image_id": img_id,
    "annotations": annotations
}

print("\nAttempting to process with DETR processor...")

try:
    # Test the processor
    encoding = processor(images=image, annotations=target, return_tensors="pt")
    print("✓ Success!")
    print(f"Pixel values shape: {encoding['pixel_values'].shape}")
    print(f"Labels keys: {encoding['labels'][0].keys()}")
    print(f"Boxes shape: {encoding['labels'][0]['boxes'].shape}")
    print(f"Labels shape: {encoding['labels'][0]['class_labels'].shape}")
except Exception as e:
    print(f"✗ Failed with error:")
    print(f"  {type(e).__name__}: {e}")
