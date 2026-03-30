import os
import json
import shutil
import yaml
from pathlib import Path
from PIL import Image

# Create the content of 'dataset_COCO' by following the description in this file.
# Target data set structure

# dataset_COCO/
# ├── annotations/
# │   ├── instances_train.json
# │   ├── instances_val.json
# │   └── instances_test.json
# ├── train/
# │   ├── 000000000001.jpg
# │   └── 000000000002.jpg
# ├── val/
# │   ├── 000000000101.jpg
# │   └── 000000000102.jpg
# └── test/
#     ├── 000000000201.jpg
#     └── 000000000202.jpg
    
# Source Dataset Structure  
    
# dataset_YOLO/
# ├── data.yaml
# ├── images/
# │   ├── train/
# │   │   ├── image1.jpg
# │   │   └── image2.jpg
# │   ├── val/
# │   │   ├── image3.jpg
# │   │   └── image4.jpg
# │   └── test/
# │       ├── image5.jpg
# │       └── image6.jpg
# └── labels/
#     ├── train/
#     │   ├── image1.txt
#     │   └── image2.txt
#     ├── val/
#     │   ├── image3.txt
#     │   └── image4.txt
#     └── test/
#         ├── image5.txt
#         └── image6.txt
       

# Example content of the COCO annotations file
       
# {
#   "images": [
#     {
#       "id": 0,                    // Unique image ID
#       "file_name": "image1.jpg",  // Image filename
#       "width": 640,              // Image width in pixels
#       "height": 416              // Image height in pixels
#     }
#   ],
#   "categories": [
#     {
#       "id": 0,                          // Unique category ID
#       "name": "Bluethroat"              // Category name
#     }
#   ],
#   "annotations": [
#     {
#       "image_id": 0,                    // Reference to image
#       "category_id": 2,                 // Reference to category
#       "bbox": [540.0, 295.0, 23.0, 18.0]  // [x, y, width, height] in absolute pixels
#     }
#   ]
# }


# data.yaml file content

# # Dataset configuration for 27 bird species + 1 squirrel class (28 total)

# #train: images/train
# train:  D:/workspace/bird_detection/data/dataset/images/train
# val:  D:/workspace/bird_detection/data/dataset/images/val
# test:  D:/workspace/bird_detection/data/dataset/images/test

# nc: 28

# names:
#   0: Bluethroat
#   1: Bohemian Waxwing
#   2: Brambling
#   3: Common Chaffinch
#   4: Common Redstart
#   5: Common Rosefinch
#   6: Common Wood-Pigeon
#   7: Eurasian Blackbird
#   8: Eurasian Blue Tit
#   9: Eurasian Bullfinch
#   10: Eurasian Jackdaw
#   11: Eurasian Jay
#   12: Eurasian Magpie
#   13: Eurasian Siskin
#   14: Eurasian Tree Sparrow
#   15: European Goldfinch
#   16: European Greenfinch
#   17: European Robin
#   18: European Starling
#   19: Great Spotted Woodpecker
#   20: Great Tit
#   21: Hooded Crow
#   22: House Sparrow
#   23: Red Squirrel
#   24: Redpoll
#   25: White Wagtail
#   26: Willow Tit
#   27: Yellowhammer
  
  
  



# {
#   "images": [
#     {
#       "id": 0,                    // Unique image ID
#       "file_name": "image1.jpg",  // Image filename
#       "width": 640,              // Image width in pixels
#       "height": 416              // Image height in pixels
#     }
#     {
#       "id": 1,                    // Unique image ID
#       "file_name": "image2.jpg",  // Image filename Background image non corresponding annotation
#       "width": 640,              // Image width in pixels
#       "height": 416              // Image height in pixels
#     }
#   ],
#   "categories": [
#     {
#       "id": 0,                          // Unique category ID
#       "name": "Bluethroat"              // Category name
#     }
#   ],
#   "annotations": [
#     {
#       "image_id": 0,                    // Reference to image
#       "category_id": 2,                 // Reference to category
#       "bbox": [540.0, 295.0, 23.0, 18.0]  // [x, y, width, height] in absolute pixels
#     }
#   ]
# }


# To be able to create COCO style annotation from YOLO label the actual image dimensions are needed.
# Here is a a real image in the dataset_YOLO 1_105115661.jpg

# Image:
# 1_105115661.jpg
# Dimensions: 1920 X 1283

# Label:
# 1_105115661.txt
# 24 0.45278 0.534665 0.541519 0.308063


# Step 1 — Convert normalized → pixel values
# # Given
# x_center_norm = 0.45278
# y_center_norm = 0.534665
# width_norm = 0.541519
# height_norm = 0.308063
# image_width = 1920
# image_height = 1283

# # Convert normalized values to absolute pixels
# x_center = x_center_norm * image_width
# y_center = y_center_norm * image_height
# w = width_norm * image_width
# h = height_norm * image_height


# Step 2 — Convert center → top-left (COCO format)
# # Convert YOLO center-based box to COCO top-left format [x_min, y_min, width, height]
# x_min = x_center - w / 2
# y_min = y_center - h / 2

# bbox_coco = [x_min, y_min, w, h]


# Result for your example (1920×1283 image):
# [349.47936, 488.3527805, 1039.71648, 395.244829]

# This should become as following entries in the annotations.json instances_XXX.json

# {
#   "images": [
#     {
#       "id": 1,
#       "file_name": "1_105115661.jpg",
#       "width": 1920,
#       "height": 1283
#     }
#   ],
#   "annotations": [
#     {
#       "id": 1,
#       "image_id": 1,
#       "category_id": 25,
#       "bbox": [349.48, 488.35, 1039.72, 395.24],
#       "area": 410942.56,
#       "iscrowd": 0,
#       "segmentation": []
#     }
#   ],
#   "categories": [
#     {"id": 25, "name": "White Wagtail"}
#   ]
# }

# Categories are only defined ones, no duplicate entries
# GOOD
#   "categories": [
#     {"id": 25, "name": "White Wagtail"}
#   ]
# NO
#   "categories": [
#     {"id": 25, "name": "White Wagtail"},
#     {"id": 25, "name": "White Wagtail"}
#   ]
  

# Images are copied from dataset_YOLO into dataset_COCO
# Now new files are created into the source directory dataset_YOLO
# annotation.json files are created based YOLO labels "1_105115661.txt"

# Do not add paths, paths are later resolved in the code using the dataset.

# GOOD
#   "images": [
#     {
#       "id": 1,
#       "file_name": "1_105115661.jpg",
#       "width": 1920,
#       "height": 1283
#     }

# NO
#   "images": [
#     {
#       "id": 1,
#       "file_name": "train/1_105115661.jpg",
#       "width": 1920,
#       "height": 1283
#     }


def load_yaml_config(yaml_path):
    """Load YAML configuration file with class names."""
    with open(yaml_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def yolo_to_coco_bbox(yolo_bbox, img_width, img_height):
    """
    Convert YOLO format (normalized center-based) to COCO format (absolute pixel top-left based).
    
    Args:
        yolo_bbox: [x_center_norm, y_center_norm, width_norm, height_norm]
        img_width: Image width in pixels
        img_height: Image height in pixels
    
    Returns:
        [x_min, y_min, width, height] in absolute pixels
    """
    x_center_norm, y_center_norm, width_norm, height_norm = yolo_bbox
    
    # Convert normalized values to absolute pixels
    x_center = x_center_norm * img_width
    y_center = y_center_norm * img_height
    w = width_norm * img_width
    h = height_norm * img_height
    
    # Convert center-based to top-left format
    x_min = x_center - w / 2
    y_min = y_center - h / 2
    
    return [x_min, y_min, w, h]


def parse_yolo_label(label_path):
    """
    Parse YOLO format label file.
    
    Returns:
        List of [class_id, x_center, y_center, width, height]
    """
    annotations = []
    if not os.path.exists(label_path):
        return annotations
    
    with open(label_path, 'r') as f:
        for line in f:
            line = line.strip()
            if line:
                parts = line.split()
                class_id = int(parts[0])
                bbox = [float(x) for x in parts[1:5]]
                annotations.append([class_id] + bbox)
    
    return annotations


def convert_split(source_images_dir, source_labels_dir, target_images_dir, 
                  categories, split_name, start_image_id=0, start_annotation_id=0):
    """
    Convert one split (train/val/test) from YOLO to COCO format.
    
    Returns:
        COCO format dictionary with images, annotations, and categories
    """
    coco_data = {
        "images": [],
        "annotations": [],
        "categories": categories
    }
    
    image_id = start_image_id
    annotation_id = start_annotation_id
    
    # Get all image files
    if not os.path.exists(source_images_dir):
        print(f"Warning: {source_images_dir} does not exist. Skipping {split_name}.")
        return coco_data
    
    image_files = [f for f in os.listdir(source_images_dir) 
                   if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
    
    for img_file in sorted(image_files):
        # Get image dimensions
        img_path = os.path.join(source_images_dir, img_file)
        try:
            with Image.open(img_path) as img:
                img_width, img_height = img.size
        except Exception as e:
            print(f"Error reading image {img_path}: {e}")
            continue
        
        # Add image entry
        coco_data["images"].append({
            "id": image_id,
            "file_name": img_file,
            "width": img_width,
            "height": img_height
        })
        
        # Parse corresponding label file
        label_file = os.path.splitext(img_file)[0] + '.txt'
        label_path = os.path.join(source_labels_dir, label_file)
        
        yolo_annotations = parse_yolo_label(label_path)
        
        # Convert each annotation to COCO format
        for yolo_ann in yolo_annotations:
            class_id = yolo_ann[0]
            yolo_bbox = yolo_ann[1:5]
            
            # Convert bbox to COCO format
            coco_bbox = yolo_to_coco_bbox(yolo_bbox, img_width, img_height)
            
            # Calculate area
            area = coco_bbox[2] * coco_bbox[3]
            
            coco_data["annotations"].append({
                "id": annotation_id,
                "image_id": image_id,
                "category_id": class_id,
                "bbox": [round(x, 2) for x in coco_bbox],
                "area": round(area, 2),
                "iscrowd": 0,
                "segmentation": []
            })
            
            annotation_id += 1
        
        # Copy image to target directory
        target_img_path = os.path.join(target_images_dir, img_file)
        os.makedirs(target_images_dir, exist_ok=True)
        shutil.copy2(img_path, target_img_path)
        
        image_id += 1
    
    print(f"Processed {split_name}: {len(coco_data['images'])} images, "
          f"{len(coco_data['annotations'])} annotations")
    
    return coco_data


def main():
    """Main conversion function."""
    # Paths
    source_dir = Path("D:/workspace/bird_detection/data_source_post/fine_tune_set8/out")
    target_dir = Path("D:/workspace/bird_detection/data_source_post/fine_tune_set8/out2")
    yaml_path = source_dir / "data.yaml"
    
    # Load class names from YAML
    if not yaml_path.exists():
        print(f"Error: {yaml_path} not found!")
        return
    
    config = load_yaml_config(yaml_path)
    class_names = config.get('names', {})
    
    # Create categories list
    categories = [{"id": int(cat_id), "name": name} 
                  for cat_id, name in class_names.items()]
    
    print(f"Found {len(categories)} categories")
    
    # Create target directories
    annotations_dir = target_dir / "annotations"
    annotations_dir.mkdir(parents=True, exist_ok=True)
    
    # Process each split
    splits = ['train', 'val']
    
    for split in splits:
        print(f"\nProcessing {split} split...")
        
        source_images = source_dir / "images" / split
        source_labels = source_dir / "labels" / split
        target_images = target_dir / split
        
        # Convert split
        coco_data = convert_split(
            source_images_dir=str(source_images),
            source_labels_dir=str(source_labels),
            target_images_dir=str(target_images),
            categories=categories,
            split_name=split
        )
        
        # Save annotation file
        output_json = annotations_dir / f"instances_{split}.json"
        with open(output_json, 'w') as f:
            json.dump(coco_data, f, indent=2)
        
        print(f"Saved {output_json}")
    
    print("\n✓ Conversion complete!")
    print(f"Output directory: {target_dir.absolute()}")


if __name__ == "__main__":
    main()
    

