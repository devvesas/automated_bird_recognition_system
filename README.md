# Automated Bird Recognition System

This repository contains the source code for an automated bird recognition system.

## Folder Structure
- `BirdCamera/`: Contains the code for the bird camera system, including image capture, upload, and monitoring scripts. Includes a systemd service definition for running the camera as a background service on a Raspberry Pi.
- `container_and_function/`: Contains the Docker container and Azure Function used for post-processing captured images. Includes the image processing pipeline (`process_files.py`) and deployment scripts for building and pushing the container image.
- `data/`: Contains test results and evaluation outputs. (Note: The full dataset is not included in this repository due to license restrictions and size limitations.)
- `database/`: Contains scripts for setting up and managing the Azure SQL database, including table creation, user management, Key Vault integration, migrations, and data analysis utilities.
- `data_source_orig/`: Contains scripts for preparing and cleaning the original training dataset, including label fixing, image augmentation (flipping, jittering, resizing, cutout), and consistency checks.
- `data_source_post/`: Contains scripts for post-processing the fine-tuning dataset, including train/validation splitting, YOLO-to-COCO format conversion, oversampling, and data consistency checks.
- `images/`: Contains utility scripts for managing and organizing the image dataset, including copying, labeling, cleaning, and consistency verification.
- `models/`: Contains model training and evaluation scripts for YOLOv7, Faster R-CNN, and Deformable DETR, as well as speed tests, parameter counts, and metrics generation.

## Other Files
- `cnn_demo.py`: A standalone educational demo illustrating how a simple CNN detects vertical lines in small grids. Not part of the main bird detection pipeline.
- `ml_credits.md`: Lists the Macaulay Library image IDs used to train the models.