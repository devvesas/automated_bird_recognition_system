"""
Upload All Images Utility
Manually uploads all images from captured_images/ directory to Azure Blob Storage.
Sets metadata (CaptureTime, Status) just like the main capture program.
"""

import os
import sys
from datetime import datetime
from azure.storage.blob import BlobServiceClient
import config_validator


def parse_capture_time_from_filename(filename: str) -> datetime:
    """
    Parse capture time from image filename.
    
    Expected format: {device_id}_{YYYYMMDD}_{HHMMSS}.jpg
    Example: 24a4584e-5ba8-4688-b963-bfce5bb5482c_20251119_231215.jpg
    
    Args:
        filename: Image filename
        
    Returns:
        datetime object of capture time
        
    Raises:
        ValueError: If filename format is invalid
    """
    try:
        # Remove extension
        name_without_ext = os.path.splitext(filename)[0]
        
        # Split by underscore
        parts = name_without_ext.split('_')
        
        if len(parts) < 3:
            raise ValueError(f"Invalid filename format: {filename}")
        
        # Extract date and time parts (last two components)
        date_str = parts[-2]  # YYYYMMDD
        time_str = parts[-1]  # HHMMSS
        
        # Parse datetime
        year = int(date_str[0:4])
        month = int(date_str[4:6])
        day = int(date_str[6:8])
        
        hour = int(time_str[0:2])
        minute = int(time_str[2:4])
        second = int(time_str[4:6])
        
        return datetime(year, month, day, hour, minute, second)
        
    except (ValueError, IndexError) as e:
        raise ValueError(f"Failed to parse capture time from filename '{filename}': {e}")


def upload_all_images(config_path: str = 'config.ini', dry_run: bool = False):
    """
    Upload all images from captured_images/ directory to Azure Blob Storage.
    
    Args:
        config_path: Path to configuration file
        dry_run: If True, only show what would be uploaded without actually uploading
    """
    print("=" * 70)
    print("BirdCamera - Upload All Images Utility")
    print("=" * 70)
    print()
    
    # Load and validate configuration
    print(f"Loading configuration from: {config_path}")
    config = config_validator.validate_config(config_path)
    print("✓ Configuration validated")
    print()
    
    # Check storage mode
    storage_mode = config.get('storage', 'image_store_mode').lower()
    if storage_mode not in ['blob', 'local_and_blob']:
        print(f"ERROR: Storage mode is '{storage_mode}'")
        print("This utility requires storage mode to be 'blob' or 'local_and_blob'")
        print("Please update config.ini and try again.")
        sys.exit(1)
    
    print(f"Storage mode: {storage_mode}")
    
    # Get Azure settings
    connection_string = config.get('storage', 'azure_connection_string')
    container_name = config.get('storage', 'azure_container_name')
    
    print(f"Container: {container_name}")
    print()
    
    # Connect to Azure Blob Storage
    if not dry_run:
        print("Connecting to Azure Blob Storage...")
        try:
            blob_service_client = BlobServiceClient.from_connection_string(connection_string)
            # Test connection by checking if container exists
            container_client = blob_service_client.get_container_client(container_name)
            container_exists = container_client.exists()
            if not container_exists:
                print(f"ERROR: Container '{container_name}' does not exist in Azure Blob Storage")
                sys.exit(1)
            print("✓ Connected to Azure Blob Storage")
            print()
        except Exception as e:
            print(f"ERROR: Failed to connect to Azure Blob Storage: {e}")
            sys.exit(1)
    
    # Get list of images
    images_dir = 'captured_images'
    if not os.path.exists(images_dir):
        print(f"ERROR: Directory '{images_dir}' does not exist")
        sys.exit(1)
    
    image_files = [f for f in os.listdir(images_dir) if f.lower().endswith('.jpg')]
    
    if not image_files:
        print(f"No images found in '{images_dir}/'")
        sys.exit(0)
    
    print(f"Found {len(image_files)} image(s) to upload")
    print()
    
    # Upload images
    uploaded_count = 0
    skipped_count = 0
    error_count = 0
    
    for i, filename in enumerate(image_files, 1):
        image_path = os.path.join(images_dir, filename)
        
        try:
            # Parse capture time from filename
            capture_time = parse_capture_time_from_filename(filename)
            
            print(f"[{i}/{len(image_files)}] {filename}")
            print(f"    Capture Time: {capture_time.strftime('%Y-%m-%d %H:%M:%S')}")
            
            if dry_run:
                # Create date-based folder path: YYYY-MM-DD/filename.jpg
                date_folder = capture_time.strftime('%Y-%m-%d')
                blob_path = f"{date_folder}/{filename}"
                print(f"    [DRY RUN] Would upload to: {container_name}/{blob_path}")
                uploaded_count += 1
            else:
                # Create date-based folder path: YYYY-MM-DD/filename.jpg
                date_folder = capture_time.strftime('%Y-%m-%d')
                blob_name = f"{date_folder}/{filename}"
                
                # Check if blob already exists
                blob_client = blob_service_client.get_blob_client(
                    container=container_name,
                    blob=blob_name
                )
                
                if blob_client.exists():
                    print(f"    ⚠ Already exists in blob storage - skipping")
                    skipped_count += 1
                    continue
                
                # Upload image with metadata
                with open(image_path, 'rb') as data:
                    metadata = {
                        'CaptureTime': capture_time.isoformat(),
                        'Status': 'New'
                    }
                    blob_client.upload_blob(data, metadata=metadata, overwrite=False)
                
                print(f"    ✓ Uploaded successfully")
                uploaded_count += 1
            
        except ValueError as e:
            print(f"    ✗ Failed to parse filename: {e}")
            error_count += 1
        except Exception as e:
            print(f"    ✗ Upload failed: {e}")
            error_count += 1
        
        print()
    
    # Summary
    print("=" * 70)
    print("Upload Summary")
    print("=" * 70)
    
    if dry_run:
        print("[DRY RUN MODE - No actual uploads performed]")
        print()
    
    print(f"Total images found:    {len(image_files)}")
    print(f"Successfully uploaded: {uploaded_count}")
    if skipped_count > 0:
        print(f"Already existed:       {skipped_count}")
    if error_count > 0:
        print(f"Errors:                {error_count}")
    print()
    
    if error_count > 0:
        print("⚠ Some uploads failed. Check error messages above.")
        sys.exit(1)
    elif uploaded_count > 0 and not dry_run:
        print("✓ All images uploaded successfully!")
    elif skipped_count == len(image_files):
        print("✓ All images already exist in blob storage")
    
    # Delete local files if in 'blob' mode
    if storage_mode == 'blob' and uploaded_count > 0 and not dry_run:
        print()
        delete = input("Delete local images after successful upload? (y/N): ").strip().lower()
        if delete == 'y':
            deleted_count = 0
            for filename in image_files:
                image_path = os.path.join(images_dir, filename)
                try:
                    # Parse capture time to get correct blob path
                    capture_time = parse_capture_time_from_filename(filename)
                    date_folder = capture_time.strftime('%Y-%m-%d')
                    blob_name = f"{date_folder}/{filename}"
                    
                    # Only delete files that were uploaded (not skipped or errored)
                    blob_client = blob_service_client.get_blob_client(
                        container=container_name,
                        blob=blob_name
                    )
                    if blob_client.exists():
                        os.remove(image_path)
                        deleted_count += 1
                except Exception as e:
                    print(f"Failed to delete {filename}: {e}")
            
            print(f"✓ Deleted {deleted_count} local image(s)")


def main():
    """Main entry point."""
    # Check for command line arguments
    dry_run = '--dry-run' in sys.argv or '-n' in sys.argv
    config_path = 'config.ini'
    
    # Allow custom config path
    for arg in sys.argv[1:]:
        if not arg.startswith('-') and arg.endswith('.ini'):
            config_path = arg
    
    if '--help' in sys.argv or '-h' in sys.argv:
        print("Usage: python3 upload_all_images.py [config.ini] [--dry-run]")
        print()
        print("Uploads all images from captured_images/ to Azure Blob Storage")
        print()
        print("Options:")
        print("  config.ini    Path to configuration file (default: config.ini)")
        print("  --dry-run     Show what would be uploaded without actually uploading")
        print("  -n            Same as --dry-run")
        print("  --help        Show this help message")
        print()
        print("Examples:")
        print("  python3 upload_all_images.py")
        print("  python3 upload_all_images.py --dry-run")
        print("  python3 upload_all_images.py /path/to/config.ini")
        sys.exit(0)
    
    # Check if config file exists
    if not os.path.exists(config_path):
        print(f"ERROR: Configuration file not found: {config_path}")
        print("Please create config.ini from config.template.ini")
        sys.exit(1)
    
    try:
        upload_all_images(config_path, dry_run)
    except KeyboardInterrupt:
        print("\n\nInterrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\nFATAL ERROR: {e}")
        sys.exit(1)


if __name__ == '__main__':
    main()
