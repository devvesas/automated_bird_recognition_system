"""
Test script for Azure Blob Storage upload functionality.
Tests connection to Azure and uploads a sample image.
"""

import sys
import os
from datetime import datetime
from azure.storage.blob import BlobServiceClient
import configparser


def test_upload():
    """Test Azure Blob upload."""
    print("=" * 60)
    print("BirdCamera - Azure Blob Upload Test")
    print("=" * 60)
    
    # Load configuration
    config_path = 'config.ini'
    if not os.path.exists(config_path):
        print(f"\n✗ Configuration file not found: {config_path}")
        print("Please copy config.template.ini to config.ini and configure it.")
        return False
    
    print(f"\n1. Loading configuration from {config_path}...")
    config = configparser.ConfigParser()
    config.read(config_path)
    
    # Check storage mode
    storage_mode = config.get('storage', 'image_store_mode', fallback='').lower()
    print(f"   Storage mode: {storage_mode}")
    
    if storage_mode not in ['blob', 'local_and_blob']:
        print(f"\n✗ Storage mode is '{storage_mode}', not configured for blob uploads")
        print("Set image_store_mode to 'blob' or 'local_and_blob' in config.ini to test uploads")
        return False
    
    # Get Azure settings
    connection_string = config.get('storage', 'azure_connection_string', fallback='').strip()
    container_name = config.get('storage', 'azure_container_name', fallback='').strip()
    
    if not connection_string:
        print("\n✗ azure_connection_string is not set in config.ini")
        return False
    
    if not container_name:
        print("\n✗ azure_container_name is not set in config.ini")
        return False
    
    print(f"   Container name: {container_name}")
    
    # Test connection
    print("\n2. Testing Azure Blob Storage connection...")
    try:
        blob_service_client = BlobServiceClient.from_connection_string(connection_string)
        print("   ✓ Connection string valid")
    except Exception as e:
        print(f"   ✗ FAILED: Invalid connection string")
        print(f"   Error: {e}")
        return False
    
    # Check container exists
    print(f"\n3. Checking if container '{container_name}' exists...")
    try:
        container_client = blob_service_client.get_container_client(container_name)
        if not container_client.exists():
            print(f"   ✗ FAILED: Container '{container_name}' does not exist")
            print(f"   Please create the container in Azure Portal first")
            return False
        print("   ✓ Container exists")
    except Exception as e:
        print(f"   ✗ FAILED: Could not check container")
        print(f"   Error: {e}")
        return False
    
    # Create test image
    print("\n4. Creating test image...")
    test_image_path = "captured_images/test_capture.jpg"
    
    if not os.path.exists(test_image_path):
        print(f"   ✗ FAILED: Test image not found: {test_image_path}")
        print("   Run test_camera.py first to create a test image")
        return False
    
    file_size = os.path.getsize(test_image_path) / 1024
    print(f"   ✓ Test image found: {test_image_path} ({file_size:.1f} KB)")
    
    # Upload test image
    print("\n5. Uploading test image to Azure Blob Storage...")
    try:
        device_id = config.get('device', 'device_id')
        timestamp = datetime.now()
        blob_name = f"{device_id}_{timestamp.strftime('%Y%m%d_%H%M%S')}_test.jpg"
        
        blob_client = blob_service_client.get_blob_client(
            container=container_name,
            blob=blob_name
        )
        
        with open(test_image_path, 'rb') as data:
            metadata = {
                'CaptureTime': timestamp.isoformat(),
                'Status': 'New',
                'TestUpload': 'True'
            }
            blob_client.upload_blob(data, metadata=metadata, overwrite=True)
        
        print(f"   ✓ Upload successful")
        print(f"   Blob name: {blob_name}")
        
    except Exception as e:
        print(f"   ✗ FAILED: Upload failed")
        print(f"   Error: {e}")
        return False
    
    # Verify upload
    print("\n6. Verifying uploaded blob...")
    try:
        properties = blob_client.get_blob_properties()
        print(f"   ✓ Blob verified")
        print(f"   Size: {properties.size / 1024:.1f} KB")
        print(f"   Content type: {properties.content_settings.content_type}")
        print(f"   Metadata: {properties.metadata}")
        
    except Exception as e:
        print(f"   ✗ WARNING: Could not verify blob")
        print(f"   Error: {e}")
    
    print("\n" + "=" * 60)
    print("✓ All upload tests passed!")
    print("=" * 60)
    print(f"\nTest blob uploaded: {blob_name}")
    print(f"Container: {container_name}")
    print("\nYou can verify the upload in Azure Portal:")
    print(f"Storage Account > Containers > {container_name}")
    
    return True


if __name__ == '__main__':
    try:
        success = test_upload()
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"\n✗ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
