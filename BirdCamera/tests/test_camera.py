"""
Test script for camera initialization and image capture.
Verifies that the webcam can be accessed and images can be captured.
"""

import cv2
import sys
import os

def test_camera():
    """Test camera access and capture."""
    print("=" * 60)
    print("BirdCamera - Camera Test")
    print("=" * 60)
    
    # Try to open camera
    print("\n1. Testing camera access...")
    camera = cv2.VideoCapture(0)
    
    if not camera.isOpened():
        print("   ✗ FAILED: Could not open camera")
        print("   Check that your webcam is connected and not in use by another application")
        return False
    
    print("   ✓ Camera opened successfully")
    
    # Set resolution
    print("\n2. Setting camera resolution to 1280x720...")
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    
    actual_width = camera.get(cv2.CAP_PROP_FRAME_WIDTH)
    actual_height = camera.get(cv2.CAP_PROP_FRAME_HEIGHT)
    print(f"   Actual resolution: {int(actual_width)}x{int(actual_height)}")
    
    # Test frame capture
    print("\n3. Testing frame capture...")
    ret, frame = camera.read()
    
    if not ret or frame is None:
        print("   ✗ FAILED: Could not read frame from camera")
        camera.release()
        return False
    
    print(f"   ✓ Frame captured: {frame.shape}")
    
    # Test image save
    print("\n4. Testing image save...")
    test_dir = "captured_images"
    os.makedirs(test_dir, exist_ok=True)
    
    test_image = os.path.join(test_dir, "test_capture.jpg")
    success = cv2.imwrite(test_image, frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    
    if not success:
        print("   ✗ FAILED: Could not save image")
        camera.release()
        return False
    
    print(f"   ✓ Image saved: {test_image}")
    
    # Check file size
    file_size = os.path.getsize(test_image) / 1024  # KB
    print(f"   File size: {file_size:.1f} KB")
    
    # Cleanup
    camera.release()
    
    print("\n" + "=" * 60)
    print("✓ All camera tests passed!")
    print("=" * 60)
    print(f"\nTest image saved at: {test_image}")
    print("You can view this image to verify camera is working correctly.")
    
    return True


if __name__ == '__main__':
    try:
        success = test_camera()
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"\n✗ Test failed with error: {e}")
        sys.exit(1)
