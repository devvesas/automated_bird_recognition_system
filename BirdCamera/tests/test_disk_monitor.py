"""
Test script for disk monitoring functionality.
Tests disk usage checking and threshold detection.
"""

import sys
import os
import psutil


def test_disk_monitor():
    """Test disk monitoring."""
    print("=" * 60)
    print("BirdCamera - Disk Monitor Test")
    print("=" * 60)
    
    # Check disk usage
    print("\n1. Checking current disk usage...")
    try:
        disk_usage = psutil.disk_usage('/')
        total_gb = disk_usage.total / (1024**3)
        used_gb = disk_usage.used / (1024**3)
        free_gb = disk_usage.free / (1024**3)
        percent = disk_usage.percent
        
        print(f"   ✓ Disk usage information retrieved")
        print(f"\n   Disk Space:")
        print(f"   - Total: {total_gb:.2f} GB")
        print(f"   - Used:  {used_gb:.2f} GB")
        print(f"   - Free:  {free_gb:.2f} GB")
        print(f"   - Usage: {percent:.1f}%")
        
    except Exception as e:
        print(f"   ✗ FAILED: Could not get disk usage")
        print(f"   Error: {e}")
        return False
    
    # Load configuration and check threshold
    config_path = 'config.ini'
    if os.path.exists(config_path):
        print(f"\n2. Checking against configured threshold...")
        import configparser
        config = configparser.ConfigParser()
        config.read(config_path)
        
        try:
            threshold = config.getint('disk', 'usage_threshold_percent')
            print(f"   Configured threshold: {threshold}%")
            
            if percent >= threshold:
                print(f"   ⚠ WARNING: Disk usage ({percent:.1f}%) exceeds threshold ({threshold}%)")
                print(f"   This would trigger a notification in production")
            else:
                margin = threshold - percent
                print(f"   ✓ Disk usage is below threshold")
                print(f"   Margin: {margin:.1f}% before notification")
            
        except Exception as e:
            print(f"   ⚠ Could not read threshold from config: {e}")
    else:
        print(f"\n2. Configuration file not found: {config_path}")
        print("   Skipping threshold check")
    
    # Test notification intervals
    if os.path.exists(config_path):
        print(f"\n3. Notification settings:")
        try:
            check_interval = config.getint('disk', 'check_interval_minutes')
            notification_interval = config.getint('disk', 'notification_interval_minutes')
            
            print(f"   Check interval: {check_interval} minutes")
            print(f"   Notification interval: {notification_interval} minutes")
            print(f"   (Notifications repeat every {notification_interval} min while over threshold)")
            
        except Exception as e:
            print(f"   ⚠ Could not read intervals: {e}")
    
    # Check captured_images directory size
    print("\n4. Checking captured images directory...")
    captured_dir = 'captured_images'
    
    if os.path.exists(captured_dir):
        try:
            total_size = 0
            file_count = 0
            
            for root, dirs, files in os.walk(captured_dir):
                for file in files:
                    if file.endswith(('.jpg', '.jpeg', '.png')):
                        filepath = os.path.join(root, file)
                        total_size += os.path.getsize(filepath)
                        file_count += 1
            
            total_size_mb = total_size / (1024**2)
            
            print(f"   Images: {file_count}")
            print(f"   Total size: {total_size_mb:.2f} MB")
            
            if file_count > 0:
                avg_size_kb = (total_size / file_count) / 1024
                print(f"   Average size: {avg_size_kb:.1f} KB per image")
                
                # Estimate capacity
                free_space_mb = free_gb * 1024
                estimated_capacity = int(free_space_mb / (total_size_mb / file_count)) if file_count > 0 else 0
                print(f"   Estimated capacity: ~{estimated_capacity:,} more images")
            
        except Exception as e:
            print(f"   ⚠ Could not analyze directory: {e}")
    else:
        print(f"   Directory not found: {captured_dir}")
        print("   Will be created on first image capture")
    
    print("\n" + "=" * 60)
    print("✓ All disk monitor tests passed!")
    print("=" * 60)
    
    # Recommendations
    if percent >= 80:
        print("\n⚠ RECOMMENDATION:")
        print("   Disk usage is high. Consider:")
        print("   - Archiving or deleting old images")
        print("   - Adjusting upload mode to 'blob' to auto-delete after upload")
        print("   - Adding external storage")
    
    return True


if __name__ == '__main__':
    try:
        success = test_disk_monitor()
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"\n✗ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
