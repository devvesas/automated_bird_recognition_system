"""
Test script for configuration validation.
Tests config file parsing and validation logic.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config_validator import ConfigValidator


def test_config():
    """Test configuration validation."""
    print("=" * 60)
    print("BirdCamera - Configuration Test")
    print("=" * 60)
    
    config_path = 'config.ini'
    
    # Check if config exists
    print(f"\n1. Checking for configuration file: {config_path}...")
    if not os.path.exists(config_path):
        print(f"   ✗ FAILED: Configuration file not found")
        print("   Please copy config.template.ini to config.ini and configure it")
        return False
    
    print(f"   ✓ Configuration file exists")
    
    # Validate configuration
    print(f"\n2. Validating configuration...")
    validator = ConfigValidator(config_path)
    is_valid, errors = validator.validate()
    
    if not is_valid:
        print(f"   ✗ FAILED: Configuration validation failed")
        print(f"\n   Found {len(errors)} error(s):")
        for i, error in enumerate(errors, 1):
            print(f"   {i}. {error}")
        print("\n   Please fix these errors in config.ini")
        return False
    
    print("   ✓ Configuration is valid")
    
    # Display key configuration values
    print("\n3. Configuration summary:")
    
    config = validator.config
    
    print(f"\n   [device]")
    print(f"   - device_id: {config.get('device', 'device_id')}")
    
    print(f"\n   [camera]")
    print(f"   - resolution: {config.get('camera', 'resolution_width')}x{config.get('camera', 'resolution_height')}")
    print(f"   - fps: {config.get('camera', 'fps')}")
    print(f"   - jpeg_quality: {config.get('camera', 'jpeg_quality')}")
    print(f"   - init_max_attempts: {config.get('camera', 'init_max_attempts')}")
    
    print(f"\n   [motion]")
    print(f"   - sensitivity_threshold: {config.get('motion', 'sensitivity_threshold')}")
    print(f"   - cooldown_seconds: {config.get('motion', 'cooldown_seconds')}")
    
    print(f"\n   [storage]")
    storage_mode = config.get('storage', 'image_store_mode')
    print(f"   - image_store_mode: {storage_mode}")
    
    if storage_mode in ['blob', 'local_and_blob']:
        container = config.get('storage', 'azure_container_name', fallback='<not set>')
        print(f"   - azure_container_name: {container}")
        conn_str = config.get('storage', 'azure_connection_string', fallback='')
        if conn_str:
            print(f"   - azure_connection_string: {'*' * 20} (configured)")
        else:
            print(f"   - azure_connection_string: <not set>")
    
    print(f"\n   [upload]")
    print(f"   - retry_check_interval_minutes: {config.get('upload', 'retry_check_interval_minutes')}")
    print(f"   - retry_attempts_threshold: {config.get('upload', 'retry_attempts_threshold')}")
    
    print(f"\n   [disk]")
    print(f"   - usage_threshold_percent: {config.get('disk', 'usage_threshold_percent')}")
    print(f"   - check_interval_minutes: {config.get('disk', 'check_interval_minutes')}")
    print(f"   - notification_interval_minutes: {config.get('disk', 'notification_interval_minutes')}")
    
    print(f"\n   [notifications]")
    print(f"   - failure_threshold: {config.get('notifications', 'failure_threshold')}")
    print(f"   - smtp_server: {config.get('notifications', 'smtp_server')}")
    print(f"   - smtp_port: {config.get('notifications', 'smtp_port')}")
    print(f"   - smtp_user: {config.get('notifications', 'smtp_user')}")
    print(f"   - recipient_emails: {config.get('notifications', 'recipient_emails')}")
    
    print(f"\n   [logging]")
    print(f"   - log_level: {config.get('logging', 'log_level')}")
    
    print("\n" + "=" * 60)
    print("✓ All configuration tests passed!")
    print("=" * 60)
    print("\nYour configuration is valid and ready to use.")
    
    return True


if __name__ == '__main__':
    try:
        success = test_config()
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"\n✗ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
