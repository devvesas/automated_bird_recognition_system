"""
Configuration validator for BirdCamera application.
Validates configuration file and performs conditional checks based on storage mode.
"""

import configparser
import os
import re
import sys
from typing import Dict, List, Tuple


class ConfigValidator:
    """Validates BirdCamera configuration."""
    
    VALID_STORAGE_MODES = ['local', 'blob', 'local_and_blob']
    VALID_CAPTURE_MODES = ['delayed', 'motion_stopped']
    VALID_LOG_LEVELS = ['DEBUG', 'INFO', 'WARNING', 'ERROR']
    
    def __init__(self, config_path: str):
        """
        Initialize the validator.
        
        Args:
            config_path: Path to the configuration file
        """
        self.config_path = config_path
        self.config = configparser.ConfigParser()
        self.errors: List[str] = []
    
    def validate(self) -> Tuple[bool, List[str]]:
        """
        Validate the configuration file.
        
        Returns:
            Tuple of (is_valid, error_messages)
        """
        self.errors = []
        
        # Check if config file exists
        if not os.path.exists(self.config_path):
            self.errors.append(f"Configuration file not found: {self.config_path}")
            return False, self.errors
        
        # Load configuration
        try:
            self.config.read(self.config_path)
        except Exception as e:
            self.errors.append(f"Failed to read configuration file: {e}")
            return False, self.errors
        
        # Validate each section
        self._validate_device_section()
        self._validate_location_section()
        self._validate_camera_section()
        self._validate_motion_section()
        self._validate_storage_section()
        self._validate_upload_section()
        self._validate_disk_section()
        self._validate_notifications_section()
        self._validate_logging_section()
        
        return len(self.errors) == 0, self.errors
    
    def _validate_device_section(self):
        """Validate [device] section."""
        if not self.config.has_section('device'):
            self.errors.append("Missing [device] section")
            return
        
        # Validate device_id (must be a valid GUID)
        device_id = self.config.get('device', 'device_id', fallback='')
        if not device_id or device_id == 'YOUR_DEVICE_GUID_HERE':
            self.errors.append("[device] device_id must be set to a valid GUID")
        else:
            # Validate GUID format
            guid_pattern = r'^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$'
            if not re.match(guid_pattern, device_id.lower()):
                self.errors.append(f"[device] device_id is not a valid GUID format: {device_id}")
    
    def _validate_location_section(self):
        """Validate [location] section."""
        if not self.config.has_section('location'):
            self.errors.append("Missing [location] section")
            return
        
        # Validate latitude (-90 to 90)
        try:
            latitude = self.config.getfloat('location', 'latitude')
            if latitude < -90 or latitude > 90:
                self.errors.append(f"[location] latitude must be between -90 and 90, got {latitude}")
        except ValueError:
            self.errors.append("[location] latitude must be a valid number")
        except configparser.NoOptionError:
            self.errors.append("[location] Missing required option: latitude")
        
        # Validate longitude (-180 to 180)
        try:
            longitude = self.config.getfloat('location', 'longitude')
            if longitude < -180 or longitude > 180:
                self.errors.append(f"[location] longitude must be between -180 and 180, got {longitude}")
        except ValueError:
            self.errors.append("[location] longitude must be a valid number")
        except configparser.NoOptionError:
            self.errors.append("[location] Missing required option: longitude")
        
        # Validate timezone
        timezone = self.config.get('location', 'timezone', fallback='').strip()
        if not timezone:
            self.errors.append("[location] timezone is required")
        # Note: Full timezone validation would require pytz, just check it's not empty
        
        # Validate daylight offset
        self._validate_int('location', 'daylight_offset_minutes', min_val=-120, max_val=120)
    
    def _validate_camera_section(self):
        """Validate [camera] section."""
        if not self.config.has_section('camera'):
            self.errors.append("Missing [camera] section")
            return
        
        # Validate resolution
        self._validate_int('camera', 'resolution_width', min_val=320, max_val=1920)
        self._validate_int('camera', 'resolution_height', min_val=240, max_val=1080)
        
        # Validate fps
        self._validate_int('camera', 'fps', min_val=1, max_val=60)
        
        # Validate init attempts
        self._validate_int('camera', 'init_max_attempts', min_val=1, max_val=100)
        self._validate_int('camera', 'init_retry_delay_seconds', min_val=1, max_val=300)
        
        # Validate jpeg quality
        self._validate_int('camera', 'jpeg_quality', min_val=0, max_val=100)
    
    def _validate_motion_section(self):
        """Validate [motion] section."""
        if not self.config.has_section('motion'):
            self.errors.append("Missing [motion] section")
            return
        
        self._validate_int('motion', 'sensitivity_threshold', min_val=1, max_val=100000)
        self._validate_int('motion', 'min_motion_area', min_val=1, max_val=1000000)
        self._validate_int('motion', 'max_motion_area', min_val=1, max_val=10000000)
        
        # Validate capture mode
        mode = self.config.get('motion', 'capture_mode', fallback='').lower()
        if mode not in self.VALID_CAPTURE_MODES:
            self.errors.append(
                f"[motion] capture_mode must be one of: {', '.join(self.VALID_CAPTURE_MODES)}"
            )
        
        # Validate mode-specific parameters
        self._validate_float('motion', 'capture_delay_seconds', min_val=0.0, max_val=10.0)
        self._validate_float('motion', 'motion_stopped_threshold', min_val=0.1, max_val=1.0)
        self._validate_float('motion', 'motion_stopped_timeout', min_val=0.5, max_val=30.0)
        self._validate_float('motion', 'motion_stopped_min_duration', min_val=0.0, max_val=5.0)
        
        self._validate_int('motion', 'cooldown_seconds', min_val=0, max_val=3600)
    
    def _validate_storage_section(self):
        """Validate [storage] section with conditional checks."""
        if not self.config.has_section('storage'):
            self.errors.append("Missing [storage] section")
            return
        
        # Validate storage mode
        mode = self.config.get('storage', 'image_store_mode', fallback='').lower()
        if mode not in self.VALID_STORAGE_MODES:
            self.errors.append(
                f"[storage] image_store_mode must be one of: {', '.join(self.VALID_STORAGE_MODES)}"
            )
        
        # Conditional validation based on mode
        if mode in ['blob', 'local_and_blob']:
            # Azure settings are required
            connection_string = self.config.get('storage', 'azure_connection_string', fallback='').strip()
            container_name = self.config.get('storage', 'azure_container_name', fallback='').strip()
            
            if not connection_string:
                self.errors.append(
                    f"[storage] azure_connection_string is required when image_store_mode is '{mode}'"
                )
            
            if not container_name:
                self.errors.append(
                    f"[storage] azure_container_name is required when image_store_mode is '{mode}'"
                )
    
    def _validate_upload_section(self):
        """Validate [upload] section."""
        if not self.config.has_section('upload'):
            self.errors.append("Missing [upload] section")
            return
        
        self._validate_int('upload', 'retry_check_interval_minutes', min_val=1, max_val=1440)
        self._validate_int('upload', 'retry_attempts_threshold', min_val=1, max_val=1000)
    
    def _validate_disk_section(self):
        """Validate [disk] section."""
        if not self.config.has_section('disk'):
            self.errors.append("Missing [disk] section")
            return
        
        self._validate_int('disk', 'usage_threshold_percent', min_val=1, max_val=99)
        self._validate_int('disk', 'check_interval_minutes', min_val=1, max_val=1440)
        self._validate_int('disk', 'notification_interval_minutes', min_val=1, max_val=1440)
    
    def _validate_notifications_section(self):
        """Validate [notifications] section."""
        if not self.config.has_section('notifications'):
            self.errors.append("Missing [notifications] section")
            return
        
        self._validate_boolean('notifications', 'notifications_enabled')
        self._validate_int('notifications', 'failure_threshold', min_val=1, max_val=1000)
        
        # Validate SMTP settings
        smtp_server = self.config.get('notifications', 'smtp_server', fallback='').strip()
        if not smtp_server:
            self.errors.append("[notifications] smtp_server is required")
        
        self._validate_int('notifications', 'smtp_port', min_val=1, max_val=65535)
        
        smtp_user = self.config.get('notifications', 'smtp_user', fallback='').strip()
        if not smtp_user:
            self.errors.append("[notifications] smtp_user is required")
        
        smtp_password = self.config.get('notifications', 'smtp_password', fallback='').strip()
        if not smtp_password:
            self.errors.append("[notifications] smtp_password is required")
        
        recipient_emails = self.config.get('notifications', 'recipient_emails', fallback='').strip()
        if not recipient_emails:
            self.errors.append("[notifications] recipient_emails is required")
        else:
            # Validate email format (basic validation)
            emails = [e.strip() for e in recipient_emails.split(',')]
            email_pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
            for email in emails:
                if not re.match(email_pattern, email):
                    self.errors.append(f"[notifications] Invalid email format: {email}")
    
    def _validate_logging_section(self):
        """Validate [logging] section."""
        if not self.config.has_section('logging'):
            self.errors.append("Missing [logging] section")
            return
        
        log_level = self.config.get('logging', 'log_level', fallback='').upper()
        if log_level not in self.VALID_LOG_LEVELS:
            self.errors.append(
                f"[logging] log_level must be one of: {', '.join(self.VALID_LOG_LEVELS)}"
            )
    
    def _validate_int(self, section: str, key: str, min_val: int = None, max_val: int = None):
        """
        Validate an integer configuration value.
        
        Args:
            section: Configuration section
            key: Configuration key
            min_val: Minimum allowed value (optional)
            max_val: Maximum allowed value (optional)
        """
        try:
            value = self.config.getint(section, key)
            
            if min_val is not None and value < min_val:
                self.errors.append(f"[{section}] {key} must be >= {min_val}, got {value}")
            
            if max_val is not None and value > max_val:
                self.errors.append(f"[{section}] {key} must be <= {max_val}, got {value}")
                
        except ValueError:
            self.errors.append(f"[{section}] {key} must be a valid integer")
        except configparser.NoOptionError:
            self.errors.append(f"[{section}] Missing required option: {key}")
    
    def _validate_float(self, section: str, key: str, min_val: float = None, max_val: float = None):
        """
        Validate a float configuration value.
        
        Args:
            section: Configuration section
            key: Configuration key
            min_val: Minimum allowed value (optional)
            max_val: Maximum allowed value (optional)
        """
        try:
            value = self.config.getfloat(section, key)
            
            if min_val is not None and value < min_val:
                self.errors.append(f"[{section}] {key} must be >= {min_val}, got {value}")
            
            if max_val is not None and value > max_val:
                self.errors.append(f"[{section}] {key} must be <= {max_val}, got {value}")
                
        except ValueError:
            self.errors.append(f"[{section}] {key} must be a valid number")
        except configparser.NoOptionError:
            self.errors.append(f"[{section}] Missing required option: {key}")
    
    def _validate_boolean(self, section: str, key: str):
        """
        Validate a boolean configuration value.
        
        Args:
            section: Configuration section
            key: Configuration key
        """
        try:
            value = self.config.get(section, key, fallback='').lower()
            if value not in ['true', 'false', '1', '0', 'yes', 'no', 'on', 'off']:
                self.errors.append(f"[{section}] {key} must be a boolean (true/false)")
        except configparser.NoOptionError:
            self.errors.append(f"[{section}] Missing required option: {key}")


def validate_config(config_path: str) -> configparser.ConfigParser:
    """
    Validate configuration file and return config object.
    Exits the program if validation fails.
    
    Args:
        config_path: Path to configuration file
        
    Returns:
        Validated ConfigParser object
    """
    validator = ConfigValidator(config_path)
    is_valid, errors = validator.validate()
    
    if not is_valid:
        print("Configuration validation failed:")
        for error in errors:
            print(f"  - {error}")
        print(f"\nPlease fix the errors in {config_path} and try again.")
        sys.exit(1)
    
    print(f"Configuration validated successfully: {config_path}")
    return validator.config


if __name__ == '__main__':
    # Allow testing the validator standalone
    if len(sys.argv) > 1:
        config_path = sys.argv[1]
    else:
        config_path = 'config.ini'
    
    validate_config(config_path)
    print("Configuration is valid!")
