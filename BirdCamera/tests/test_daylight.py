"""
Test script for daylight manager.
Tests sunrise/sunset calculation and daylight status.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from daylight_manager import DaylightManager
from datetime import datetime, timedelta
import configparser


def test_daylight():
    """Test daylight manager."""
    print("=" * 60)
    print("BirdCamera - Daylight Manager Test")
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
    
    # Check location settings
    try:
        latitude = config.getfloat('location', 'latitude')
        longitude = config.getfloat('location', 'longitude')
        timezone = config.get('location', 'timezone')
        offset_minutes = config.getint('location', 'daylight_offset_minutes')
        
        print(f"   ✓ Location settings loaded")
        print(f"   Latitude: {latitude}°")
        print(f"   Longitude: {longitude}°")
        print(f"   Timezone: {timezone}")
        print(f"   Offset: ±{offset_minutes} minutes")
        
    except Exception as e:
        print(f"   ✗ FAILED: Could not read location settings")
        print(f"   Error: {e}")
        return False
    
    # Initialize logger
    print("\n2. Initializing daylight manager...")
    try:
        import logger as log_module
        log_module.initialize_logger('logs', 'INFO')
        
        manager = DaylightManager(config)
        print("   ✓ Daylight manager initialized")
        
    except Exception as e:
        print(f"   ✗ FAILED: Could not initialize daylight manager")
        print(f"   Error: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Get current status
    print("\n3. Current daylight status:")
    try:
        print(manager.get_status_summary())
        
    except Exception as e:
        print(f"   ✗ FAILED: Could not get status")
        print(f"   Error: {e}")
        return False
    
    # Test capture enable/disable
    print("\n4. Testing capture enable check...")
    try:
        is_enabled = manager.is_capture_enabled()
        sunrise, sunset = manager.get_todays_sun_times()
        now = datetime.now(manager.timezone)
        
        print(f"   Current time: {now.strftime('%H:%M:%S')}")
        print(f"   Sunrise: {sunrise.strftime('%H:%M:%S')}")
        print(f"   Sunset: {sunset.strftime('%H:%M:%S')}")
        print(f"   Capture enabled: {is_enabled}")
        
        if is_enabled:
            print("   ✓ Currently in daylight hours - capturing active")
        else:
            print("   ✓ Currently nighttime - capturing disabled")
            
    except Exception as e:
        print(f"   ✗ FAILED: Could not check capture status")
        print(f"   Error: {e}")
        return False
    
    # Calculate year-round daylight variation
    print("\n5. Yearly daylight variation at this location:")
    try:
        from astral.sun import sun
        
        # Test a few key dates
        test_dates = [
            ("Winter Solstice", "2025-12-21"),
            ("Spring Equinox", "2025-03-20"),
            ("Summer Solstice", "2025-06-21"),
            ("Autumn Equinox", "2025-09-23"),
        ]
        
        for name, date_str in test_dates:
            from datetime import date as dt_date
            test_date = dt_date.fromisoformat(date_str)
            
            s = sun(manager.location.observer, date=test_date, tzinfo=manager.timezone)
            sunrise = s['sunrise']
            sunset = s['sunset']
            
            # Apply offset
            offset_delta = timedelta(minutes=offset_minutes)
            sunrise_with_offset = sunrise - offset_delta
            sunset_with_offset = sunset + offset_delta
            
            duration = (sunset_with_offset - sunrise_with_offset).total_seconds() / 3600
            
            print(f"   {name:20} ({date_str}): "
                  f"{sunrise_with_offset.strftime('%H:%M')} - {sunset_with_offset.strftime('%H:%M')} "
                  f"({duration:.1f}h)")
        
    except Exception as e:
        print(f"   ⚠ Could not calculate yearly variation: {e}")
    
    # Special note for polar regions
    if abs(latitude) > 66.5:
        print("\n   ⚠ NOTE: You are in a polar region!")
        print("   During polar night/day periods, the astral library may have")
        print("   special behavior. Test thoroughly during those periods.")
    
    print("\n" + "=" * 60)
    print("✓ All daylight manager tests passed!")
    print("=" * 60)
    print("\nThe system will automatically:")
    print("  - Enable capturing at sunrise (with offset)")
    print("  - Disable capturing at sunset (with offset)")
    print("  - Adjust daily as day length changes throughout the year")
    
    return True


if __name__ == '__main__':
    try:
        success = test_daylight()
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"\n✗ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
