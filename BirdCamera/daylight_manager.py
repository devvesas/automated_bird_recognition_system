"""
Daylight manager for BirdCamera application.
Calculates sunrise/sunset times and determines if image capture should be active.
Essential for locations at 63°N where day length varies dramatically throughout the year.
"""

import os
from datetime import datetime, timedelta
from typing import Tuple
from astral import LocationInfo
from astral.sun import sun
import pytz
import logger


class DaylightManager:
    """Manages daylight-based capture scheduling."""
    
    def __init__(self, config):
        """
        Initialize daylight manager.
        
        Args:
            config: ConfigParser object with validated configuration
        """
        self.config = config
        
        # Load location configuration
        self.latitude = config.getfloat('location', 'latitude')
        self.longitude = config.getfloat('location', 'longitude')
        self.timezone_name = config.get('location', 'timezone')
        self.daylight_offset_minutes = config.getint('location', 'daylight_offset_minutes')
        
        # Setup timezone
        self.timezone = pytz.timezone(self.timezone_name)
        
        # Create location info for astral
        self.location = LocationInfo(
            name="BirdCamera",
            region="",
            timezone=self.timezone_name,
            latitude=self.latitude,
            longitude=self.longitude
        )
        
        # Cache for today's sun times
        self._cached_date = None
        self._cached_sunrise = None
        self._cached_sunset = None
        
        # Logger
        self.logger = logger.get_motion_logger()
        
        # Log initial setup
        self.logger.info(f"Daylight manager initialized for {self.latitude:.4f}°N, {self.longitude:.4f}°E")
        self.logger.info(f"Timezone: {self.timezone_name}, Offset: ±{self.daylight_offset_minutes} minutes")
        
        # Calculate and log today's times
        sunrise, sunset = self.get_todays_sun_times()
        self.logger.info(f"Today's sunrise: {sunrise.strftime('%H:%M:%S')}, sunset: {sunset.strftime('%H:%M:%S')}")
    
    def get_todays_sun_times(self) -> Tuple[datetime, datetime]:
        """
        Get today's sunrise and sunset times with offset applied.
        Results are cached for the current date.
        
        Returns:
            Tuple of (sunrise, sunset) as datetime objects
        """
        today = datetime.now(self.timezone).date()
        
        # Check cache
        if self._cached_date == today:
            return self._cached_sunrise, self._cached_sunset
        
        # Calculate sun times for today
        s = sun(self.location.observer, date=today, tzinfo=self.timezone)
        
        sunrise = s['sunrise']
        sunset = s['sunset']
        
        # Apply offset (extend capture window)
        offset_delta = timedelta(minutes=self.daylight_offset_minutes)
        sunrise_with_offset = sunrise - offset_delta
        sunset_with_offset = sunset + offset_delta
        
        # Update cache
        self._cached_date = today
        self._cached_sunrise = sunrise_with_offset
        self._cached_sunset = sunset_with_offset
        
        self.logger.debug(
            f"Sun times calculated: "
            f"sunrise {sunrise.strftime('%H:%M')} → {sunrise_with_offset.strftime('%H:%M')}, "
            f"sunset {sunset.strftime('%H:%M')} → {sunset_with_offset.strftime('%H:%M')}"
        )
        
        return sunrise_with_offset, sunset_with_offset
    
    def is_capture_enabled(self) -> bool:
        """
        Check if image capture should be enabled based on current time.
        
        Returns:
            True if current time is between sunrise and sunset (with offset), False otherwise
        """
        now = datetime.now(self.timezone)
        sunrise, sunset = self.get_todays_sun_times()
        
        is_enabled = sunrise <= now <= sunset
        
        if not is_enabled:
            self.logger.debug(
                f"Capture disabled (nighttime): "
                f"current {now.strftime('%H:%M:%S')}, "
                f"daylight {sunrise.strftime('%H:%M:%S')} - {sunset.strftime('%H:%M:%S')}"
            )
        
        return is_enabled
    
    def get_next_transition_time(self) -> Tuple[str, datetime]:
        """
        Get the next sunrise or sunset transition time.
        
        Returns:
            Tuple of (transition_type, transition_time)
            where transition_type is 'sunrise' or 'sunset'
        """
        now = datetime.now(self.timezone)
        sunrise, sunset = self.get_todays_sun_times()
        
        if now < sunrise:
            # Before sunrise today
            return ('sunrise', sunrise)
        elif now < sunset:
            # Between sunrise and sunset (daytime)
            return ('sunset', sunset)
        else:
            # After sunset today, return tomorrow's sunrise
            tomorrow = (now + timedelta(days=1)).date()
            s = sun(self.location.observer, date=tomorrow, tzinfo=self.timezone)
            tomorrow_sunrise = s['sunrise'] - timedelta(minutes=self.daylight_offset_minutes)
            return ('sunrise', tomorrow_sunrise)
    
    def get_daylight_duration(self) -> timedelta:
        """
        Get the duration of daylight hours today (including offset).
        
        Returns:
            timedelta representing hours of daylight
        """
        sunrise, sunset = self.get_todays_sun_times()
        return sunset - sunrise
    
    def get_status_summary(self) -> str:
        """
        Get a human-readable status summary.
        
        Returns:
            String with current daylight status
        """
        now = datetime.now(self.timezone)
        sunrise, sunset = self.get_todays_sun_times()
        duration = self.get_daylight_duration()
        is_enabled = self.is_capture_enabled()
        
        status = f"Daylight Status at {now.strftime('%Y-%m-%d %H:%M:%S')}\n"
        status += f"  Location: {self.latitude:.4f}°N, {self.longitude:.4f}°E\n"
        status += f"  Sunrise: {sunrise.strftime('%H:%M:%S')}\n"
        status += f"  Sunset:  {sunset.strftime('%H:%M:%S')}\n"
        status += f"  Duration: {duration.total_seconds() / 3600:.1f} hours\n"
        status += f"  Capture: {'ENABLED' if is_enabled else 'DISABLED (nighttime)'}\n"
        
        transition_type, transition_time = self.get_next_transition_time()
        time_until = transition_time - now
        status += f"  Next {transition_type}: {transition_time.strftime('%H:%M:%S')} "
        status += f"(in {time_until.total_seconds() / 3600:.1f} hours)"
        
        return status


if __name__ == '__main__':
    # Test daylight manager
    import configparser
    import sys
    
    config_path = 'config.ini'
    if not os.path.exists(config_path):
        print(f"Configuration file not found: {config_path}")
        sys.exit(1)
    
    config = configparser.ConfigParser()
    config.read(config_path)
    
    # Initialize logger
    import logger as log_module
    log_module.initialize_logger('logs', 'INFO')
    
    manager = DaylightManager(config)
    
    print("=" * 60)
    print(manager.get_status_summary())
    print("=" * 60)
