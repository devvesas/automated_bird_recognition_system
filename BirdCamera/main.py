"""
BirdCamera - Motion Detection Camera for Raspberry Pi
Monitors webcam feed and captures images when motion is detected at bird feeding station.
"""

import cv2
import numpy as np
import os
import sys
import signal
import threading
import time
from datetime import datetime
from typing import Optional

import config_validator
import logger
from disk_monitor import DiskMonitor
from upload_service import UploadService
from daylight_manager import DaylightManager


class BirdCamera:
    """Main application for motion-detection bird camera."""
    
    def __init__(self, config_path: str = 'config.ini'):
        """
        Initialize BirdCamera application.
        
        Args:
            config_path: Path to configuration file
        """
        # Validate and load configuration
        print("Loading configuration...")
        self.config = config_validator.validate_config(config_path)
        
        # Initialize logger
        log_dir = 'logs'
        log_level = self.config.get('logging', 'log_level')
        logger.initialize_logger(log_dir, log_level)
        self.motion_logger = logger.get_motion_logger()
        
        self.motion_logger.info("=" * 60)
        self.motion_logger.info("BirdCamera starting...")
        self.motion_logger.info("=" * 60)
        
        # Load configuration values
        self.device_id = self.config.get('device', 'device_id')
        self.resolution_width = self.config.getint('camera', 'resolution_width')
        self.resolution_height = self.config.getint('camera', 'resolution_height')
        self.fps = self.config.getint('camera', 'fps')
        self.init_max_attempts = self.config.getint('camera', 'init_max_attempts')
        self.init_retry_delay = self.config.getint('camera', 'init_retry_delay_seconds')
        self.jpeg_quality = self.config.getint('camera', 'jpeg_quality')
        
        self.sensitivity_threshold = self.config.getint('motion', 'sensitivity_threshold')
        self.capture_mode = self.config.get('motion', 'capture_mode').lower()
        self.capture_delay = self.config.getfloat('motion', 'capture_delay_seconds')
        self.motion_stopped_threshold = self.config.getfloat('motion', 'motion_stopped_threshold')
        self.motion_stopped_timeout = self.config.getfloat('motion', 'motion_stopped_timeout')
        self.motion_stopped_min_duration = self.config.getfloat('motion', 'motion_stopped_min_duration')
        self.cooldown_seconds = self.config.getint('motion', 'cooldown_seconds')
        
        self.image_dir = 'captured_images'
        os.makedirs(self.image_dir, exist_ok=True)
        
        # State
        self.camera: Optional[cv2.VideoCapture] = None
        self.background_subtractor = None
        self.last_capture_time: Optional[datetime] = None
        self.running = False
        
        # Threading
        self.stop_event = threading.Event()
        
        # Initialize camera
        self._initialize_camera()
        
        # Initialize background subtractor
        self.background_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=500,
            varThreshold=16,
            detectShadows=True
        )
        
        # Initialize services
        self.upload_service = UploadService(self.config, self.stop_event)
        self.disk_monitor = DiskMonitor(self.config, self.stop_event)
        self.daylight_manager = DaylightManager(self.config)
        
        # Log daylight status
        self.motion_logger.info(self.daylight_manager.get_status_summary())
        
        # Setup signal handlers for graceful shutdown
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
        
        self.motion_logger.info("BirdCamera initialized successfully")
    
    def _initialize_camera(self):
        """Initialize camera with retry logic."""
        self.motion_logger.info("Initializing camera...")
        
        for attempt in range(1, self.init_max_attempts + 1):
            try:
                self.motion_logger.info(f"Camera initialization attempt {attempt}/{self.init_max_attempts}")
                
                # Try to open camera (0 is default camera index)
                self.camera = cv2.VideoCapture(0)
                
                if not self.camera.isOpened():
                    raise Exception("Camera failed to open")
                
                # Set camera properties
                self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, self.resolution_width)
                self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, self.resolution_height)
                self.camera.set(cv2.CAP_PROP_FPS, self.fps)
                
                # Test read
                ret, frame = self.camera.read()
                if not ret or frame is None:
                    raise Exception("Failed to read test frame from camera")
                
                self.motion_logger.info(
                    f"Camera initialized successfully: {self.resolution_width}x{self.resolution_height} @ {self.fps}fps"
                )
                return
                
            except Exception as e:
                self.motion_logger.warning(f"Camera initialization attempt {attempt} failed: {e}")
                
                if self.camera is not None:
                    self.camera.release()
                    self.camera = None
                
                if attempt < self.init_max_attempts:
                    self.motion_logger.info(f"Retrying in {self.init_retry_delay} seconds...")
                    time.sleep(self.init_retry_delay)
                else:
                    self.motion_logger.error(
                        f"Failed to initialize camera after {self.init_max_attempts} attempts"
                    )
                    sys.exit(1)
    
    def _signal_handler(self, signum, frame):
        """Handle shutdown signals."""
        signal_name = 'SIGINT' if signum == signal.SIGINT else 'SIGTERM'
        self.motion_logger.info(f"Received {signal_name}, shutting down gracefully...")
        self.stop()
    
    def detect_motion(self, frame):
        """
        Detect motion in frame with blob size filtering.
        
        Args:
            frame: Video frame from camera
            
        Returns:
            Tuple of (motion_detected: bool, motion_level: int)
            motion_level is the total motion pixels for motion_stopped mode
        """
        # Apply background subtraction
        fg_mask = self.background_subtractor.apply(frame)
        
        # Remove shadows (value 127 in MOG2)
        _, fg_mask = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)
        
        # Apply morphological operations to reduce noise
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)
        
        # Count total motion pixels
        motion_pixels = cv2.countNonZero(fg_mask)
        
        # First check if total motion pixels exceed threshold
        if motion_pixels <= self.sensitivity_threshold:
            self.motion_logger.debug(f"Motion pixels ({motion_pixels}) below threshold")
            return False, motion_pixels
        
        # Find contours to analyze individual blobs
        contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Get blob size filtering parameters
        min_area = self.config.getint('motion', 'min_motion_area')
        max_area = self.config.getint('motion', 'max_motion_area')
        
        # Check if any contour is within the bird-size range
        for contour in contours:
            area = cv2.contourArea(contour)
            if min_area <= area <= max_area:
                # Found a bird-sized blob
                self.motion_logger.debug(f"Bird-sized motion detected: {area} pixels (total: {motion_pixels})")
                return True, motion_pixels
        
        # Log rejection reason
        if contours:
            max_contour_area = max(cv2.contourArea(c) for c in contours)
            if max_contour_area < min_area:
                self.motion_logger.debug(f"All blobs too small (max: {max_contour_area} < {min_area}) - likely noise")
            else:
                self.motion_logger.debug(f"All blobs too large (max: {max_contour_area} > {max_area}) - likely lighting change")
        
        return False, motion_pixels
    
    def wait_for_motion_stopped(self, initial_motion_level: int) -> Optional[np.ndarray]:
        """
        Wait for motion to stop/reduce, indicating bird has landed.
        
        Args:
            initial_motion_level: The motion level when initially detected
            
        Returns:
            Frame to capture if motion stopped, None if timeout
        """
        threshold_motion = initial_motion_level * self.motion_stopped_threshold
        start_time = time.time()
        still_start_time = None
        
        self.motion_logger.debug(
            f"Waiting for motion to drop below {threshold_motion:.0f} pixels "
            f"(initial: {initial_motion_level}, threshold: {self.motion_stopped_threshold*100:.0f}%)"
        )
        
        while True:
            elapsed = time.time() - start_time
            
            # Timeout check
            if elapsed > self.motion_stopped_timeout:
                self.motion_logger.debug(f"Motion stopped timeout ({self.motion_stopped_timeout}s) - capturing anyway")
                # Return current frame
                ret, frame = self.camera.read()
                return frame if ret else None
            
            # Read frame and check motion
            ret, frame = self.camera.read()
            if not ret or frame is None:
                self.motion_logger.error("Failed to read frame while waiting for motion to stop")
                return None
            
            motion_detected, motion_level = self.detect_motion(frame)
            
            # Check if motion has reduced enough
            if motion_level <= threshold_motion:
                # Motion is low - start tracking still duration
                if still_start_time is None:
                    still_start_time = time.time()
                    self.motion_logger.debug(f"Motion reduced to {motion_level} pixels - bird may be landing")
                
                # Check if bird has been still long enough
                still_duration = time.time() - still_start_time
                if still_duration >= self.motion_stopped_min_duration:
                    self.motion_logger.debug(
                        f"Bird landed! Still for {still_duration:.2f}s (motion: {motion_level} pixels)"
                    )
                    return frame
            else:
                # Motion increased again - reset still timer
                if still_start_time is not None:
                    self.motion_logger.debug(f"Motion increased to {motion_level} pixels - still moving")
                still_start_time = None
            
            # Small delay to avoid CPU overload
            time.sleep(0.01)
    
    def capture_image(self, frame) -> Optional[str]:
        """
        Capture and save image.
        
        Args:
            frame: Video frame to save
            
        Returns:
            Path to saved image, or None if failed
        """
        try:
            # Generate filename with device_id and timestamp
            timestamp = datetime.now()
            filename = f"{self.device_id}_{timestamp.strftime('%Y%m%d_%H%M%S')}.jpg"
            filepath = os.path.join(self.image_dir, filename)
            
            # Save image with configured quality
            encode_params = [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality]
            success = cv2.imwrite(filepath, frame, encode_params)
            
            if success:
                self.motion_logger.info(f"Image captured: {filename}")
                return filepath, timestamp
            else:
                self.motion_logger.error(f"Failed to save image: {filename}")
                return None, None
                
        except Exception as e:
            self.motion_logger.error(f"Error capturing image: {e}")
            return None, None
    
    def run(self):
        """Main application loop."""
        self.running = True
        self.motion_logger.info("Starting motion detection loop...")
        self.motion_logger.info(f"Sensitivity threshold: {self.sensitivity_threshold}")
        self.motion_logger.info(f"Capture mode: {self.capture_mode}")
        if self.capture_mode == 'delayed':
            self.motion_logger.info(f"Capture delay: {self.capture_delay} seconds")
        else:
            self.motion_logger.info(f"Motion stopped threshold: {self.motion_stopped_threshold*100:.0f}%")
            self.motion_logger.info(f"Motion stopped timeout: {self.motion_stopped_timeout} seconds")
            self.motion_logger.info(f"Motion stopped min duration: {self.motion_stopped_min_duration} seconds")
        self.motion_logger.info(f"Cooldown period: {self.cooldown_seconds} seconds")
        
        frame_count = 0
        last_daylight_check = None
        daylight_status_logged = False
        
        try:
            while self.running and not self.stop_event.is_set():
                # Check daylight status (check once per minute to avoid excessive calculations)
                now = datetime.now()
                if last_daylight_check is None or (now - last_daylight_check).total_seconds() >= 60:
                    is_daylight = self.daylight_manager.is_capture_enabled()
                    last_daylight_check = now
                    
                    # Log status change
                    if is_daylight and not daylight_status_logged:
                        sunrise, sunset = self.daylight_manager.get_todays_sun_times()
                        self.motion_logger.info(
                            f"Daylight period active - capturing enabled until {sunset.strftime('%H:%M:%S')}"
                        )
                        daylight_status_logged = True
                    elif not is_daylight:
                        if daylight_status_logged:
                            transition_type, transition_time = self.daylight_manager.get_next_transition_time()
                            self.motion_logger.info(
                                f"Nighttime - capturing disabled until {transition_time.strftime('%H:%M:%S')}"
                            )
                            daylight_status_logged = False
                        
                        # Skip motion detection during nighttime
                        time.sleep(60)  # Check again in 1 minute
                        continue
                
                # Read frame from camera
                ret, frame = self.camera.read()
                
                if not ret or frame is None:
                    self.motion_logger.error("Failed to read frame from camera")
                    time.sleep(1)
                    continue
                
                frame_count += 1
                
                # Check for motion
                motion_detected, motion_level = self.detect_motion(frame)
                
                if motion_detected:
                    # Check cooldown period
                    if self.last_capture_time is None or \
                       (now - self.last_capture_time).total_seconds() >= self.cooldown_seconds:
                        
                        self.motion_logger.info(f"Motion detected! (level: {motion_level} pixels)")
                        
                        # Determine frame to capture based on mode
                        capture_frame = None
                        
                        if self.capture_mode == 'delayed':
                            # Fixed delay mode
                            if self.capture_delay > 0:
                                self.motion_logger.debug(f"Waiting {self.capture_delay}s for bird to land...")
                                time.sleep(self.capture_delay)
                                
                                # Read fresh frame after delay
                                ret, frame = self.camera.read()
                                if ret and frame is not None:
                                    capture_frame = frame
                                else:
                                    self.motion_logger.error("Failed to read frame after delay")
                            else:
                                capture_frame = frame
                        
                        elif self.capture_mode == 'motion_stopped':
                            # Wait for motion to stop (bird has landed)
                            capture_frame = self.wait_for_motion_stopped(motion_level)
                            if capture_frame is None:
                                self.motion_logger.error("Failed to get frame after motion stopped")
                        
                        # Capture image if we have a valid frame
                        if capture_frame is not None:
                            image_path, capture_time = self.capture_image(capture_frame)
                            
                            if image_path and capture_time:
                                # Process upload
                                self.upload_service.process_image(image_path, capture_time)
                                self.last_capture_time = now
                    else:
                        # Still in cooldown
                        time_remaining = self.cooldown_seconds - (now - self.last_capture_time).total_seconds()
                        self.motion_logger.debug(f"Cooldown active: {time_remaining:.1f}s remaining")
                
                # Small delay to avoid CPU overload
                time.sleep(0.01)
                
        except Exception as e:
            self.motion_logger.error(f"Error in main loop: {e}")
            raise
        finally:
            self.cleanup()
    
    def stop(self):
        """Stop the application."""
        self.running = False
        self.stop_event.set()
    
    def cleanup(self):
        """Cleanup resources."""
        self.motion_logger.info("Cleaning up resources...")
        
        # Stop services
        if hasattr(self, 'upload_service'):
            self.upload_service.stop()
        
        if hasattr(self, 'disk_monitor'):
            self.disk_monitor.stop()
        
        # Release camera
        if self.camera is not None:
            self.camera.release()
            self.motion_logger.info("Camera released")
        
        self.motion_logger.info("=" * 60)
        self.motion_logger.info("BirdCamera stopped")
        self.motion_logger.info("=" * 60)


def main():
    """Main entry point."""
    # Check for config file argument
    config_path = sys.argv[1] if len(sys.argv) > 1 else 'config.ini'
    
    # Check if config file exists
    if not os.path.exists(config_path):
        print(f"Configuration file not found: {config_path}")
        print("Please copy config.template.ini to config.ini and configure it.")
        sys.exit(1)
    
    try:
        # Create and run application
        app = BirdCamera(config_path)
        app.run()
    except KeyboardInterrupt:
        print("\nInterrupted by user")
    except Exception as e:
        print(f"Fatal error: {e}")
        sys.exit(1)


if __name__ == '__main__':
    main()
