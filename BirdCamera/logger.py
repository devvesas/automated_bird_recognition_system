"""
Logger utility for BirdCamera application.
Creates separate daily rotating log files for motion detection and upload operations.
"""

import logging
import os
from datetime import datetime
from typing import Optional


class DailyLogger:
    """Logger with daily rotating log files."""
    
    def __init__(self, log_dir: str, log_level: str = 'INFO'):
        """
        Initialize the logger.
        
        Args:
            log_dir: Directory where log files will be stored
            log_level: Logging level (DEBUG, INFO, WARNING, ERROR)
        """
        self.log_dir = log_dir
        self.log_level = getattr(logging, log_level.upper(), logging.INFO)
        
        # Ensure log directory exists
        os.makedirs(self.log_dir, exist_ok=True)
        
        # Create separate loggers for motion and upload
        self.motion_logger = self._create_logger('motion')
        self.upload_logger = self._create_logger('upload')
    
    def _create_logger(self, name: str) -> logging.Logger:
        """
        Create a logger with daily rotating file handler.
        
        Args:
            name: Logger name (motion or upload)
            
        Returns:
            Configured logger instance
        """
        logger = logging.getLogger(name)
        logger.setLevel(self.log_level)
        logger.handlers.clear()  # Clear existing handlers
        
        # Create file handler with daily filename
        log_filename = self._get_log_filename(name)
        file_handler = logging.FileHandler(log_filename, encoding='utf-8')
        file_handler.setLevel(self.log_level)
        
        # Create formatter
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        file_handler.setFormatter(formatter)
        
        # Add handler to logger
        logger.addHandler(file_handler)
        
        # Also add console handler for immediate feedback
        console_handler = logging.StreamHandler()
        console_handler.setLevel(self.log_level)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
        
        return logger
    
    def _get_log_filename(self, name: str) -> str:
        """
        Get the log filename for today's date.
        
        Args:
            name: Logger name (motion or upload)
            
        Returns:
            Full path to log file
        """
        today = datetime.now().strftime('%Y_%m_%d')
        filename = f"{name}_{today}.txt"
        return os.path.join(self.log_dir, filename)
    
    def get_motion_logger(self) -> logging.Logger:
        """Get the motion detection logger."""
        # Check if we need to rotate to a new file
        expected_filename = self._get_log_filename('motion')
        current_handler = self.motion_logger.handlers[0]
        
        if hasattr(current_handler, 'baseFilename') and current_handler.baseFilename != expected_filename:
            # Day has changed, create new logger
            self.motion_logger = self._create_logger('motion')
        
        return self.motion_logger
    
    def get_upload_logger(self) -> logging.Logger:
        """Get the upload operations logger."""
        # Check if we need to rotate to a new file
        expected_filename = self._get_log_filename('upload')
        current_handler = self.upload_logger.handlers[0]
        
        if hasattr(current_handler, 'baseFilename') and current_handler.baseFilename != expected_filename:
            # Day has changed, create new logger
            self.upload_logger = self._create_logger('upload')
        
        return self.upload_logger


# Global logger instance
_logger_instance: Optional[DailyLogger] = None


def initialize_logger(log_dir: str, log_level: str = 'INFO') -> DailyLogger:
    """
    Initialize the global logger instance.
    
    Args:
        log_dir: Directory where log files will be stored
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR)
        
    Returns:
        Logger instance
    """
    global _logger_instance
    _logger_instance = DailyLogger(log_dir, log_level)
    return _logger_instance


def get_motion_logger() -> logging.Logger:
    """
    Get the motion detection logger.
    
    Returns:
        Logger instance for motion detection
        
    Raises:
        RuntimeError: If logger not initialized
    """
    if _logger_instance is None:
        raise RuntimeError("Logger not initialized. Call initialize_logger() first.")
    return _logger_instance.get_motion_logger()


def get_upload_logger() -> logging.Logger:
    """
    Get the upload operations logger.
    
    Returns:
        Logger instance for upload operations
        
    Raises:
        RuntimeError: If logger not initialized
    """
    if _logger_instance is None:
        raise RuntimeError("Logger not initialized. Call initialize_logger() first.")
    return _logger_instance.get_upload_logger()
