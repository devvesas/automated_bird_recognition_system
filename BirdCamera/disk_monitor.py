"""
Disk monitor for BirdCamera application.
Monitors disk usage and sends email notifications when threshold is exceeded.
"""

import psutil
import threading
import time
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from datetime import datetime
from typing import Optional
import logger


class DiskMonitor:
    """Monitors disk usage and sends notifications."""
    
    def __init__(self, config, stop_event: threading.Event):
        """
        Initialize disk monitor.
        
        Args:
            config: ConfigParser object with validated configuration
            stop_event: Threading event to signal shutdown
        """
        self.config = config
        self.stop_event = stop_event
        
        # Load configuration
        self.usage_threshold = config.getint('disk', 'usage_threshold_percent')
        self.check_interval_minutes = config.getint('disk', 'check_interval_minutes')
        self.notification_interval_minutes = config.getint('disk', 'notification_interval_minutes')
        
        # SMTP settings
        self.smtp_server = config.get('notifications', 'smtp_server')
        self.smtp_port = config.getint('notifications', 'smtp_port')
        self.smtp_user = config.get('notifications', 'smtp_user')
        self.smtp_password = config.get('notifications', 'smtp_password')
        self.recipient_emails = [e.strip() for e in config.get('notifications', 'recipient_emails').split(',')]
        
        # State tracking
        self.last_notification_time: Optional[datetime] = None
        self.threshold_exceeded = False
        
        # Email rate limiting to avoid Gmail blocking
        self.last_email_time: Optional[datetime] = None
        self.email_send_delay_seconds = 2  # Delay between emails
        self.max_email_retries = 3  # Limit email send retries
        
        # Logger
        self.logger = logger.get_upload_logger()
        
        # Start monitoring thread
        self.monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self.monitor_thread.start()
        self.logger.info("Disk monitor started")
    
    def _monitor_loop(self):
        """Main monitoring loop."""
        while not self.stop_event.is_set():
            try:
                self._check_disk_usage()
            except Exception as e:
                self.logger.error(f"Error in disk monitoring: {e}")
            
            # Wait for check interval or until stop event
            self.stop_event.wait(self.check_interval_minutes * 60)
    
    def _check_disk_usage(self):
        """Check disk usage and send notification if threshold exceeded."""
        try:
            # Get disk usage for the root partition
            disk_usage = psutil.disk_usage('/')
            usage_percent = disk_usage.percent
            
            self.logger.debug(f"Disk usage: {usage_percent}%")
            
            if usage_percent >= self.usage_threshold:
                if not self.threshold_exceeded:
                    # First time exceeding threshold
                    self.threshold_exceeded = True
                    self._send_notification(usage_percent, disk_usage)
                    self.last_notification_time = datetime.now()
                else:
                    # Check if it's time to send another notification
                    if self.last_notification_time:
                        time_since_last = (datetime.now() - self.last_notification_time).total_seconds() / 60
                        if time_since_last >= self.notification_interval_minutes:
                            self._send_notification(usage_percent, disk_usage)
                            self.last_notification_time = datetime.now()
            else:
                # Threshold not exceeded, reset state
                if self.threshold_exceeded:
                    self.logger.info(f"Disk usage back to normal: {usage_percent}%")
                    self.threshold_exceeded = False
                    self.last_notification_time = None
                    
        except Exception as e:
            self.logger.error(f"Failed to check disk usage: {e}")
    
    def _send_notification(self, usage_percent: float, disk_usage):
        """
        Send email notification about disk usage.
        
        Args:
            usage_percent: Current disk usage percentage
            disk_usage: psutil disk usage object
        """
        try:
            # Format disk space values
            total_gb = disk_usage.total / (1024**3)
            used_gb = disk_usage.used / (1024**3)
            free_gb = disk_usage.free / (1024**3)
            
            # Compose email
            subject = f"BirdCamera Alert: Disk Usage at {usage_percent:.1f}%"
            
            body = f"""BirdCamera Disk Usage Alert

Current disk usage has exceeded the configured threshold.

Disk Usage: {usage_percent:.1f}%
Threshold: {self.usage_threshold}%

Disk Space Details:
  Total: {total_gb:.2f} GB
  Used: {used_gb:.2f} GB
  Free: {free_gb:.2f} GB

Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

Action Required:
Please free up disk space to ensure continued operation of the BirdCamera system.
Consider removing old captured images or increasing storage capacity.

This notification will be sent every {self.notification_interval_minutes} minutes 
until disk usage falls below {self.usage_threshold}%.
"""
            
            self._send_email(subject, body)
            self.logger.warning(f"Disk usage notification sent: {usage_percent:.1f}%")
            
        except Exception as e:
            self.logger.error(f"Failed to send disk usage notification: {e}")
    
    def _send_email(self, subject: str, body: str):
        """
        Send email notification with rate limiting to avoid Gmail blocking.
        
        Args:
            subject: Email subject
            body: Email body text
        """
        # Check if notifications are enabled
        if not self.config.getboolean('notifications', 'notifications_enabled', fallback=True):
            self.logger.debug("Email notifications disabled - skipping notification")
            return
        
        # Enforce delay between emails (Gmail best practice)
        if self.last_email_time is not None:
            time_since_last = (datetime.now() - self.last_email_time).total_seconds()
            if time_since_last < self.email_send_delay_seconds:
                delay_needed = self.email_send_delay_seconds - time_since_last
                self.logger.debug(f"Rate limiting: waiting {delay_needed:.1f}s before sending email")
                time.sleep(delay_needed)
        
        # Attempt to send email with limited retries
        for attempt in range(1, self.max_email_retries + 1):
            try:
                # Create message
                msg = MIMEMultipart()
                msg['From'] = self.smtp_user
                msg['To'] = ', '.join(self.recipient_emails)
                msg['Subject'] = subject
                
                msg.attach(MIMEText(body, 'plain'))
                
                # Send email
                with smtplib.SMTP(self.smtp_server, self.smtp_port, timeout=30) as server:
                    server.starttls()
                    server.login(self.smtp_user, self.smtp_password)
                    server.send_message(msg)
                
                # Success - update tracking
                self.last_email_time = datetime.now()
                self.logger.info(f"Email notification sent to {len(self.recipient_emails)} recipient(s)")
                return
                
            except Exception as e:
                self.logger.error(f"Failed to send email (attempt {attempt}/{self.max_email_retries}): {e}")
                
                if attempt < self.max_email_retries:
                    # Wait before retry (exponential backoff)
                    retry_delay = 2 ** attempt  # 2s, 4s, 8s
                    self.logger.info(f"Retrying in {retry_delay} seconds...")
                    time.sleep(retry_delay)
                else:
                    # Max retries reached
                    self.logger.error(f"Email send failed after {self.max_email_retries} attempts")
                    raise
    
    def stop(self):
        """Stop the disk monitor."""
        self.logger.info("Stopping disk monitor")
        self.stop_event.set()
        if self.monitor_thread.is_alive():
            self.monitor_thread.join(timeout=5)


if __name__ == '__main__':
    # Simple test
    import configparser
    
    config = configparser.ConfigParser()
    config.read('config.ini')
    
    stop_event = threading.Event()
    monitor = DiskMonitor(config, stop_event)
    
    try:
        print("Disk monitor running. Press Ctrl+C to stop.")
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nStopping...")
        monitor.stop()
