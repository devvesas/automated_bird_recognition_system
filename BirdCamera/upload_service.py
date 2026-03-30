"""
Upload service for BirdCamera application.
Handles uploading images to Azure Blob Storage with queue management and retry logic.
"""

import json
import os
import threading
import time
import smtplib
from datetime import datetime
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from typing import Dict, List, Optional
from azure.storage.blob import BlobServiceClient, BlobClient
import logger


class UploadService:
    """Manages image uploads to Azure Blob Storage."""
    
    def __init__(self, config, stop_event: threading.Event):
        """
        Initialize upload service.
        
        Args:
            config: ConfigParser object with validated configuration
            stop_event: Threading event to signal shutdown
        """
        self.config = config
        self.stop_event = stop_event
        
        # Load configuration
        self.storage_mode = config.get('storage', 'image_store_mode').lower()
        self.retry_check_interval = config.getint('upload', 'retry_check_interval_minutes')
        self.retry_attempts_threshold = config.getint('upload', 'retry_attempts_threshold')
        
        # Azure Blob Storage settings (if applicable)
        self.blob_service_client: Optional[BlobServiceClient] = None
        self.container_name: Optional[str] = None
        
        if self.storage_mode in ['blob', 'local_and_blob']:
            connection_string = config.get('storage', 'azure_connection_string')
            self.container_name = config.get('storage', 'azure_container_name')
            self.blob_service_client = BlobServiceClient.from_connection_string(connection_string)
        
        # SMTP settings for notifications
        self.smtp_server = config.get('notifications', 'smtp_server')
        self.smtp_port = config.getint('notifications', 'smtp_port')
        self.smtp_user = config.get('notifications', 'smtp_user')
        self.smtp_password = config.get('notifications', 'smtp_password')
        self.recipient_emails = [e.strip() for e in config.get('notifications', 'recipient_emails').split(',')]
        self.failure_threshold = config.getint('notifications', 'failure_threshold')
        
        # Queue management
        self.queue_file = 'upload_queue/queue.json'
        self.queue_lock = threading.Lock()
        self._ensure_queue_file()
        
        # Consecutive failure tracking for notifications
        self.consecutive_failures = 0
        
        # Email rate limiting to avoid Gmail blocking
        self.last_email_time: Optional[datetime] = None
        self.email_send_delay_seconds = 2  # Delay between emails
        self.max_email_retries = 3  # Limit email send retries
        self.last_notification_content = None  # Track duplicate notifications
        
        # Logger
        self.logger = logger.get_upload_logger()
        
        # Start retry thread if using blob storage
        if self.storage_mode in ['blob', 'local_and_blob']:
            self.retry_thread = threading.Thread(target=self._retry_loop, daemon=True)
            self.retry_thread.start()
            self.logger.info(f"Upload service started in '{self.storage_mode}' mode")
        else:
            self.logger.info(f"Upload service started in 'local' mode (no uploads)")
    
    def _ensure_queue_file(self):
        """Ensure queue file exists."""
        os.makedirs(os.path.dirname(self.queue_file), exist_ok=True)
        if not os.path.exists(self.queue_file):
            with open(self.queue_file, 'w') as f:
                json.dump([], f)
    
    def process_image(self, image_path: str, capture_time: datetime):
        """
        Process an image based on storage mode.
        
        Args:
            image_path: Path to the captured image
            capture_time: Timestamp when image was captured
        """
        if self.storage_mode == 'local':
            # Local mode: image already saved, nothing to do
            self.logger.info(f"Image saved locally: {os.path.basename(image_path)}")
            return
        
        # For blob and local_and_blob modes, attempt upload
        self._upload_to_blob(image_path, capture_time)
    
    def _upload_to_blob(self, image_path: str, capture_time: datetime, is_retry: bool = False):
        """
        Upload image to Azure Blob Storage in date-based folder.
        
        Args:
            image_path: Path to the image file
            capture_time: Timestamp when image was captured
            is_retry: Whether this is a retry attempt
        """
        try:
            filename = os.path.basename(image_path)
            
            # Create date-based folder path: YYYY-MM-DD/filename.jpg
            date_folder = capture_time.strftime('%Y-%m-%d')
            blob_name = f"{date_folder}/{filename}"
            
            blob_client = self.blob_service_client.get_blob_client(
                container=self.container_name,
                blob=blob_name
            )
            
            # Upload image
            with open(image_path, 'rb') as data:
                metadata = {
                    'CaptureTime': capture_time.isoformat(),
                    'Status': 'New'
                }
                blob_client.upload_blob(data, metadata=metadata, overwrite=True)
            
            self.logger.info(f"Uploaded to blob storage: {blob_name}")
            
            # Reset consecutive failures on success
            self.consecutive_failures = 0
            
            # Remove from queue if this was a retry
            if is_retry:
                self._remove_from_queue(image_path)
            
            # Delete local file if in 'blob' mode (not local_and_blob)
            if self.storage_mode == 'blob':
                try:
                    os.remove(image_path)
                    self.logger.debug(f"Deleted local file after successful upload: {blob_name}")
                except Exception as e:
                    self.logger.warning(f"Failed to delete local file {blob_name}: {e}")
            
        except Exception as e:
            self.logger.error(f"Failed to upload {os.path.basename(image_path)} to blob storage: {e}")
            
            # Add to retry queue if not already there
            if not is_retry:
                self._add_to_queue(image_path, capture_time)
            else:
                # Update retry count
                self._increment_retry_count(image_path)
            
            # Track consecutive failures
            self.consecutive_failures += 1
            
            # Send notification if threshold exceeded
            if self.consecutive_failures >= self.failure_threshold:
                self._send_failure_notification()
    
    def _add_to_queue(self, image_path: str, capture_time: datetime):
        """
        Add image to retry queue.
        
        Args:
            image_path: Path to the image file
            capture_time: Timestamp when image was captured
        """
        with self.queue_lock:
            try:
                # Load existing queue
                with open(self.queue_file, 'r') as f:
                    queue = json.load(f)
                
                # Check if already in queue
                if any(item['path'] == image_path for item in queue):
                    return
                
                # Add new item
                queue.append({
                    'path': image_path,
                    'capture_time': capture_time.isoformat(),
                    'attempts': 0,
                    'last_attempt': datetime.now().isoformat()
                })
                
                # Save queue
                with open(self.queue_file, 'w') as f:
                    json.dump(queue, f, indent=2)
                
                self.logger.info(f"Added to retry queue: {os.path.basename(image_path)}")
                
            except Exception as e:
                self.logger.error(f"Failed to add to queue: {e}")
    
    def _remove_from_queue(self, image_path: str):
        """
        Remove image from retry queue.
        
        Args:
            image_path: Path to the image file
        """
        with self.queue_lock:
            try:
                # Load existing queue
                with open(self.queue_file, 'r') as f:
                    queue = json.load(f)
                
                # Remove item
                queue = [item for item in queue if item['path'] != image_path]
                
                # Save queue
                with open(self.queue_file, 'w') as f:
                    json.dump(queue, f, indent=2)
                
                self.logger.info(f"Removed from retry queue: {os.path.basename(image_path)}")
                
            except Exception as e:
                self.logger.error(f"Failed to remove from queue: {e}")
    
    def _increment_retry_count(self, image_path: str):
        """
        Increment retry count for an image in the queue.
        
        Args:
            image_path: Path to the image file
        """
        with self.queue_lock:
            try:
                # Load existing queue
                with open(self.queue_file, 'r') as f:
                    queue = json.load(f)
                
                # Update retry count
                for item in queue:
                    if item['path'] == image_path:
                        item['attempts'] += 1
                        item['last_attempt'] = datetime.now().isoformat()
                        
                        # Check if exceeded threshold
                        if item['attempts'] >= self.retry_attempts_threshold:
                            self.logger.error(
                                f"Image exceeded retry threshold ({self.retry_attempts_threshold}): "
                                f"{os.path.basename(image_path)}"
                            )
                        break
                
                # Save queue
                with open(self.queue_file, 'w') as f:
                    json.dump(queue, f, indent=2)
                
            except Exception as e:
                self.logger.error(f"Failed to update retry count: {e}")
    
    def _retry_loop(self):
        """Background thread loop for retrying failed uploads."""
        while not self.stop_event.is_set():
            try:
                self._process_retry_queue()
            except Exception as e:
                self.logger.error(f"Error in retry loop: {e}")
            
            # Wait for retry interval or until stop event
            self.stop_event.wait(self.retry_check_interval * 60)
    
    def _process_retry_queue(self):
        """Process items in the retry queue."""
        with self.queue_lock:
            try:
                # Load queue
                with open(self.queue_file, 'r') as f:
                    queue = json.load(f)
                
                if not queue:
                    return
                
                self.logger.info(f"Processing retry queue: {len(queue)} item(s)")
                
            except Exception as e:
                self.logger.error(f"Failed to load retry queue: {e}")
                return
        
        # Process each item (without holding the lock)
        for item in queue:
            if self.stop_event.is_set():
                break
            
            image_path = item['path']
            
            # Check if file still exists
            if not os.path.exists(image_path):
                self.logger.warning(f"Queued file no longer exists: {os.path.basename(image_path)}")
                self._remove_from_queue(image_path)
                continue
            
            # Attempt upload
            capture_time = datetime.fromisoformat(item['capture_time'])
            self._upload_to_blob(image_path, capture_time, is_retry=True)
    
    def _send_failure_notification(self):
        """Send email notification about upload failures."""
        try:
            subject = f"BirdCamera Alert: Upload Failures ({self.consecutive_failures} consecutive)"
            
            body = f"""BirdCamera Upload Failure Alert

The system has encountered consecutive upload failures.

Consecutive Failures: {self.consecutive_failures}
Threshold: {self.failure_threshold}

Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

Details:
Please check the upload logs for detailed error messages.
Possible causes:
  - Network connectivity issues
  - Azure Blob Storage service problems
  - Invalid credentials or connection string
  - Container does not exist

Action Required:
Investigate the logs at: logs/upload_YYYY_MM_DD.txt
Verify Azure Blob Storage configuration and connectivity.
"""
            
            self._send_email(subject, body)
            self.logger.warning(f"Upload failure notification sent ({self.consecutive_failures} failures)")
            
            # Reset counter after sending notification to avoid spam
            self.consecutive_failures = 0
            
        except Exception as e:
            self.logger.error(f"Failed to send upload failure notification: {e}")
    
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
        
        # Check for duplicate notification (avoid sending identical messages repeatedly)
        notification_hash = hash(subject + body)
        if notification_hash == self.last_notification_content:
            self.logger.debug("Skipping duplicate notification (identical to last sent)")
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
                self.last_notification_content = notification_hash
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
        """Stop the upload service."""
        self.logger.info("Stopping upload service")
        self.stop_event.set()
        if hasattr(self, 'retry_thread') and self.retry_thread.is_alive():
            self.retry_thread.join(timeout=5)
