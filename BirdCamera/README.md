# BirdCamera - Motion Detection Camera System

A Python-based motion detection system for Raspberry Pi 4 that monitors a bird feeding station using a Logitech C922 webcam. The system automatically captures images when birds visit, with configurable storage options including local storage and Azure Blob Storage.

## Features

- **Motion Detection**: Automatic bird detection using OpenCV background subtraction
- **Flexible Storage**: Local storage, Azure Blob Storage, or both
- **Smart Retry**: Queued retry system for failed uploads with configurable thresholds
- **Email Notifications**: Alerts for upload failures and disk space warnings
- **Daily Logs**: Separate rotating log files for motion detection and upload operations
- **Configurable Settings**: Extensive configuration for camera, motion sensitivity, storage, and notifications
- **Graceful Shutdown**: Proper cleanup on stop with signal handling
- **Auto-Start**: systemd service for automatic startup on boot

## Hardware Requirements

- Raspberry Pi 4
- Logitech C922 Pro HD Stream Webcam
- Adequate storage for captured images
- Network connection (if using Azure Blob Storage)

## Software Requirements

- Python 3.7 or higher
- Raspberry Pi OS (or compatible Linux distribution)
- Internet connection for package installation

## Installation

### 1. Set Up Virtual Environment

It's recommended to use a Python virtual environment to isolate dependencies:

```bash
./setup_venv.sh
```

This script will:
- Create a virtual environment in the `venv/` directory
- Activate it
- Upgrade pip
- Install all required packages from `requirements.txt`

To activate the virtual environment manually in the future:
```bash
source venv/bin/activate
```

To deactivate:
```bash
deactivate
```

**Alternative**: Install dependencies globally (not recommended):

```bash
pip3 install -r requirements.txt
```

Required packages:
- `opencv-python`: Video capture and motion detection
- `numpy`: Image processing
- `azure-storage-blob`: Azure Blob Storage integration
- `python-dotenv`: Configuration management
- `psutil`: Disk usage monitoring

### 2. Configure the Application

Copy the configuration template:

```bash
cp config.template.ini config.ini
```

Edit `config.ini` with your settings (see Configuration section below).

### 3. Generate Device ID

Generate a unique GUID for your Raspberry Pi:

```bash
python3 -c "import uuid; print(uuid.uuid4())"
```

Copy the output and paste it into the `device_id` field in `config.ini`.

### 4. Test the Installation

Make sure your virtual environment is activated (`source venv/bin/activate`), then run the test utilities to verify everything works:

```bash
# Test camera access
python3 tests/test_camera.py

# Test configuration
python3 tests/test_config.py

# Test email notifications
python3 tests/test_notifications.py

# Test disk monitoring
python3 tests/test_disk_monitor.py

# Test Azure Blob upload (if using blob storage)
python3 tests/test_upload.py
```

## Configuration

The `config.ini` file contains all settings for the BirdCamera system. Below are the key configuration sections:

### [device]

- **device_id**: Unique GUID for this Raspberry Pi setup
  - Generate using: `python3 -c "import uuid; print(uuid.uuid4())"`
  - Used in image filenames to identify source device

### [camera]

- **resolution_width** / **resolution_height**: Camera resolution (e.g., 1280x720)
  - Logitech C922 supports: 1920x1080, 1280x720, 640x480
  - Lower resolution = faster processing, smaller files
  
- **fps**: Frames per second (recommended: 30)

- **init_max_attempts**: Maximum camera initialization attempts (recommended: 5)

- **init_retry_delay_seconds**: Delay between retries (recommended: 10)

- **jpeg_quality**: Image quality 0-100 (recommended: 85)

### [motion]

- **sensitivity_threshold**: Motion detection sensitivity
  - **Tuning guide for bird detection:**
    - Start with **1500** for medium birds (sparrows, finches) at 1-2 meters
    - Increase to **3000-5000** for larger birds or greater distances
    - Decrease to **500-1000** for small birds or close distances
    - Too low = false positives from shadows and wind
    - Too high = missed detections

- **min_motion_area**: Minimum blob size in pixels (filters small noise like insects)
  - Typical values: 500-2000 pixels depending on camera distance

- **max_motion_area**: Maximum blob size in pixels (filters lighting changes)
  - Set to ~10% of frame area to reject cloud shadows
  - For 1280x720: use 92160 pixels

- **capture_mode**: Controls when to capture after detecting motion
  - **motion_stopped** (recommended): Waits for bird to land by detecting when motion stops/reduces
    - More accurate - captures birds after they've landed on feeder
    - Eliminates most blurry mid-flight images
    - Best for stationary feeders
  - **delayed**: Waits a fixed time after motion detection
    - Simpler, more predictable timing
    - May still capture some mid-flight birds if delay is wrong
    - Good for very consistent bird behavior

- **Motion-stopped mode settings** (when `capture_mode = motion_stopped`):
  - **motion_stopped_threshold**: Capture when motion drops to this % of initial motion (0.1-1.0)
    - 0.3 = motion must drop to 30% or less (recommended)
    - Lower = stricter (waits for bird to be very still)
    - Higher = more lenient (captures sooner)
  
  - **motion_stopped_timeout**: Maximum wait time in seconds (0.5-30.0)
    - Default: 3.0 seconds
    - If bird doesn't land within this time, captures anyway to avoid missing it
  
  - **motion_stopped_min_duration**: Minimum time bird must be still before capture (0.0-5.0)
    - Default: 0.2 seconds
    - Prevents capturing during brief pauses mid-flight

- **Delayed mode settings** (when `capture_mode = delayed`):
  - **capture_delay_seconds**: Fixed delay after motion detection (0.0-10.0)
    - 0.5s for quick landing birds
    - 1.0s for typical approach and landing
    - 2.0s for cautious birds that circle before landing
  
- **cooldown_seconds**: Wait time between captures (recommended: 5-10)
  - Prevents rapid-fire captures of the same bird

### [storage]

- **image_store_mode**: Storage behavior
  - **local**: Save images locally only, no uploads
  - **blob**: Upload to Azure, delete local copy after successful upload
  - **local_and_blob**: Upload to Azure AND keep local copy permanently

- **azure_connection_string**: Azure Blob Storage connection string
  - Required for `blob` and `local_and_blob` modes
  - Get from: Azure Portal → Storage Account → Access Keys

- **azure_container_name**: Azure Blob container name
  - Required for `blob` and `local_and_blob` modes
  - Container must exist before running the program

### [upload]

- **retry_check_interval_minutes**: How often to retry failed uploads (recommended: 5)

- **retry_attempts_threshold**: Max retries before email alert (recommended: 10)

### [disk]

- **usage_threshold_percent**: Disk usage % to trigger alerts (recommended: 80)

- **check_interval_minutes**: How often to check disk usage (recommended: 30)

- **notification_interval_minutes**: Repeat alert interval while over threshold (recommended: 60)

### [notifications]

- **failure_threshold**: Consecutive failures before first alert (recommended: 10)

- **smtp_server**: Email server (e.g., smtp.gmail.com)

- **smtp_port**: SMTP port (usually 587 for TLS)

- **smtp_user**: Email account username

- **smtp_password**: Email account password
  - For Gmail: Use an App Password if 2FA is enabled

- **recipient_emails**: Comma-separated recipient addresses

### [logging]

- **log_level**: Logging verbosity (DEBUG, INFO, WARNING, ERROR)
  - Recommended: INFO for production, DEBUG for troubleshooting

## Running the Application

### Manual Start (for testing)

Activate the virtual environment first:
```bash
source venv/bin/activate
python3 main.py
```

Press `Ctrl+C` to stop.

### Start with Custom Config

```bash
python3 main.py /path/to/custom_config.ini
```

### systemd Service (auto-start on boot)

See the systemd Service Setup section below.

## Image Filename Format

Captured images are saved with the format:

```
{device_id}_{YYYYMMDD}_{HHMMSS}.jpg
```

Example:
```
24a4584e-5ba8-4688-b963-bfce5bb5482c_20251119_231215.jpg
```

This format allows easy identification of:
- Which Raspberry Pi captured the image (device_id)
- Date and time of capture

## Azure Blob Storage Metadata

When images are uploaded to Azure Blob Storage, the following metadata is included:

- **CaptureTime**: ISO 8601 timestamp of when the image was captured
- **Status**: Always set to "New" for further cloud processing

## systemd Service Setup

To run BirdCamera automatically on Raspberry Pi boot, use the provided helper scripts:

### Quick Setup (3 steps)

```bash
# 1. Create the service file (automatically detects current directory)
chmod +x birdcamera_service_*.sh
./birdcamera_service_create.sh

# 2. Enable auto-start on boot
./birdcamera_service_enable.sh

# 3. Start the service now
./birdcamera_service_start.sh
```

### Available Service Management Scripts

All scripts will prompt for sudo password when needed:

- **`birdcamera_service_create.sh`** - Creates systemd service file with correct paths
- **`birdcamera_service_enable.sh`** - Enables auto-start on boot
- **`birdcamera_service_start.sh`** - Starts the service
- **`birdcamera_service_stop.sh`** - Stops the service
- **`birdcamera_service_restart.sh`** - Restarts the service (useful after config changes)
- **`birdcamera_service_disable.sh`** - Disables auto-start on boot
- **`birdcamera_service_status.sh`** - Shows service status and recent logs

### Manual Setup (Alternative)

If you prefer to create the service file manually:

### 1. Create the Service File

```bash
sudo nano /etc/systemd/system/birdcamera.service
```

Paste the following content (adjust paths as needed):

```ini
[Unit]
Description=BirdCamera Motion Detection Service
After=network.target

[Service]
Type=simple
User=pi
WorkingDirectory=/home/pi/BirdCamera
ExecStart=/home/pi/BirdCamera/venv/bin/python3 /home/pi/BirdCamera/main.py
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
```

### 2. Enable and Start the Service

```bash
# Reload systemd
sudo systemctl daemon-reload

# Enable service to start on boot
sudo systemctl enable birdcamera.service

# Start the service now
sudo systemctl start birdcamera.service
```

### 3. Check Service Status

```bash
# Check if running
sudo systemctl status birdcamera.service

# Or use the helper script
./birdcamera_service_status.sh

# View logs
sudo journalctl -u birdcamera.service -f
```

### 4. Manage the Service

```bash
# Stop the service
sudo systemctl stop birdcamera.service
# Or: ./birdcamera_service_stop.sh

# Restart the service (e.g., after config changes)
sudo systemctl restart birdcamera.service
# Or: ./birdcamera_service_restart.sh

# Disable auto-start
sudo systemctl disable birdcamera.service
# Or: ./birdcamera_service_disable.sh
```

## Log Files

Log files are created daily in the `logs/` directory:

- **motion_YYYY_MM_DD.txt**: Motion detection events, camera status, image captures
- **upload_YYYY_MM_DD.txt**: Upload operations, retry queue, Azure Blob Storage activity

View logs:

```bash
# Today's motion log
tail -f logs/motion_$(date +%Y_%m_%d).txt

# Today's upload log
tail -f logs/upload_$(date +%Y_%m_%d).txt
```

## Test Utilities

The `tests/` directory contains standalone test scripts:

### test_camera.py
Tests camera initialization and image capture. Creates a test image in `captured_images/`.

```bash
python3 tests/test_camera.py
```

### test_config.py
Validates configuration file and displays all settings.

```bash
python3 tests/test_config.py
```

### test_notifications.py
Tests email notification system and sends a test email.

```bash
python3 tests/test_notifications.py
```

### test_disk_monitor.py
Checks disk usage and compares against configured threshold.

```bash
python3 tests/test_disk_monitor.py
```

### test_upload.py
Tests Azure Blob Storage connection and uploads a test image.

```bash
python3 tests/test_upload.py
```

**Note**: Run `test_camera.py` first to create a test image before running `test_upload.py`.

## Troubleshooting

### Camera Not Detected

- Verify webcam is connected: `lsusb` (should see Logitech device)
- Check if camera is in use: `sudo fuser /dev/video0`
- Try unplugging and reconnecting the webcam
- Increase `init_max_attempts` and `init_retry_delay_seconds` in config

### Motion Detection Not Working

- Adjust `sensitivity_threshold` based on bird size and distance
- Check logs for motion pixel counts: `tail -f logs/motion_*.txt`
- Ensure camera has clear view of feeding station
- Avoid areas with moving shadows or swaying branches in frame

### Upload Failures

- Verify network connectivity: `ping google.com`
- Check Azure connection string and container name in config
- Ensure container exists in Azure Portal
- Review upload logs: `tail -f logs/upload_*.txt`
- Run `test_upload.py` to diagnose Azure issues

### Email Notifications Not Working

- Verify SMTP settings in config.ini
- For Gmail: Enable 2FA and create an App Password
- Check firewall allows outbound connections on port 587
- Run `test_notifications.py` to diagnose email issues

### High Disk Usage

- Check captured images: `du -sh captured_images/`
- Switch to `blob` mode to auto-delete after upload
- Manually archive or delete old images
- Adjust `jpeg_quality` to reduce file sizes

### Service Won't Start

```bash
# Check service status
sudo systemctl status birdcamera.service

# View detailed logs
sudo journalctl -u birdcamera.service -n 50

# Check config validation
python3 tests/test_config.py
```

## Directory Structure

```
BirdCamera/
├── main.py                    # Main application entry point
├── config_validator.py        # Configuration validation
├── logger.py                  # Daily rotating logger
├── disk_monitor.py            # Disk space monitoring
├── upload_service.py          # Azure Blob upload service
├── config.ini                 # Your configuration (not in git)
├── config.template.ini        # Configuration template
├── requirements.txt           # Python dependencies
├── README.md                  # This file
├── captured_images/           # Locally stored images
├── upload_queue/              # Failed upload retry queue
│   └── queue.json
├── logs/                      # Daily log files
│   ├── motion_YYYY_MM_DD.txt
│   └── upload_YYYY_MM_DD.txt
└── tests/                     # Test utilities
    ├── test_camera.py
    ├── test_config.py
    ├── test_notifications.py
    ├── test_disk_monitor.py
    └── test_upload.py
```

## Storage Modes Explained

### local
- Images saved to `captured_images/` only
- No upload attempts
- Best for: Testing, no cloud storage, or offline operation

### blob
- Images uploaded to Azure Blob Storage
- Local copy deleted after successful upload
- Failed uploads saved locally and queued for retry
- Best for: Cloud-only storage, limited local disk space

### local_and_blob
- Images uploaded to Azure Blob Storage
- Local copy kept permanently
- Failed uploads queued for retry
- Best for: Redundancy, backup, or local + cloud access

## Performance Tips

- Use 1280x720 resolution for balance of quality and performance
- Adjust `sensitivity_threshold` to reduce false positives
- Increase `cooldown_seconds` to reduce captures per bird visit
- Use `blob` mode to conserve disk space
- Lower `jpeg_quality` to 75-80 if disk space is limited

## License

[Add your license information here]

## Support

For issues or questions, check the logs first:
- Motion detection: `logs/motion_YYYY_MM_DD.txt`
- Uploads: `logs/upload_YYYY_MM_DD.txt`

Run test utilities to diagnose specific components.
