#!/bin/bash
# BirdCamera - Create systemd service file
# This script creates the systemd service file with correct paths

set -e

# Get the current directory (where the script is located)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Service file path
SERVICE_FILE="/etc/systemd/system/birdcamera.service"

# Check if running as root (needed for writing to /etc/systemd/system)
if [ "$EUID" -eq 0 ]; then
    echo "Please run this script as a regular user (not root)."
    echo "The script will prompt for sudo password when needed."
    exit 1
fi

echo "============================================================"
echo "BirdCamera - Create systemd Service"
echo "============================================================"
echo ""
echo "Current directory: $SCRIPT_DIR"
echo "Service file will be created at: $SERVICE_FILE"
echo ""

# Check if venv exists
if [ ! -d "$SCRIPT_DIR/venv" ]; then
    echo "Warning: Virtual environment not found at $SCRIPT_DIR/venv"
    echo "Please run setup_venv.sh first to create the virtual environment."
    exit 1
fi

# Check if main.py exists
if [ ! -f "$SCRIPT_DIR/main.py" ]; then
    echo "Error: main.py not found at $SCRIPT_DIR/main.py"
    exit 1
fi

# Get current username
CURRENT_USER=$(whoami)

echo "Creating service file with:"
echo "  User: $CURRENT_USER"
echo "  WorkingDirectory: $SCRIPT_DIR"
echo "  ExecStart: $SCRIPT_DIR/venv/bin/python3 $SCRIPT_DIR/main.py"
echo ""

# Create the service file content
SERVICE_CONTENT="[Unit]
Description=BirdCamera Motion Detection Service
After=network.target

[Service]
Type=simple
User=$CURRENT_USER
WorkingDirectory=$SCRIPT_DIR
ExecStart=$SCRIPT_DIR/venv/bin/python3 $SCRIPT_DIR/main.py
Restart=always
RestartSec=10
StandardOutput=journal
StandardError=journal

[Install]
WantedBy=multi-user.target
"

# Write the service file (requires sudo)
echo "Writing service file (sudo password may be required)..."
echo "$SERVICE_CONTENT" | sudo tee "$SERVICE_FILE" > /dev/null

if [ $? -eq 0 ]; then
    echo ""
    echo "✓ Service file created successfully: $SERVICE_FILE"
    echo ""
    echo "Next steps:"
    echo "  1. Run: ./birdcamera_service_enable.sh  (to enable auto-start on boot)"
    echo "  2. Run: ./birdcamera_service_start.sh   (to start the service now)"
    echo "  3. Run: ./birdcamera_service_status.sh  (to check service status)"
else
    echo ""
    echo "✗ Failed to create service file"
    exit 1
fi
