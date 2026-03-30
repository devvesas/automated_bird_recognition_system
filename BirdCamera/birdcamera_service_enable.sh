#!/bin/bash
# BirdCamera - Enable systemd service
# This script enables the BirdCamera service to start automatically on boot

set -e

echo "============================================================"
echo "BirdCamera - Enable Service (Auto-start on Boot)"
echo "============================================================"
echo ""

# Check if service file exists
if [ ! -f "/etc/systemd/system/birdcamera.service" ]; then
    echo "✗ Service file not found: /etc/systemd/system/birdcamera.service"
    echo "Please run ./birdcamera_service_create.sh first"
    exit 1
fi

echo "Reloading systemd daemon..."
sudo systemctl daemon-reload

echo "Enabling BirdCamera service..."
sudo systemctl enable birdcamera.service

if [ $? -eq 0 ]; then
    echo ""
    echo "✓ BirdCamera service enabled successfully"
    echo ""
    echo "The service will now start automatically on boot."
    echo ""
    echo "Next steps:"
    echo "  - Start now: ./birdcamera_service_start.sh"
    echo "  - Check status: ./birdcamera_service_status.sh"
else
    echo ""
    echo "✗ Failed to enable service"
    exit 1
fi
