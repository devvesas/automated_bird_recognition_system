#!/bin/bash
# BirdCamera - Stop systemd service
# This script stops the BirdCamera service

set -e

echo "============================================================"
echo "BirdCamera - Stop Service"
echo "============================================================"
echo ""

# Check if service file exists
if [ ! -f "/etc/systemd/system/birdcamera.service" ]; then
    echo "✗ Service file not found: /etc/systemd/system/birdcamera.service"
    echo "Service may not be installed"
    exit 1
fi

echo "Stopping BirdCamera service..."
sudo systemctl stop birdcamera.service

if [ $? -eq 0 ]; then
    echo ""
    echo "✓ BirdCamera service stopped successfully"
    echo ""
    echo "Check status: ./birdcamera_service_status.sh"
else
    echo ""
    echo "✗ Failed to stop service"
    exit 1
fi
