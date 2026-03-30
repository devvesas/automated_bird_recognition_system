#!/bin/bash
# BirdCamera - Restart systemd service
# This script restarts the BirdCamera service

set -e

echo "============================================================"
echo "BirdCamera - Restart Service"
echo "============================================================"
echo ""

# Check if service file exists
if [ ! -f "/etc/systemd/system/birdcamera.service" ]; then
    echo "✗ Service file not found: /etc/systemd/system/birdcamera.service"
    echo "Please run ./birdcamera_service_create.sh first"
    exit 1
fi

echo "Restarting BirdCamera service..."
sudo systemctl restart birdcamera.service

if [ $? -eq 0 ]; then
    echo ""
    echo "✓ BirdCamera service restarted successfully"
    echo ""
    echo "Check status: ./birdcamera_service_status.sh"
    echo "View logs: sudo journalctl -u birdcamera.service -f"
else
    echo ""
    echo "✗ Failed to restart service"
    exit 1
fi
