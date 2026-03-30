#!/bin/bash
# BirdCamera - Start systemd service
# This script starts the BirdCamera service

set -e

echo "============================================================"
echo "BirdCamera - Start Service"
echo "============================================================"
echo ""

# Check if service file exists
if [ ! -f "/etc/systemd/system/birdcamera.service" ]; then
    echo "✗ Service file not found: /etc/systemd/system/birdcamera.service"
    echo "Please run ./birdcamera_service_create.sh first"
    exit 1
fi

echo "Starting BirdCamera service..."
sudo systemctl start birdcamera.service

if [ $? -eq 0 ]; then
    echo ""
    echo "✓ BirdCamera service started successfully"
    echo ""
    echo "Check status: ./birdcamera_service_status.sh"
    echo "View logs: sudo journalctl -u birdcamera.service -f"
else
    echo ""
    echo "✗ Failed to start service"
    exit 1
fi
