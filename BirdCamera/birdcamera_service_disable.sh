#!/bin/bash
# BirdCamera - Disable systemd service
# This script disables the BirdCamera service from auto-starting on boot

set -e

echo "============================================================"
echo "BirdCamera - Disable Service (Remove Auto-start)"
echo "============================================================"
echo ""

# Check if service file exists
if [ ! -f "/etc/systemd/system/birdcamera.service" ]; then
    echo "✗ Service file not found: /etc/systemd/system/birdcamera.service"
    echo "Service may not be installed"
    exit 1
fi

echo "Disabling BirdCamera service..."
sudo systemctl disable birdcamera.service

if [ $? -eq 0 ]; then
    echo ""
    echo "✓ BirdCamera service disabled successfully"
    echo ""
    echo "The service will no longer start automatically on boot."
    echo ""
    echo "Note: The service is still installed but disabled."
    echo "To stop it now: ./birdcamera_service_stop.sh"
    echo "To re-enable: ./birdcamera_service_enable.sh"
else
    echo ""
    echo "✗ Failed to disable service"
    exit 1
fi
