#!/bin/bash
# BirdCamera - Check systemd service status
# This script displays the current status of the BirdCamera service

echo "============================================================"
echo "BirdCamera - Service Status"
echo "============================================================"
echo ""

# Check if service file exists
if [ ! -f "/etc/systemd/system/birdcamera.service" ]; then
    echo "✗ Service file not found: /etc/systemd/system/birdcamera.service"
    echo "Service is not installed"
    echo ""
    echo "To install: ./birdcamera_service_create.sh"
    exit 1
fi

# Show service status
sudo systemctl status birdcamera.service

echo ""
echo "============================================================"
echo "Additional Commands:"
echo "============================================================"
echo "View live logs:"
echo "  sudo journalctl -u birdcamera.service -f"
echo ""
echo "View recent logs (last 50 lines):"
echo "  sudo journalctl -u birdcamera.service -n 50"
echo ""
echo "View logs since boot:"
echo "  sudo journalctl -u birdcamera.service -b"
