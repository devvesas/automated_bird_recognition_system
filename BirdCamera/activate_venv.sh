#!/bin/bash

# BirdCamera Virtual Environment Activation Helper
# Usage: source ./activate_venv.sh

if [ ! -d "venv" ]; then
    echo "Error: Virtual environment not found!"
    echo "Please run ./setup_venv.sh first to create the virtual environment."
    return 1 2>/dev/null || exit 1
fi

echo "Activating BirdCamera virtual environment..."
source venv/bin/activate

if [ $? -eq 0 ]; then
    echo "Virtual environment activated successfully."
    echo "Python: $(which python3)"
    echo "To deactivate, run: source ./deactivate_venv.sh"
else
    echo "Error: Failed to activate virtual environment."
    return 1 2>/dev/null || exit 1
fi
