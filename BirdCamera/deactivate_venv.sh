#!/bin/bash

# BirdCamera Virtual Environment Deactivation Helper
# Usage: source ./deactivate_venv.sh

if [ -z "$VIRTUAL_ENV" ]; then
    echo "No virtual environment is currently active."
else
    echo "Deactivating virtual environment..."
    deactivate
    echo "Virtual environment deactivated."
fi
