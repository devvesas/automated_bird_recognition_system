#!/usr/bin/env python3
"""
Make all shell scripts in the BirdCamera root directory executable.
This script can be run directly with: python3 make_scripts_executable.py
"""

import os
import stat
from pathlib import Path

def make_scripts_executable():
    """Find and make all .sh files in the current directory executable."""
    print("Making all .sh scripts executable...")
    
    # Get current directory
    current_dir = Path.cwd()
    
    # Find all .sh files in the current directory (not subdirectories)
    sh_files = current_dir.glob("*.sh")
    
    count = 0
    for script in sh_files:
        if script.is_file():
            # Add execute permission for user, group, and others
            current_permissions = script.stat().st_mode
            new_permissions = current_permissions | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH
            script.chmod(new_permissions)
            print(f"  ✓ {script.name}")
            count += 1
    
    if count == 0:
        print("  No .sh files found in the current directory.")
    else:
        print(f"\nDone! Made {count} shell script(s) executable.")

if __name__ == "__main__":
    make_scripts_executable()
