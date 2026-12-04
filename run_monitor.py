#!/usr/bin/env python3
"""
Convenience script to run the system monitor from the project root.
This script can be run from anywhere and will always find the correct paths.
"""

import sys
import argparse
from pathlib import Path

# Add the src directory to Python path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root / "src"))

# Import and run the main monitor
from thermalright_system_monitor import main

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Run the Thermalright system monitor')
    parser.add_argument('--preview', action='store_true', 
                       help='Show the monitor image in a preview window instead of sending to device')
    parser.add_argument('--refresh-rate', type=float, default=15.0,
                       help='Target frames per second (default: 15)')
    parser.add_argument('--headless', action='store_true',
                       help='Unattended mode for running at login (e.g. with pythonw.exe): never opens a preview '
                            'window, waits for the display and reconnects after unplug/sleep, logs to logs/monitor.log')
    args = parser.parse_args()
    
    # Pass arguments to main function
    try:
        main(preview=args.preview, refresh_rate=args.refresh_rate, headless=args.headless)
    except Exception:
        # Under pythonw.exe there is no console: make sure a crash lands in logs/monitor.log
        import logging
        logging.exception("Monitor crashed")
        raise
