# Thermalright USB Display System Monitor

A real-time system monitor that displays CPU and GPU usage data on Thermalright USB displays. Features temperature-based color schemes, scatter plot visualization, and runtime controls.

## Overview

This project provides a complete system monitoring solution for Thermalright USB display devices with the following key features:

- **Real-time CPU Monitoring**: Scatter plot visualization showing CPU usage vs temperature for all cores
- **GPU Monitoring**: NVIDIA GPU metrics including usage, temperature, VRAM, power, and fan speed
- **Background Image Support**: Customizable background images with blur and gradient effects
- **Runtime Controls**: Interactive keyboard controls for theme cycling, blur/gradient adjustment, and stats toggling
- **Data Simulation**: Comprehensive testing tools with realistic data patterns

## Project Structure

```
thermalright_usb_display_controller/
├── src/                           # Main source code
│   ├── thermalright_system_monitor.py  # Main production script
│   └── utils/                     # Utility tools
│       └── analyze_headers.py     # Protocol analysis
├── test/                          # Testing and development scripts
│   ├── data_simulator.py          # CPU/GPU data simulation for testing
│   ├── send_image_patched.py      # Send single image to display
│   ├── simple_stress.py           # CPU stress testing
│   └── replay_loop.py             # Replay captured payloads
├── assets/                        # Images, binaries, and data files
│   ├── images/                    # Background images
│   └── data/                      # Binary payloads and captures
├── run_monitor.py                 # Convenience script to run monitor
├── requirements.txt               # Python dependencies
└── README.md                      # This file
```

## Main Scripts

### `src/thermalright_system_monitor.py` (Main Production Script)

The primary system monitor featuring:

- **CPU Scatter Plot**: Visualization of CPU cores as colored circles positioned by usage (x-axis) and temperature (y-axis)
- **Temperature Zones**: Transparent overlay showing critical (≥90°C) and warning (80-90°C) temperature ranges
- **GPU Metrics**: Real-time display of GPU usage, temperature, VRAM, power consumption, and fan speed
- **Background Images**: Support for custom background images with configurable blur and gradient effects
- **Runtime Controls**: Interactive keyboard controls for theme cycling and display adjustments

**Usage:**
```bash
python run_monitor.py [options]    # run_monitor.py is the entry point for this module

Options:
  --preview         Show preview window instead of sending to device
  --refresh-rate    Refresh rate in FPS (default: 15.0)
  --headless        Unattended mode for auto-start (no preview fallback, reconnects, logs to logs/monitor.log)

Runtime Controls:
  Press 't' to cycle themes
  Press 'b' to cycle blur levels (0, 2, 4, 6, 8px)
  Press 'g' to cycle gradient levels (0.0, 0.2, 0.4, 0.6, 0.8)
  Press 's' to toggle stats display
  Press 'i' to cycle background images
  Press Ctrl+C to quit
```

### `run_monitor.py` (Convenience Script)

Easy-to-use wrapper that can be run from anywhere:
```bash
python run_monitor.py --preview  # Show preview window
python run_monitor.py            # Send to device
```

### Testing and Development Scripts

#### `test/data_simulator.py`
Comprehensive data simulation tool for testing the monitoring system:

- **Corner Test**: CPU cores at extreme positions (0%, 100% utilization at 30°C, 105°C)
- **Edge Test**: Various positions along grid lines
- **Realistic Test**: Realistic CPU/GPU usage patterns
- **Drifting Test**: Data that drifts over time to demonstrate color gradients

```bash
python test/data_simulator.py
# Choose from 4 test scenarios
```

#### `test/send_image_patched.py`
Send a single image to the display:
```bash
python test/send_image_patched.py assets/images/moose.png
```

#### `test/simple_stress.py`
CPU stress testing tool:
```bash
python test/simple_stress.py 4 30  # Stress 4 cores for 30 seconds
```

#### `test/replay_loop.py`
Replay captured payloads in a continuous loop:
```bash
python test/replay_loop.py
```

#### `src/utils/analyze_headers.py`
Protocol analysis tool for understanding USB communication:
```bash
python src/utils/analyze_headers.py assets/data/frame.bin
```

## Device Information

- **Vendor ID**: 0x87ad
- **Product ID**: 0x70db
- **Protocol**: USB HID with custom payload format
- **Display**: 480x480 pixels
- **Communication**: Chunked USB transfers with JPEG encoding

## Requirements

### System Requirements
- Python 3.8+
- Linux (tested on Ubuntu/Debian) or Windows 10/11
- CPU temperatures:
  - Linux: lm-sensors
  - Windows: [HWiNFO](https://www.hwinfo.com/) with *Shared Memory Support* enabled, or [LibreHardwareMonitor](https://github.com/LibreHardwareMonitor/LibreHardwareMonitor) running as administrator
- NVIDIA drivers and nvidia-smi for GPU monitoring (optional)

### Python Dependencies
See `requirements.txt` for complete list:
- `pyusb>=1.3.1` - USB device communication
- `Pillow>=9.0.0` - Image processing
- `psutil>=5.8.0` - System monitoring
- `nvidia-ml-py>=11.0.0` - NVIDIA GPU monitoring (optional)

## Installation

1. **Clone the repository:**
   ```bash
   git clone <repository-url>
   cd thermalright_usb_display_controller
   ```

2. **Create virtual environment:**
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install Python dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Install system dependencies (Ubuntu/Debian):**
   ```bash
   sudo apt install lm-sensors
   sudo sensors-detect --auto
   ```

5. **Set up USB permissions (Linux):**
   ```bash
   sudo usermod -a -G plugdev $USER
   # Add udev rule for the device if needed
   ```

### Windows Installation

1. **Create a virtual environment and install dependencies** (PowerShell):
   ```powershell
   python -m venv venv
   .\venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
   On Windows this also installs `libusb-package` (a bundled `libusb-1.0.dll` for pyusb) and `WMI`.

2. **USB driver:** the display must use the **WinUSB** driver. Thermalright's TRCC software installs it, so it is
   usually already set up. Check in Device Manager: the device shows as `USBDISPLAY` under *Universal Serial Bus devices*.
   If not, use [Zadig](https://zadig.akeo.ie/) to install WinUSB for `87AD:70DB`.

3. **Close TRCC** (including its tray icon). Only one program can hold the device at a time.

4. **CPU temperatures:** pick one source:
   - **HWiNFO**: *Settings → General / User Interface → Shared Memory Support* ✔. Leave HWiNFO running
     (sensors-only mode works). The free version turns shared memory off after 12 hours, so re-enable it or use LibreHardwareMonitor for always-on use.
   - **LibreHardwareMonitor** (recommended for always-on; no time limit): run it as administrator and allow it to install
     the **PawnIO** driver when asked. Enable *Options → Remote Web Server → Run*, and set *Interface / Port* to
     `127.0.0.1` / `8085`; the monitor reads `http://127.0.0.1:8085/data.json` (override with the `LHM_URL`
     environment variable). Versions 0.9.5+ no longer publish WMI; older versions are still read via WMI.
     For a hidden, elevated start at login, enable *Options → Start Minimized*, *Minimize To Tray*, *Minimize On Close*
     and *Run On Windows Startup*.

   Without either, CPU usage still works but all dots sit at a default 50°C.

5. **Copy device data:** `assets/data/frame.bin` (and `assets/images/*.png`) are git-ignored, so copy them from your Linux machine.

## Auto-Start at Login

To automatically start the monitor when you log in:

### Option 1: Startup Applications (GUI - Recommended)
1. Open "Startup Applications" (or "Session and Startup")
2. Click "Add"
3. Name: `Thermalright Monitor`
4. Command: `/path/to/your/project/run_monitor.py`
5. Save and it will start at login

### Option 2: Create a Startup Script
Create a simple startup script in your project directory:
```bash
#!/bin/bash
cd /path/to/your/project
source venv/bin/activate
python run_monitor.py
```

Then use the full path to this script in Startup Applications instead of the Python command.

### Option 3: Manual Launch
Run the monitor manually when needed:
```bash
cd /path/to/your/project
source venv/bin/activate
python run_monitor.py
```

### Windows Auto-Start

Run the monitor in `--headless` mode at login. Headless mode never opens a preview window, waits for the display
if it isn't ready yet, reconnects after unplug or sleep, and logs to `logs/monitor.log`. Register a scheduled task
from PowerShell in the project folder (no admin needed):
```powershell
$root = (Get-Location).Path
$action = New-ScheduledTaskAction -Execute "$root\venv\Scripts\pythonw.exe" -Argument "`"$root\run_monitor.py`" --headless" -WorkingDirectory $root
$trigger = New-ScheduledTaskTrigger -AtLogOn -User "$env:USERDOMAIN\$env:USERNAME"; $trigger.Delay = "PT20S"
# Also start on resume from sleep/hibernate (no logon happens then, so the logon trigger doesn't fire)
$resume = New-CimInstance -ClientOnly -CimClass (Get-CimClass -Namespace Root/Microsoft/Windows/TaskScheduler -ClassName MSFT_TaskEventTrigger) -Property @{ Enabled = $true; Delay = "PT20S"; Subscription = '<QueryList><Query Id="0" Path="System"><Select Path="System">*[System[Provider[@Name=''Microsoft-Windows-Power-Troubleshooter''] and EventID=1]]</Select></Query></QueryList>' }
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit ([TimeSpan]::Zero) -RestartCount 999 -RestartInterval (New-TimeSpan -Minutes 1) -MultipleInstances IgnoreNew
Register-ScheduledTask -TaskName "Thermalright Monitor" -Action $action -Trigger @($trigger, $resume) -Settings $settings
```
The 20-second delay gives LibreHardwareMonitor/HWiNFO time to start. The resume trigger restarts the monitor if it
was stopped while the PC slept; if it's still running, `IgnoreNew` makes the trigger do nothing. Give the
LibreHardwareMonitor task the same resume trigger (that task runs elevated, so change it from an admin PowerShell). To stop the monitor, end the task
(`Stop-ScheduledTask "Thermalright Monitor"`) or end `pythonw.exe` in Task Manager; to remove it,
`Unregister-ScheduledTask "Thermalright Monitor"`. Keyboard controls need a console, so run
`python run_monitor.py` in a terminal if you want them (stop the task first: only one program can hold the display).

LibreHardwareMonitor (or HWiNFO) must also start at login; see Windows Installation.

## Usage

### Quick Start
```bash
# Run with preview window (recommended for testing)
python run_monitor.py --preview

# Run on actual device
python run_monitor.py
```

### Advanced Usage
```bash
# High performance mode (20 FPS)
python run_monitor.py --refresh-rate 20

# Preview mode for development
python run_monitor.py --preview
```

### Testing and Development
```bash
# Test with simulated data
python test/data_simulator.py

# Stress test CPU cores
python test/simple_stress.py 4 30

# Send single image
python test/send_image_patched.py assets/images/moose.png
```

## Features

### CPU Monitoring
- **Scatter Plot Visualization**: CPU cores displayed as colored circles
- **Real-time Data**: Usage and temperature data updated continuously
- **Temperature Zones**: Visual indicators for critical and warning temperatures
- **Smooth Display**: Exponential moving averages for stable visualization
- **Multi-core Support**: Automatically detects and monitors all CPU cores

### GPU Monitoring
- **NVIDIA Support**: Full GPU monitoring via nvidia-smi
- **Comprehensive Metrics**: Usage, temperature, VRAM, power, and fan speed
- **Theme Integration**: GPU metrics use the same color themes as CPU data
- **Graceful Fallback**: Works without GPU if nvidia-smi is unavailable

### Theme System
- **3 Built-in Themes**: Including Adapta theme with authentic BTOP styling
- **Runtime Cycling**: Press 't' to cycle through themes while running
- **Color Gradients**: Temperature-based color transitions (blue → green → yellow → orange → red → dark red)
- **Consistent Styling**: All UI elements use the same theme colors

### Background Images
- **Custom Backgrounds**: Support for custom background images from `assets/images/`
- **Blur Effects**: 5 levels of Gaussian blur (0, 2, 4, 6, 8 radius)
- **Gradient Overlays**: 5 levels of opacity (0.0, 0.2, 0.4, 0.6, 0.8)
- **Runtime Adjustment**: Press 'b' for blur, 'g' for gradient levels, 'i' to cycle images

### Performance
- **High Refresh Rates**: Support up to 20 FPS
- **Optimized Rendering**: Efficient image processing and USB communication
- **Caching**: Background processing caching for performance
- **Error Handling**: Robust error handling with logging

## Configuration

### Display Settings
- **Resolution**: 480x480 pixels
- **Format**: JPEG encoding
- **Quality**: Fixed at 80 for optimal performance

### Performance Settings
- **Refresh Rate**: 1-20 FPS (default: 15)
- **CPU Sampling**: Optimized for high refresh rates
- **Memory Management**: Efficient exponential moving averages and caching

### Theme Settings
- **Default Theme**: Index 0 (Adapta)
- **Theme Range**: 0-2 (3 total themes)
- **Color Mapping**: Temperature-based gradients for CPU dots

## Troubleshooting

### Common Issues

1. **Device not found**: Ensure USB device is connected and permissions are set
2. **No temperature data**: Install and configure lm-sensors
3. **No GPU data**: Install NVIDIA drivers and nvidia-smi
4. **Permission errors**: Add user to plugdev group and check udev rules
5. **Windows: `Access denied` / `Resource busy`**: TRCC (or another program) still has the device open; quit it
6. **Windows: `No backend available`**: `libusb-package` is not installed in the venv
7. **Windows: no CPU temperatures**: enable HWiNFO shared memory, or run LibreHardwareMonitor as admin with its Remote Web Server on `127.0.0.1:8085` (see Windows Installation)

### Debug Mode
```bash
# Run with preview to see output without device
python run_monitor.py --preview

# Check system sensors
sensors

# Check GPU status
nvidia-smi
```

## Development

### Code Structure
- **Modular Design**: Separated into logical classes and functions
- **Error Handling**: Comprehensive error handling with logging
- **Performance Optimized**: Caching and efficient algorithms
- **Well Documented**: Extensive comments and docstrings

### Testing
- **Data Simulation**: Comprehensive test scenarios
- **Live Testing**: Preview mode for development
- **Stress Testing**: CPU stress testing tools
- **Protocol Analysis**: USB communication analysis tools

## License

This project is for educational and research purposes. Use responsibly and in accordance with applicable laws and regulations.

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request