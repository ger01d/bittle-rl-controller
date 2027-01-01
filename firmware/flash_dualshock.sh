#!/usr/bin/env bash
# Compile and upload the DualShock firmware with arduino-cli (alternative to the Arduino IDE).
#   firmware/flash_dualshock.sh [PORT]          compile + upload (default /dev/ttyACM0)
#   COMPILE_ONLY=1 firmware/flash_dualshock.sh
#   POLICY=bittle_rough firmware/flash_dualshock.sh [PORT]    another policy of pretrained/ (scripts/make_sketch.py)
# Needs the Bluepad32 board package (esp32-bluepad32:esp32 4.0.2, see README) and the third-party
# drivers: python scripts/fetch_firmware_deps.py. Partition table "No OTA" (2 MB app + 2 MB
# LittleFS); the servo calibration (NVS) is kept when switching firmware.
set -euo pipefail
PORT="${1:-/dev/ttyACM0}"
FQBN="esp32-bluepad32:esp32:esp32:PartitionScheme=no_ota,CPUFreq=240,FlashMode=qio,FlashFreq=80,UploadSpeed=921600,PSRAM=disabled"
cd "$(dirname "$0")"
test -f bittle_rl_dualshock/ESP32Servo.h || { echo "Missing drivers: run python scripts/fetch_firmware_deps.py"; exit 1; }
SKETCH=bittle_rl_dualshock; BUILD=build_dualshock
if [ -n "${POLICY:-}" ]; then                 # another pretrained policy: a copy of the sketch with its header
  SKETCH="$(python3 ../scripts/make_sketch.py "$POLICY")"; BUILD="build_$POLICY/dualshock"
fi
arduino-cli compile -b "$FQBN" --build-path "$BUILD" "$SKETCH"
if [ "${COMPILE_ONLY:-0}" = "1" ]; then exit 0; fi
arduino-cli upload -b "$FQBN" -p "$PORT" --input-dir "$BUILD" "$SKETCH"
echo "Flashed (DualShock firmware${POLICY:+, policy $POLICY}). Check with: python tools/robot.py --port $PORT info"
