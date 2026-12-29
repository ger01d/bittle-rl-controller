#!/usr/bin/env bash
# Compile and upload the developer firmware with arduino-cli.
#   firmware/flash_dev.sh [PORT]          compile + upload (default /dev/ttyACM0)
#   COMPILE_ONLY=1 firmware/flash_dev.sh
#   POLICY=bittle_rough firmware/flash_dev.sh [PORT]    another policy of pretrained/ (scripts/make_sketch.py)
# Needs the Espressif board package (esp32:esp32 2.0.17, see README) and the third-party drivers:
# python scripts/fetch_firmware_deps.py. Partition table "No OTA" (2 MB app + 2 MB LittleFS for
# uploaded policies); the servo calibration (NVS) is kept when switching firmware.
set -euo pipefail
PORT="${1:-/dev/ttyACM0}"
FQBN="esp32:esp32:esp32:PartitionScheme=no_ota,CPUFreq=240,FlashMode=qio,FlashFreq=80,UploadSpeed=921600,PSRAM=disabled"
cd "$(dirname "$0")"
test -f bittle_rl_dev/ESP32Servo.h || { echo "Missing drivers: run python scripts/fetch_firmware_deps.py"; exit 1; }
SKETCH=bittle_rl_dev; BUILD=build_dev
if [ -n "${POLICY:-}" ]; then                 # another pretrained policy: a copy of the sketch with its header
  SKETCH="$(python3 ../scripts/make_sketch.py "$POLICY" --dev)"; BUILD="build_$POLICY/dev"
fi
arduino-cli compile -b "$FQBN" --build-path "$BUILD" "$SKETCH"
if [ "${COMPILE_ONLY:-0}" = "1" ]; then exit 0; fi
arduino-cli upload -b "$FQBN" -p "$PORT" --input-dir "$BUILD" "$SKETCH"
echo "Flashed (developer firmware${POLICY:+, policy $POLICY}). Check with: python tools/robot.py --port $PORT info"
