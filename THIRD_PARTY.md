# Third-party software

This repository contains only its own code (MIT, see `LICENSE`). The following is **not** included
and is downloaded or installed by you:

## Firmware drivers — `python scripts/fetch_firmware_deps.py`

Downloaded from [PetoiCamp/OpenCatEsp32-Quadruped-Robot](https://github.com/PetoiCamp/OpenCatEsp32-Quadruped-Robot)
at commit `161a5c2`, checked against SHA-256 hashes, and copied into both firmware sketches.
These files keep their own licenses:

| Files | Origin | License |
|---|---|---|
| `ESP32Servo.*`, `ESP32PWM.*`, `ESP32Tone.*`, `analogWrite.*` | ESP32Servo library (Kevin Harrington, John K. Bennett), as shipped in OpenCatEsp32 | LGPL-2.1 |
| `I2Cdev.*`, `MPU6050.*`, `MPU6050_6Axis_MotionApps_V6_12.h`, `helper_3dmath.h` | i2cdevlib (Jeff Rowberg) | MIT |
| `ICM42670P.*`, `inv_imu_*`, `InvError.h`, `InvExport.h`, `inv_time.c` | TDK InvenSense ICM42670P driver | InvenSense permissive license (see file headers) |
| `petoi_icm42670p.*` | Petoi OpenCatEsp32 | MIT |

The script makes one change: in `petoi_icm42670p.h` the Madgwick quaternion `q` is moved from
`private` to `public`, because the firmware reads it.

## Arduino board packages — Arduino board manager

* `esp32_bluepad32` (Bluepad32 by Ricardo Quesada, Apache-2.0, includes the Espressif ESP32 core),
  for the DualShock firmware.
* `esp32` by Espressif Systems (Apache-2.0 / LGPL parts), for the developer firmware.

## Python packages — `pip install -r requirements.txt`

JAX, Flax, Brax, MuJoCo / MJX (Apache-2.0), PyYAML (MIT), imageio (BSD-2), pyserial (BSD-3),
pytest (MIT), Modal client (Apache-2.0).

No firmware binaries are distributed: you compile the firmware yourself.
