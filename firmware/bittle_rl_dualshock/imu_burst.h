// ICM42670: accelerometer and gyro in one I2C transfer (12 bytes, about 0.35 ms at 400 kHz). The driver needs four
// transfers (status, temperature, accelerometer, gyro) and runs its own orientation filter, which imu_filter.h replaces.
// Identical in both sketches; tests/imu_harness.cpp runs it on the host.
#pragma once
#include <Wire.h>

#define ICM_ADDRESS 0x69
#define ICM_ACCEL_DATA_X1 0x0B            // 6 bytes accelerometer, then 6 bytes gyro, high byte first
#define ICM_WAIT_US 4000u                 // 200 Hz sensor: nothing new earlier than this after the last sample

class ImuBurst {
 public:
  // True: a new sample is in acc / gyr (raw values). False: nothing new yet, or the transfer failed (values unchanged).
  bool read(TwoWire &wire, uint32_t nowUs, int16_t acc[3], int16_t gyr[3]) {
    if (have && nowUs - lastUs < ICM_WAIT_US) return false;       // keeps the bus and the loop free
    wire.beginTransmission(ICM_ADDRESS);
    wire.write((uint8_t)ICM_ACCEL_DATA_X1);
    if (wire.endTransmission(false) != 0 || wire.requestFrom((uint8_t)ICM_ADDRESS, (uint8_t)12) != 12) { errors++; return false; }
    int16_t v[6];
    for (int i = 0; i < 6; i++) { uint8_t hi = wire.read(), lo = wire.read(); v[i] = (int16_t)((uint16_t)hi << 8 | lo); }
    if (have && memcmp(v, last, sizeof v) == 0) return false;      // the same sample as before
    memcpy(last, v, sizeof v);
    memcpy(acc, v, 6); memcpy(gyr, v + 3, 6);
    have = true; lastUs = nowUs;
    return true;
  }
  uint32_t errors = 0;                    // failed transfers since power-on

 private:
  int16_t last[6] = {0};
  uint32_t lastUs = 0;
  bool have = false;
};
