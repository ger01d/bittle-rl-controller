// I2C stand-in: one device with 256 registers. It counts the transfers and can fail.
#pragma once
#include "Arduino.h"
struct TwoWire {
  uint8_t reg[256] = {0}, device = 0x69, address = 0, at = 0;
  int left = 0, transfers = 0;
  bool broken = false;
  void beginTransmission(uint8_t a) { address = a; }
  void write(uint8_t r) { at = r; }
  uint8_t endTransmission(bool = true) { return broken || address != device ? 2 : 0; }
  uint8_t requestFrom(uint8_t a, uint8_t n) { transfers++; left = broken || a != device ? 0 : n; return left; }
  int read() { return left-- > 0 ? reg[at++] : -1; }
};
