// Runs firmware/*/imu_burst.h on the host against a simulated ICM42670. Prints "OK <checks>" or the failed check.
#include "Wire.h"
#include "../firmware/bittle_rl_dualshock/imu_burst.h"

static int checks = 0;
#define CHECK(c) do { checks++; if (!(c)) { printf("FAILED line %d: %s\n", __LINE__, #c); return 1; } } while (0)

static void put(TwoWire &w, int r, int v) { w.reg[r] = (uint8_t)((v >> 8) & 255); w.reg[r + 1] = (uint8_t)(v & 255); }

int main() {
  TwoWire w; ImuBurst imu;
  const int v[6] = {100, -200, 16384, -1, 32767, -32768};                    // accelerometer 0x0B.., gyro 0x11.. (datasheet)
  for (int i = 0; i < 6; i++) put(w, 0x0B + 2 * i, v[i]);
  put(w, 0x09, 0x7777); put(w, 0x17, 0x7777);                                // the registers before and after are not used
  int16_t a[3] = {0}, g[3] = {0};
  CHECK(imu.read(w, 1000, a, g));
  for (int i = 0; i < 3; i++) CHECK(a[i] == v[i] && g[i] == v[3 + i]);
  CHECK(w.transfers == 1);
  put(w, 0x0B, 101);
  CHECK(!imu.read(w, 4900, a, g) && w.transfers == 1 && a[0] == 100);        // too early: the bus stays free
  CHECK(imu.read(w, 5100, a, g) && a[0] == 101 && w.transfers == 2);
  CHECK(!imu.read(w, 9200, a, g) && w.transfers == 3);                       // the same sample again
  put(w, 0x15, 5);
  CHECK(imu.read(w, 10200, a, g) && g[2] == 5);
  w.broken = true; put(w, 0x0B, 77);
  CHECK(!imu.read(w, 20000, a, g) && a[0] == 101 && imu.errors == 1);        // a failed transfer changes nothing
  w.broken = false;
  CHECK(imu.read(w, 21000, a, g) && a[0] == 77);                             // and the next one works again
  put(w, 0x0B, 78);
  CHECK(!imu.read(w, 22000, a, g) && imu.read(w, 25100, a, g) && a[0] == 78);
  ImuBurst late; CHECK(late.read(w, 0xFFFFF000u, a, g)); put(w, 0x0B, 79);   // micros() starts again at 0 after 71 minutes
  CHECK(!late.read(w, 0xFFFFFF00u, a, g) && late.read(w, 0x00000100u, a, g) && a[0] == 79);
  printf("OK %d\n", checks);
}
