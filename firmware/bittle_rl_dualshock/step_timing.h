// Computing times on the robot, measured while the policy runs (micros()): printed by `?` and after every walk.
// Identical in both sketches.
#pragma once
#include <stdint.h>

struct TimeStat {
  uint32_t n = 0, sum = 0, most = 0;
  void add(uint32_t us) { n++; sum += us; if (us > most) most = us; }
  unsigned mean() const { return n ? sum / n : 0; }
};

struct StepTiming {
  TimeStat imu, net, step, period;        // one sensor read, the network, the whole control step, from step to step
  void reset() { *this = StepTiming(); }
  template <class Port> void print(Port &port) const {
    port.printf("TIME us mean/max: imu %u/%u net %u/%u step %u/%u period %u/%u (%u steps)\n", imu.mean(), (unsigned)imu.most,
                net.mean(), (unsigned)net.most, step.mean(), (unsigned)step.most, period.mean(), (unsigned)period.most, (unsigned)step.n);
  }
};
