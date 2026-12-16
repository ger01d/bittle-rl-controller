// Orientation from gyro + accelerometer (Madgwick's gradient filter), pure math: the same code runs on the
// robot and in the simulation (tools/fit_sim.cpp).
//
// The gyro gives the fast movement, the accelerometer pulls the tilt towards "down" so that it cannot drift.
// Every paw impact looks like a change of "down", so the pull must be gentle while walking:
//   IMU_GAIN_FAST   standing, handling: settles within a second or two (the driver's own value)
//   IMU_GAIN_WALK   walking: 1/8 of it. In the simulation the typical tilt error falls from 2.4 to 1.1 deg;
//                   no drift in 30 s with the gyro offset of the real sensor (< 0.1 deg/s)
#pragma once
#include <math.h>

struct ImuGain { float pullDegS, biasDegS2; };          // pull of the accelerometer, learning of the gyro offset
static const ImuGain IMU_GAIN_FAST = {40.0f, 2.0f};
static const ImuGain IMU_GAIN_WALK = {5.0f, 0.2f};
#define IMU_DT_MAX 0.05f                                // a blocked loop must not be integrated as one long turn [s]

struct ImuFilter {
  float q[4] = {1, 0, 0, 0}, gb[3] = {0, 0, 0};
  // acc: any unit, gyr: rad/s, dt: s since the last sample
  void update(const float acc[3], const float gyr[3], float dt, const ImuGain &g) {
    const float beta = 0.8660254f * g.pullDegS * 0.017453293f, zeta = 0.8660254f * g.biasDegS2 * 0.017453293f;
    if (dt > IMU_DT_MAX) dt = IMU_DT_MAX;
    float q1 = q[0], q2 = q[1], q3 = q[2], q4 = q[3], ax = acc[0], ay = acc[1], az = acc[2];
    float n = sqrtf(ax * ax + ay * ay + az * az);
    if (n == 0) return;
    ax /= n; ay /= n; az /= n;
    float f1 = 2 * q2 * q4 - 2 * q1 * q3 - ax, f2 = 2 * q1 * q2 + 2 * q3 * q4 - ay, f3 = 1 - 2 * q2 * q2 - 2 * q3 * q3 - az;
    float h1 = 2 * q2 * f2 - 2 * q3 * f1, h2 = 2 * q4 * f1 + 2 * q1 * f2 - 4 * q2 * f3;
    float h3 = 2 * q4 * f2 - 4 * q3 * f3 - 2 * q1 * f1, h4 = 2 * q2 * f1 + 2 * q3 * f2;
    n = sqrtf(h1 * h1 + h2 * h2 + h3 * h3 + h4 * h4);
    if (n > 0) { h1 /= n; h2 /= n; h3 /= n; h4 /= n; }
    gb[0] += (2 * q1 * h2 - 2 * q2 * h1 - 2 * q3 * h4 + 2 * q4 * h3) * dt * zeta;
    gb[1] += (2 * q1 * h3 + 2 * q2 * h4 - 2 * q3 * h1 - 2 * q4 * h2) * dt * zeta;
    gb[2] += (2 * q1 * h4 - 2 * q2 * h3 + 2 * q3 * h2 - 2 * q4 * h1) * dt * zeta;
    float gx = gyr[0] - gb[0], gy = gyr[1] - gb[1], gz = gyr[2] - gb[2];
    float d1 = .5f * (-q2 * gx - q3 * gy - q4 * gz), d2 = .5f * (q1 * gx + q3 * gz - q4 * gy);
    float d3 = .5f * (q1 * gy - q2 * gz + q4 * gx), d4 = .5f * (q1 * gz + q2 * gy - q3 * gx);
    q1 += (d1 - beta * h1) * dt; q2 += (d2 - beta * h2) * dt; q3 += (d3 - beta * h3) * dt; q4 += (d4 - beta * h4) * dt;
    n = sqrtf(q1 * q1 + q2 * q2 + q3 * q3 + q4 * q4);
    q[0] = q1 / n; q[1] = q2 / n; q[2] = q3 / n; q[3] = q4 / n;
  }
};
