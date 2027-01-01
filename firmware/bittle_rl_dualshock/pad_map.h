// Left stick of the DualShock 4 -> walking command (speed vx [m/s], curvature kappa [1/m]).
// Pure math, no Arduino: compiled on the host by tests/test_firmware_core.py (g++) and checked
// against bittle_rl_controller/firmware_model.gamepad_command. Change both together.
//   Y (up = forward): |y| < PAD_DEADZONE -> vx = 0 (stand; the firmware holds the stance),
//                     else linear from PAD_VX_MIN to PAD_VX_FWD_MAX (up) / PAD_VX_BACK_MAX (down)
//   X (right = right curve): |x| < PAD_CURV_DEADZONE -> kappa = 0 (straight),
//                     else linear up to +-PAD_CURV_MAX (left = +, as the policy's kappa)
//   Backward + stick left: kappa > 0, omega = kappa * vx < 0 -- the tail swings left (car-like).
// Policies that turn on the spot (POLICY_YAW_MAX in the header): padToTurn. Stick sideways (Y in the dead zone) = turn on the
// spot, left = to the left; otherwise full sideways = the tightest curve at that speed. Fine near the centre (x^1.5).
// L2 trigger -> body height: 0 released (walking height) .. 1 fully pulled (lowest), linear.
// R2 trigger -> higher steps: 0 released (normal swing) .. 1 fully pulled (highest), linear.
// No smoothing: the policy was trained with step commands, and every filter adds latency.
#pragma once
#include <math.h>
#include <stdint.h>

#define PAD_AXIS_FULL 512.0f      // Bluepad32 axisX/axisY range [-511, 512]
#define PAD_DEADZONE 0.12f        // |y| below: stand
#define PAD_CURV_DEADZONE 0.08f   // |x| below: straight
#define PAD_VX_MIN 0.03f          // slowest walking speed (both directions) [m/s]
#ifndef POLICY_CMD_VX_MAX
#define PAD_VX_FWD_MAX 0.08f      // full stick up [m/s]
#else
#define PAD_VX_FWD_MAX ((float)POLICY_CMD_VX_MAX)   // forward top speed from the policy header
#endif
#ifndef POLICY_CMD_VX_BACK_MAX
#define PAD_VX_BACK_MAX 0.05f     // full stick down [m/s] (backward)
#else
#define PAD_VX_BACK_MAX ((float)POLICY_CMD_VX_BACK_MAX)   // backward top speed from the policy header
#endif
#define PAD_CURV_MAX 2.5f         // full stick left/right [1/m] (radius 0.4 m)
#define PAD_TRIGGER_FULL 1000.0f  // Bluepad32 brake() = L2, throttle() = R2, 0..1023 (a little before the end stop)
#define PAD_TRIGGER_DEADZONE 0.05f  // below: released

inline float padRescale(float a, float dz) {     // |a| in [dz, 1] -> [0, 1], sign kept; 0 inside dz
  float m = fabsf(a);
  if (m < dz) return 0.0f;
  float r = (m - dz) / (1.0f - dz);
  if (r > 1.0f) r = 1.0f;
  return a < 0 ? -r : r;
}

// ax, ay: raw Bluepad32 axes (axisY < 0 = stick pushed up).
// fwdMax, backMax: speed at full stick [m/s]; fwdMin: slowest forward walk (the firmware changes them
// with the body height and the higher steps).
inline void padToCommand(int32_t ax, int32_t ay, float &vx, float &kappa,
                         float fwdMax = PAD_VX_FWD_MAX, float backMax = PAD_VX_BACK_MAX,
                         float fwdMin = PAD_VX_MIN) {
  float x = ax / PAD_AXIS_FULL, y = -ay / PAD_AXIS_FULL;
  float ry = padRescale(y, PAD_DEADZONE);
  if (ry > 0) vx = fwdMin + ry * (fwdMax - fwdMin);
  else if (ry < 0) vx = -(PAD_VX_MIN + (-ry) * (backMax - PAD_VX_MIN));
  else vx = 0.0f;
  kappa = -padRescale(x, PAD_CURV_DEADZONE) * PAD_CURV_MAX;
}

#define PAD_SPIN_DEADZONE 0.30f   // |x| below: no turning on the spot
#define PAD_SPIN_BACK 0.35f       // stick sideways and only slightly back: still on the spot, or the turn would flip its direction
// v as padToCommand; turn: curvature [1/m], or with v = 0 the yaw rate on the spot [rad/s] (0 = stand).
// limit(v): highest yaw rate at this speed [rad/s]; spinMin: slowest turn on the spot.
template <class Limit>
inline void padToTurn(int32_t ax, int32_t ay, float &v, float &turn, float fwdMax, float backMax, float fwdMin, float spinMin, Limit limit) {
  padToCommand(ax, ay, v, turn, fwdMax, backMax, fwdMin);
  float x = ax / PAD_AXIS_FULL, s = padRescale(x, PAD_SPIN_DEADZONE);
  if (s != 0 && ay / PAD_AXIS_FULL < PAD_SPIN_BACK && v <= 0) v = 0.0f;
  if (v == 0) {
    float top = limit(0.0f), m = fabsf(s);
    turn = m > 0 ? spinMin + m * sqrtf(m) * (top - spinMin) : 0.0f;
    if (x > 0) turn = -turn;
    return;
  }
  float c = padRescale(x, PAD_CURV_DEADZONE), m = fabsf(c);
  turn = (c > 0 ? -1.0f : 1.0f) * m * sqrtf(m) * limit(v) / fabsf(v);
}

// raw Bluepad32 trigger -> 0 (released) .. 1 (fully pulled).
inline float padTrigger(int32_t raw) {
  if (raw < 0) raw = 0;
  return padRescale(raw / PAD_TRIGGER_FULL, PAD_TRIGGER_DEADZONE);
}
