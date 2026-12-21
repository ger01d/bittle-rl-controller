// Servo speed test: "W <dof> <from> <to> <wait_ms>" = one step of ONE joint and ONE position reading after wait_ms.
// Pure parsing and limits, no Arduino: compiled on the host by tests/test_servo_speed.py.
#pragma once
#include <math.h>
#include <stdio.h>

#define SERVO_STEP_MAX_DEG 30.0f      // farthest from the zero pose
#define SERVO_STEP_MAX_WAIT_MS 300

struct ServoStep { int dof; float from, to; int waitMs; };

// Error text or nullptr. Everything outside the limits is refused, never clipped.
inline const char *parseServoStep(const char *args, ServoStep &s) {
  char extra;
  if (sscanf(args, "%d %f %f %d %c", &s.dof, &s.from, &s.to, &s.waitMs, &extra) != 4) return "needs: W <dof> <from> <to> <wait_ms>";
  if (s.dof < 8 || s.dof > 15) return "dof must be 8..15";
  if (!(fabsf(s.from) <= SERVO_STEP_MAX_DEG) || !(fabsf(s.to) <= SERVO_STEP_MAX_DEG)) return "angles must be within +-30 deg";
  if (s.waitMs < 0 || s.waitMs > SERVO_STEP_MAX_WAIT_MS) return "wait must be 0..300 ms";
  return nullptr;
}
