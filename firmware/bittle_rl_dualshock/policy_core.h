// Pure policy math of the Bittle RL firmware -- no Arduino dependencies, so the very same code
// is compiled on the host by tests/test_firmware_core.py (g++) and checked against the sim.
// Python reference: bittle_rl_controller/firmware_model.py. policy.bin layout: bittle_rl_controller/export.py.
#pragma once
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifndef POLICY_IK
#define PC_OBS 32                 // observation size the firmware builds (30 + speed command)
#define PC_NOUT 8                 // policy outputs (means) = joint actions
#else
// action_space "ik" (bittle_rl_controller/ik_gait_gen.py, fork bittle_rl_controller_ik): the policy
// outputs 7 gait parameters; the IK layer below turns them into the 8 joint targets. Obs: the
// 'last action' slot holds the applied parameters (7, normalised) + gait phase (sin, cos) -> 33.
#if defined(IK_GAIT_FAMILY)
// + gait family (needs IK_PHASE_SHIFT_ON): 9 gait
// parameters (+ swing fraction s, rear lag lam) + 4 phase shifts = 13 outputs; obs [22:31] params,
// [31:33] phase sin/cos, [33:37] shifts, command [37:39].
#ifndef IK_PHASE_SHIFT_ON
#error "IK_GAIT_FAMILY needs IK_PHASE_SHIFT_ON"
#endif
#if defined(IK_LIFT_MAX_CM) && !defined(IK_DROP_MAX_CM)
#error "IK_LIFT_MAX_CM needs IK_DROP_MAX_CM"
#endif
// IK_LEAN 1 / 2 (model.ik_lean): + lean forward/backward [, + lean sideways] as gait parameters 9 [, 10]:
// every index after the parameter block moves by IK_LEAN (obs and outputs).
#ifndef IK_LEAN
#define IK_LEAN 0
#endif
#if IK_LEAN < 0 || IK_LEAN > 2
#error "IK_LEAN must be 0, 1 or 2"
#endif
// IK_PAWS (model.ik_mode "paws"): 12 outputs: 4 x paw forward, 4 x paw up, 4 x phase shift; the gait itself comes from
// the command alone. Obs [22:30] the applied paw corrections instead of the 9 parameters, all after them one earlier.
#if defined(IK_PAWS)
#if IK_LEAN
#error "IK_PAWS has no lean outputs"
#endif
#if !defined(IK_LIFT_MAX_CM)
#error "IK_PAWS needs IK_DROP_MAX_CM and IK_LIFT_MAX_CM"
#endif
#if !defined(IK_PAW_RANGE_CM) || !defined(IK_PAW_RATE_S) || !defined(IK_SWING_H_FRONT) || !defined(IK_SWING_H_REAR)
#error "IK_PAWS needs IK_PAW_RANGE_CM, IK_PAW_RATE_S, IK_SWING_H_FRONT and IK_SWING_H_REAR"
#endif
#ifdef IK_LEG_CLOCKS              // model.ik_leg_clocks: every leg has its own clock, up to this share faster or slower than the gait; the
#ifdef IK_RHYTHM                  // phase outputs are their speeds. Obs [32:36] sin, [36:40] cos of every leg's phase instead of the shifts
#error "IK_LEG_CLOCKS with IK_RHYTHM is not implemented"
#endif
#define PC_OBS 44
#define PC_NOUT 12
#elif defined(IK_RHYTHM)          // model.ik_rhythm: one more output (the rhythm of all legs), the applied cycle time at obs [36]
#define PC_OBS 41
#define PC_NOUT 13
#else
#define PC_OBS 40                 // phase at [30:32], shifts [32:36], body height [36], higher steps [37], command [38:40]
#define PC_NOUT 12
#endif
#else
#if defined(IK_LIFT_MAX_CM)
#define PC_OBS (41 + IK_LEAN)     // + body height at [37], higher steps (applied lift / IK_LIFT_MAX_CM) at [38], command [39:41]
#elif defined(IK_DROP_MAX_CM)
#define PC_OBS (40 + IK_LEAN)     // + body height (applied drop / IK_DROP_MAX_CM) at [37], command [38:40]
#else
#define PC_OBS (39 + IK_LEAN)
#endif
#define PC_NOUT (13 + IK_LEAN)
#endif
#elif !defined(IK_PHASE_SHIFT_ON)
#define PC_OBS 33
#define PC_NOUT 7
#else
// + per-leg phase shifts (model.ik_phase_shift): 4 more outputs, the
// applied shifts (/ IK_PHASE_SHIFT) in obs[31:35], command in [35:37].
#define PC_OBS 37
#define PC_NOUT 11
#endif
#endif
#ifdef IK_PAWS
// policy.bin version 3: the weights of one neuron next to each other (W[j*in+i]), last layer = the outputs only
#define PC_FORMAT 3
#define PC_FORMAT_ERR "unsupported format version (firmware reads v3)"
#define PC_LAST_LAYER(nAct) (nAct)
#else
// version 2: W[i*out+j], last layer twice as wide (brax's layout: the second half is the training noise, unused)
#define PC_FORMAT 2
#define PC_FORMAT_ERR "unsupported format version (firmware reads v2)"
#define PC_LAST_LAYER(nAct) (2 * (nAct))
#endif
#define CMD_OBS_SCALE 0.1f        // obs[PC_OBS-2] = vx_cmd / CMD_OBS_SCALE (= config command.obs_scale)
#define YAW_OBS_SCALE 0.25f       // obs[PC_OBS-1] = yaw rate cmd / YAW_OBS_SCALE (= command.yaw_obs_scale)
#define PC_ACT 8                  // walking joints (joint-space actions / targets)
#define POLICY_MAX_LAYERS 8
#define POLICY_MAX_WIDTH 128      // scratch buffer size for hidden activations

struct PolicyCfg {
  char name[32];
  bool fromFlash;
  int nLayers, layerIn[POLICY_MAX_LAYERS], layerOut[POLICY_MAX_LAYERS];
  const float *W[POLICY_MAX_LAYERS], *B[POLICY_MAX_LAYERS];
  float defaultDeg[8], rangeDeg[8], minDeg[8], maxDeg[8], boundDeg, angFactor, jointVelMax;
  float kp, forceRange, damping, frictionLoss, dt, inertia[8];
  int nFrames;
  int nTest;
  const float *testObs, *testAct;
};

// ---------------------------------------------------------------- CRC32 (= Python zlib.crc32)
inline uint32_t crc32Update(uint32_t crc, const uint8_t *buf, size_t len) {
  crc = ~crc;
  for (size_t i = 0; i < len; i++) {
    crc ^= buf[i];
    for (int k = 0; k < 8; k++) crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u)));
  }
  return ~crc;
}

// ---------------------------------------------------------------- policy.bin parser
// On success `out` points into `blob` (keep it allocated). Returns an error string or nullptr.
inline const char *parsePolicyBlob(const uint8_t *blob, size_t len, PolicyCfg &out) {
  if (len < 64) return "too short";
  uint32_t crcStored;
  memcpy(&crcStored, blob + len - 4, 4);
  if (crc32Update(0, blob, len - 4) != crcStored) return "CRC mismatch";
  if (memcmp(blob, "BRLP", 4) != 0) return "bad magic";
  size_t off = 4;
  auto u16 = [&]() { uint16_t v; memcpy(&v, blob + off, 2); off += 2; return (int)v; };
  auto u32 = [&]() { uint32_t v; memcpy(&v, blob + off, 4); off += 4; return (int)v; };
  auto f32 = [&]() { float v; memcpy(&v, blob + off, 4); off += 4; return v; };
  int version = u16(), nObs = u16(), nAct = u16(), nLayers = u16();
  if (version != PC_FORMAT) return PC_FORMAT_ERR;
  if (nObs != PC_OBS) return "obs size differs from firmware (body height / higher steps: flash a matching policy header once)";
  if (nAct != PC_NOUT) return "act size differs from firmware";
  if (nLayers < 1 || nLayers > POLICY_MAX_LAYERS) return "bad layer count";
  out.nLayers = nLayers;
  for (int k = 0; k < nLayers; k++) out.layerIn[k] = u32();
  for (int k = 0; k < nLayers; k++) out.layerOut[k] = u32();
  if (out.layerIn[0] != nObs || out.layerOut[nLayers - 1] != PC_LAST_LAYER(nAct)) return "bad in/out layer";
  for (int k = 0; k < nLayers; k++) {
    if (out.layerOut[k] > POLICY_MAX_WIDTH) return "layer wider than scratch buffer";
    if (k > 0 && out.layerIn[k] != out.layerOut[k - 1]) return "layers do not chain";
  }
  for (int i = 0; i < 8; i++) out.defaultDeg[i] = f32();
  for (int i = 0; i < 8; i++) out.rangeDeg[i] = f32();
  for (int i = 0; i < 8; i++) out.minDeg[i] = f32();
  for (int i = 0; i < 8; i++) out.maxDeg[i] = f32();
  out.boundDeg = f32(); out.angFactor = f32(); out.jointVelMax = f32(); out.kp = f32();
  out.forceRange = f32(); out.damping = f32(); out.frictionLoss = f32(); out.dt = f32();
  out.nFrames = u32();
  for (int i = 0; i < 8; i++) out.inertia[i] = f32();
  memcpy(out.name, blob + off, 32); out.name[31] = 0; off += 32;
  out.nTest = u32();
  for (int k = 0; k < nLayers; k++) {
    size_t wBytes = (size_t)out.layerIn[k] * out.layerOut[k] * 4, bBytes = (size_t)out.layerOut[k] * 4;
    if (off + wBytes + bBytes > len - 4) return "truncated weights";
    out.W[k] = (const float *)(blob + off); off += wBytes;
    out.B[k] = (const float *)(blob + off); off += bBytes;
  }
  size_t tBytes = (size_t)out.nTest * (nObs + nAct) * 4;
  if (off + tBytes != len - 4) return "size mismatch";
  out.testObs = (const float *)(blob + off); off += (size_t)out.nTest * nObs * 4;
  out.testAct = (const float *)(blob + off);
  out.fromFlash = true;
  return nullptr;
}

// ---------------------------------------------------------------- MLP
// leaky_relu(0.01) on hidden layers; first PC_ACT outputs of the last layer are the Gaussian
// mean -> tanh = deterministic brax action.
#ifdef IK_PAWS
// Version 3: straight through the weights, about 3 times faster (64 instead of 185 thousand instructions).
__attribute__((optimize("O3", "unroll-loops")))
inline void mlpForward(const PolicyCfg &p, const float *obs, float *action) {
  static float buf0[POLICY_MAX_WIDTH], buf1[POLICY_MAX_WIDTH];
  const float *input = obs;
  float *output = buf0;
  for (int layer = 0; layer < p.nLayers; layer++) {
    int in_size = p.layerIn[layer], out_size = p.layerOut[layer];
    output = (layer % 2 == 0) ? buf0 : buf1;
    const float *w = p.W[layer], *B = p.B[layer];
    bool last = (layer == p.nLayers - 1);
    for (int j = 0; j < out_size; j++) {
      float sum = B[j];
      for (int i = 0; i < in_size; i++) sum += input[i] * *w++;
      output[j] = last ? sum : ((sum > 0) ? sum : 0.01f * sum);
    }
    input = output;
  }
  for (int i = 0; i < PC_NOUT; i++) action[i] = tanhf(output[i]);
}
#else
inline void mlpForward(const PolicyCfg &p, const float *obs, float *action) {
  static float buf0[POLICY_MAX_WIDTH], buf1[POLICY_MAX_WIDTH];
  const float *input = obs;
  float *output = buf0;
  for (int layer = 0; layer < p.nLayers; layer++) {
    int in_size = p.layerIn[layer], out_size = p.layerOut[layer];
    output = (layer % 2 == 0) ? buf0 : buf1;
    const float *W = p.W[layer], *B = p.B[layer];
    bool last = (layer == p.nLayers - 1);
    for (int j = 0; j < out_size; j++) {
      float sum = B[j];
      for (int i = 0; i < in_size; i++) sum += input[i] * W[i * out_size + j];
      output[j] = last ? sum : ((sum > 0) ? sum : 0.01f * sum);
    }
    input = output;
  }
  for (int i = 0; i < PC_NOUT; i++) action[i] = tanhf(output[i]);
}
#endif

// env.step: joint target = clip(default + action * range, +-bound), then the per-joint
// mechanical limits (front shoulders max 80 deg)   [degrees]
inline void actionToTargets(const PolicyCfg &p, const float *action, float *deg) {
  for (int i = 0; i < PC_ACT; i++) {
    float d = p.defaultDeg[i] + action[i] * p.rangeDeg[i];
    if (d > p.boundDeg) d = p.boundDeg;
    if (d < -p.boundDeg) d = -p.boundDeg;
    if (d > p.maxDeg[i]) d = p.maxDeg[i];
    if (d < p.minDeg[i]) d = p.minDeg[i];
    deg[i] = d;
  }
}

// ---------------------------------------------------------------- SimActuator
// Load-free model of the MuJoCo position actuator (Euler integrator: damping implicit,
// frictionloss opposes but cannot reverse motion). Gives obs[14:22] = joint velocity.
struct SimActuator {
  const PolicyCfg *cfg;
  float pos[PC_ACT];      // rad
  float vel[PC_ACT];      // rad/s
  float velFilt[PC_ACT];  // unused, kept for the diagnostic commands
  explicit SimActuator(const PolicyCfg *c) : cfg(c) {}

  void reset(const float *startDeg = nullptr) {      // nullptr: the default stance
    for (int i = 0; i < PC_ACT; i++) {
      pos[i] = (startDeg ? startDeg[i] : cfg->defaultDeg[i]) * 0.017453293f;
      vel[i] = 0; velFilt[i] = 0;
    }
  }
  void step(const float target_deg[PC_ACT]) {
    const PolicyCfg &p = *cfg;
    for (int i = 0; i < PC_ACT; i++) {
      float target = target_deg[i] * 0.017453293f;
      float I = p.inertia[i];
      float dvFric = p.dt * p.frictionLoss / I;
      float dampDiv = 1.0f + p.dt * p.damping / I;
      for (int s = 0; s < p.nFrames; s++) {
        float force = p.kp * (target - pos[i]);
        if (force > p.forceRange) force = p.forceRange;
        if (force < -p.forceRange) force = -p.forceRange;
        float v = vel[i] + p.dt * force / I;
        if (v > dvFric) v -= dvFric;
        else if (v < -dvFric) v += dvFric;
        else v = 0.0f;
        vel[i] = v / dampDiv;
        pos[i] += p.dt * vel[i];
      }
    }
  }
  float getVelNorm(int i) const {
    float v = vel[i] / cfg->jointVelMax;
    return v > 1.0f ? 1.0f : (v < -1.0f ? -1.0f : v);
  }
};

// ---------------------------------------------------------------- quaternions (w,x,y,z)
inline void quatMul(const float a[4], const float b[4], float out[4]) {
  out[0] = a[0]*b[0] - a[1]*b[1] - a[2]*b[2] - a[3]*b[3];
  out[1] = a[0]*b[1] + a[1]*b[0] + a[2]*b[3] - a[3]*b[2];
  out[2] = a[0]*b[2] - a[1]*b[3] + a[2]*b[0] + a[3]*b[1];
  out[3] = a[0]*b[3] + a[1]*b[2] - a[2]*b[1] + a[3]*b[0];
}
inline void quatYawOnly(const float q[4], float out[4]) {
  float yaw = atan2f(2.0f*(q[0]*q[3] + q[1]*q[2]), 1.0f - 2.0f*(q[2]*q[2] + q[3]*q[3]));
  out[0] = cosf(yaw * 0.5f); out[1] = 0; out[2] = 0; out[3] = sinf(yaw * 0.5f);
}
// Heading reference (w, 0, 0, z) advanced by omega * dt about the vertical (env: psi_ref += omega*dt).
inline void quatYawStep(float yRef[4], float omega, float dt) {
  float psi = 2.0f * atan2f(yRef[3], yRef[0]) + omega * dt;
  yRef[0] = cosf(0.5f * psi); yRef[1] = 0; yRef[2] = 0; yRef[3] = sinf(0.5f * psi);
}
// Anti-wind-up of the heading reference: keep it within +-maxErr [rad] of the measured heading
// (qMj, MuJoCo axes). When the robot turns slower than commanded, the reference waits instead of
// running away -- a large heading error is a state the policy never saw in training.
inline void yawRefLimit(float yRef[4], const float qMj[4], float maxErr) {
  float psiRef = 2.0f * atan2f(yRef[3], yRef[0]);
  float psiImu = atan2f(2.0f*(qMj[0]*qMj[3] + qMj[1]*qMj[2]), 1.0f - 2.0f*(qMj[2]*qMj[2] + qMj[3]*qMj[3]));
  float e = atan2f(sinf(psiRef - psiImu), cosf(psiRef - psiImu));
  if (e > maxErr) e = maxErr;
  if (e < -maxErr) e = -maxErr;
  float psi = psiImu + e;
  yRef[0] = cosf(0.5f * psi); yRef[1] = 0; yRef[2] = 0; yRef[3] = sinf(0.5f * psi);
}
inline void quatRemoveYaw(const float q[4], const float yRef[4], float out[4]) {
  float yInv[4] = {yRef[0], 0, 0, -yRef[3]};
  quatMul(yInv, q, out);
}
// v' = v + w*t + qv x t,  t = 2 qv x v
inline void quatRotate(const float q[4], const float v[3], float out[3]) {
  float t0 = 2.0f * (q[2]*v[2] - q[3]*v[1]);
  float t1 = 2.0f * (q[3]*v[0] - q[1]*v[2]);
  float t2 = 2.0f * (q[1]*v[1] - q[2]*v[0]);
  out[0] = v[0] + q[0]*t0 + (q[2]*t2 - q[3]*t1);
  out[1] = v[1] + q[0]*t1 + (q[3]*t0 - q[1]*t2);
  out[2] = v[2] + q[0]*t2 + (q[1]*t1 - q[2]*t0);
}

// ---------------------------------------------------------------- observation
// Exactly as bittle_rl_controller/env.py builds it (reference: firmware_model.imu_obs / joint_angle_obs):
//   [0:4]   orientation relative to the heading at policy start (MuJoCo axes), w >= 0
//   [4:6]   roll/pitch rate in that heading-referenced WORLD frame (env: cvel[body,:3]) =
//           body-frame gyro rotated by q_rel, * angFactor, clipped to [-1,1]
//   [6:14]  commanded joint angle of the last action (bound-clipped), normalised
//   [14:22] SimActuator joint velocity / jointVelMax
//   [22:30] last action
//   [30:32] joystick command: vx_cmd / CMD_OBS_SCALE, yaw rate / YAW_OBS_SCALE (cmd[1] in rad/s)
// yawRef is the heading reference: fixed at G start, advanced by quatYawStep with the
// commanded yaw rate every control step on curves (env psi_ref).
// qMj: IMU orientation in MuJoCo axes; wBody: body-frame gyro in MuJoCo axes [rad/s].
// obs[0:22] (shared by joint and IK policies); lastAction = joint-space action (8).
inline void buildObsHead(const PolicyCfg &p, const float qMj[4], const float yawRef[4],
                         const float wBody[3], const float lastAction[PC_ACT],
                         const SimActuator &sim, float *obs) {
  float qrel[4];
  quatRemoveYaw(qMj, yawRef, qrel);
  if (qrel[0] < 0) { for (int k = 0; k < 4; k++) qrel[k] = -qrel[k]; }
  for (int k = 0; k < 4; k++) obs[k] = qrel[k];

  float ww[3];
  quatRotate(qrel, wBody, ww);
  for (int k = 0; k < 2; k++) {
    float w = ww[k] * p.angFactor;
    obs[4 + k] = w > 1.0f ? 1.0f : (w < -1.0f ? -1.0f : w);
  }
  float deg[PC_ACT];
  actionToTargets(p, lastAction, deg);
  for (int i = 0; i < PC_ACT; i++) obs[6 + i] = (deg[i] - p.defaultDeg[i]) / p.rangeDeg[i];
  for (int i = 0; i < PC_ACT; i++) obs[14 + i] = sim.getVelNorm(i);
}

// Joint-space policy (32): + [22:30] last action, [30:32] command.
inline void buildObsCore(const PolicyCfg &p, const float qMj[4], const float yawRef[4],
                         const float wBody[3], const float lastAction[PC_ACT],
                         const SimActuator &sim, const float cmd[2], float *obs) {
  buildObsHead(p, qMj, yawRef, wBody, lastAction, sim, obs);
  for (int i = 0; i < PC_ACT; i++) obs[22 + i] = lastAction[i];
  obs[30] = cmd[0] / CMD_OBS_SCALE;
  obs[31] = cmd[1] / YAW_OBS_SCALE;
}

// ---------------------------------------------------------------- IK gait (action_space "ik")
// C++ twin of bittle_rl_controller/ik_gait_gen.py (feed-forward variant):
// phase oscillator + the user's buildGait foot path + analytic 2-link IK. All lengths in cm.
// Checked against the env step by step by tests/test_firmware_ik.py (g++ harness).
static const float IK_UPPER = 4.5f, IK_LOWER = 5.0f;              // kinematics_bittle.py links
#ifndef IK_GAIT_FAMILY
#define IK_NPAR 7
static const float IK_LO[IK_NPAR] = {-4.0f, -4.0f, -4.0f, -4.0f, 0.0f, 0.0f, 1.0f};   // PARAM_LO
static const float IK_HI[IK_NPAR] = {4.0f, 4.0f, 4.0f, 4.0f, 1.5f, 2.5f, 2.5f};       // PARAM_HI
static const float IK_RES[IK_NPAR] = {2.0f, 2.0f, 2.0f, 2.0f, 0.75f, 1.25f, 0.5f};    // RESIDUAL
#else
// gait family: + s (swing fraction), lam (rear lag); T down to 0.4 s, T correction relative (+-30 %)
// + lean (ik_gait_gen LEAN_*): lean_fwd [cm] = all stance centres x - lean_fwd (+-1.5), lean_side [cm] =
// stance heights left - lean_side, right + lean_side (+-1.0); feed-forward 0, correction = the full range.
#define IK_NPAR (9 + IK_LEAN)
#if IK_LEAN == 2
#define IK_LEAN_LO , -1.5f, -1.0f
#define IK_LEAN_HI , 1.5f, 1.0f
#elif IK_LEAN == 1
#define IK_LEAN_LO , -1.5f
#define IK_LEAN_HI , 1.5f
#else
#define IK_LEAN_LO
#define IK_LEAN_HI
#endif
static const float IK_LO[IK_NPAR] = {-4.0f, -4.0f, -4.0f, -4.0f, 0.0f, 0.0f, 0.4f, 0.2f, 0.25f IK_LEAN_LO};  // PARAM_LO_GF
static const float IK_HI[IK_NPAR] = {4.0f, 4.0f, 4.0f, 4.0f, 1.5f, 2.5f, 2.5f, 0.5f, 0.5f IK_LEAN_HI};      // PARAM_HI_GF
static const float IK_RES[IK_NPAR] = {2.0f, 2.0f, 2.0f, 2.0f, 0.75f, 1.25f, 0.3f, 0.25f, 0.25f IK_LEAN_HI}; // RESIDUAL_GF
static const float IK_S_FF = 0.25f, IK_LAM_FF = 0.25f, IK_GF_RATE_S_PATTERN = 1.0f;
#ifndef IK_S_MIN
#define IK_S_MIN 0.2f   // lowest swing fraction (model.ik_swing_min); only the residual clip uses it
#endif
#endif
static const float IK_K_SPEED = 0.0265f, IK_KAPPA_PIVOT = 4.5f, IK_TURN_ARM = 0.1325f, IK_FF_T = 1.5f, IK_FF_L_OUT_MAX = 3.5f;
#ifndef IK_LAG                     // model.ik_lag, ik_lag_gain: the basic gait without R2
#define IK_LAG 0.25f
#define IK_LAG_GAIN 1.0f
#endif
static const float IK_FF_H_FRONT = 0.5f, IK_FF_H_REAR = 2.0f;
static const float IK_DIR_L0 = 1.0f, IK_DIR_RATE_S = 0.5f;
static const float IK_PI = 3.14159265358979f;
// Lowered body (command.drop_max_cm, L2 trigger), per cm of drop: paws forward front / rear, flatter
// rear swing; the applied drop moves through its full range in IK_DROP_RATE_S (ik_gait_gen DROP_*).
static const float IK_DROP_SHIFT_F = 1.0f, IK_DROP_SHIFT_R = 0.25f, IK_DROP_H_REAR = 0.25f, IK_DROP_RATE_S = 0.3f;
// Higher steps (command.lift_max_cm, R2 trigger), per cm of lift: extra swing height front / rear, cap of
// the rear swing [cm]; full range in IK_LIFT_RATE_S (ik_gait_gen LIFT_*).
static const float IK_LIFT_F = 1.0f, IK_LIFT_R = 0.75f, IK_LIFT_H_REAR_MAX = 2.7f, IK_LIFT_RATE_S = 0.3f;

struct IkState {
  float params[IK_NPAR];   // applied gait parameters: L LF RF LB RB [cm], H front, H rear [cm], T [s]
  float phase;             // global gait phase [cycles, 0..1)
  float dir;               // walking direction -1..+1 (footfall order)
  float cx[4], ch[4];      // stance centre per leg (paw x, height relative to the joint) [cm]
  float drop;              // applied body drop below the default stance [cm] (0 without IK_DROP_MAX_CM)
  float lift;              // applied lift of the swinging paws [cm] (0 without IK_LIFT_MAX_CM)
  float dphi[4];           // applied per-leg phase shifts [cycles] (ik_phase_shift; 0 otherwise); IK_LEG_CLOCKS: -0.5 .. 0.5, any
#ifdef IK_PAWS
  float pawX[4], pawUp[4]; // applied paw corrections [cm]: forward, up (leg shorter), in the air and on the ground
#endif
#ifdef IK_AVERAGE
  float output[PC_NOUT];   // the last network output, clean: ikStep moves the paws with the mean of it and the new one
#endif
};

inline void ikFk(float q1, float q2, float &x, float &z) {
  x = IK_UPPER * cosf(q1) + IK_LOWER * cosf(q1 + q2);
  z = -(IK_UPPER * sinf(q1) + IK_LOWER * sinf(q1 + q2));
}
// Episode start (env reset): standing params (L = 0, H = 0, T = mid), phase 0, forward order.
// drop: start standing this much lower [cm]; lift: start with this much higher steps [cm].
inline void ikReset(IkState &s, const PolicyCfg &p, float drop = 0.0f, float lift = 0.0f) {
  s.drop = drop;
  s.lift = lift;
  for (int i = 0; i < 4; i++) s.params[i] = 0.0f;
  s.params[4] = 0.0f; s.params[5] = 0.0f; s.params[6] = 0.5f * (1.0f + 2.5f);   // T_MIN, T_MAX: 1.75 s
#ifdef IK_GAIT_FAMILY
  s.params[7] = IK_S_FF; s.params[8] = IK_LAM_FF;
  for (int i = 9; i < IK_NPAR; i++) s.params[i] = 0.0f;   // no lean
#endif
  s.phase = 0.0f; s.dir = 1.0f;
  for (int k = 0; k < 4; k++) s.dphi[k] = 0.0f;
#ifdef IK_PAWS
  for (int k = 0; k < 4; k++) s.pawX[k] = s.pawUp[k] = 0.0f;
#endif
#ifdef IK_AVERAGE
  for (int i = 0; i < PC_NOUT; i++) s.output[i] = 0.0f;
#endif
  for (int k = 0; k < 4; k++) {
    float x, z;
    ikFk((p.defaultDeg[2 * k] + 90.0f) * 0.017453293f, (p.defaultDeg[2 * k + 1] - 90.0f) * 0.017453293f, x, z);
    s.cx[k] = x; s.ch[k] = -z;
  }
}
// Highest turning command [rad/s]: yawMax on the spot, less with the speed; with full lift only liftFactor of it (yaw_limit).
inline float yawLimit(float v, float yawMax, float perV, float liftFraction, float liftFactor) {
  float f = liftFraction < 0 ? 0.0f : (liftFraction > 1 ? 1.0f : liftFraction), w = yawMax - perV * fabsf(v);
  return (w > 0 ? w : 0.0f) * (1.0f - (1.0f - liftFactor) * f);
}
// The user's gait for the command: v [m/s], yaw rate [rad/s] -> 7 params (feedforward_params).
// lag, gain: hind leg behind the front leg of its side [cycles] and the way per cycle it gives (feedforward_params).
inline void ikFeedforward(float v, float yaw, float out[IK_NPAR], float lag = 0.25f, float gain = 1.0f) {
  float av = fabsf(v), sgn = v < 0 ? -1.0f : 1.0f;
  float kappa = av > 1e-4f ? yaw / v : 0.0f;
  float r = 1.0f - fabsf(kappa) / IK_KAPPA_PIVOT;
  r = r < 0 ? 0 : (r > 1 ? 1 : r);
  float lMeanMax = IK_FF_L_OUT_MAX * (1.0f + r) / 2.0f;
  float kSpeed = v > 0 ? IK_K_SPEED * (1.0f + (gain - 1.0f) * r) : IK_K_SPEED;
  float T = lMeanMax * kSpeed / (av > 1e-4f ? av : 1e-4f);
  T = T < IK_LO[6] ? IK_LO[6] : (T > IK_FF_T ? IK_FF_T : T);
  float lMean = av * T / kSpeed;
  float outer = 2.0f * lMean / (1.0f + r), inner = 2.0f * lMean * r / (1.0f + r);
  if (fabsf(yaw) > IK_KAPPA_PIVOT * av + 1e-6f) {          // tight turn or on the spot: the inner side steps backward
    float d = IK_TURN_ARM * fabsf(yaw) + (1.0f - IK_KAPPA_PIVOT * IK_TURN_ARM) * av;
    T = IK_FF_L_OUT_MAX * IK_K_SPEED / (av + d > 1e-4f ? av + d : 1e-4f);
    T = T < IK_LO[6] ? IK_LO[6] : (T > IK_FF_T ? IK_FF_T : T);
    outer = (av + d) * T / IK_K_SPEED; inner = (av - d) * T / IK_K_SPEED;
  }
  bool toLeft = av > 1e-4f ? kappa > 0 : yaw > 0;
  float left = toLeft ? inner : outer, right = toLeft ? outer : inner;
  out[0] = sgn * left; out[1] = sgn * right; out[2] = sgn * left; out[3] = sgn * right;
  out[4] = IK_FF_H_FRONT; out[5] = IK_FF_H_REAR; out[6] = T;
#ifdef IK_GAIT_FAMILY
  out[7] = IK_S_FF; out[8] = lag;
  for (int i = 9; i < IK_NPAR; i++) out[i] = 0.0f;        // lean: feed-forward 0
#endif
}
// buildGait: leg phase -> (lon, ver); swing 1/4 cycle, sweep 3/4.
inline void ikGaitPath(float ph, float &lon, float &ver) {
  float th = 2.0f * IK_PI * (ph - floorf(ph));
  if (th <= IK_PI / 2) { lon = -cosf(2.0f * th); ver = sinf(2.0f * th); }
  else { lon = cosf(2.0f / 3.0f * (th - IK_PI / 2)); ver = 0.0f; }
}
// gait_path_s: swing fraction sw (sw = 0.25: ikGaitPath).
inline void ikGaitPathS(float ph, float sw, float &lon, float &ver) {
  float p = ph - floorf(ph);
  if (p <= sw) { float a = IK_PI * p / sw; lon = -cosf(a); ver = sinf(a); }
  else { lon = cosf(IK_PI * (p - sw) / (1.0f - sw)); ver = 0.0f; }
}
inline void ikTwoLink(float dx, float dz, float &q1, float &q2) {
  float d = sqrtf(dx * dx + dz * dz);
  if (d < 1e-6f) d = 1e-6f;
  float theta = atan2f(-dz, dx);
  float ca = (IK_UPPER * IK_UPPER + d * d - IK_LOWER * IK_LOWER) / (2.0f * IK_UPPER * d);
  float cb = (IK_UPPER * IK_UPPER + IK_LOWER * IK_LOWER - d * d) / (2.0f * IK_UPPER * IK_LOWER);
  ca = ca < -1 ? -1 : (ca > 1 ? 1 : ca);
  cb = cb < -1 ? -1 : (cb > 1 ? 1 : cb);
  q1 = theta + acosf(ca);
  q2 = -(IK_PI - acosf(cb));
}
// Stance centre of leg k with the body lowered by s.drop (ik_gait_gen.lowered_stance).
inline void ikCentre(const IkState &s, int k, float &x, float &h) {
  x = s.cx[k] + s.drop * (k < 2 ? IK_DROP_SHIFT_F : IK_DROP_SHIFT_R);
  h = s.ch[k] - s.drop;
}
// Joint angles [deg] of standing at the applied height (ik_gait_gen.stance_deg).
inline void ikStanceDeg(const IkState &s, float deg[PC_ACT]) {
  for (int k = 0; k < 4; k++) {
    float x, h, q1, q2;
    ikCentre(s, k, x, h);
    ikTwoLink(x, -h, q1, q2);
    deg[2 * k] = q1 * 57.29577951f - 90.0f;
    deg[2 * k + 1] = q2 * 57.29577951f + 90.0f;
  }
}
// The applied drop follows the trigger, rate-limited (ik_gait_gen.drop_step). Call once per control
// step, before the observation.
inline void ikDropStep(IkState &s, float target, float dropMax, float dt) {
  target = target < 0 ? 0 : (target > dropMax ? dropMax : target);
  float step = dropMax * dt / IK_DROP_RATE_S, d = target - s.drop;
  s.drop += d > step ? step : (d < -step ? -step : d);
}
// The applied lift follows the trigger, rate-limited (ik_gait_gen.lift_step). Crawling has priority:
// while the body is lowered at all, the paws go back to the normal swing. Call after ikDropStep.
inline void ikLiftStep(IkState &s, float target, float liftMax, float dt) {
  target = target < 0 || s.drop > 0 ? 0 : (target > liftMax ? liftMax : target);
  float step = liftMax * dt / IK_LIFT_RATE_S, d = target - s.lift;
  s.lift += d > step ? step : (d < -step ? -step : d);
}
#ifdef IK_PAWS
static const int IK_SHIFT_AT = 8;          // first phase shift in the policy outputs
// Swing height of leg k [cm] (ik_gait_gen.paw_mode_heights): its own height without lift, at full lift as the other policies.
inline float ikSwingHeight(const IkState &s, int k) {
  if (k < 2) {
    float more = IK_FF_H_FRONT + IK_LIFT_F * IK_LIFT_MAX_CM - IK_SWING_H_FRONT;
    return IK_SWING_H_FRONT * s.params[4] / IK_FF_H_FRONT + s.lift * (more > 0 ? more : 0.0f) / IK_LIFT_MAX_CM;
  }
  float h = IK_SWING_H_REAR * s.params[5] / IK_FF_H_REAR + IK_LIFT_R * s.lift;
  float top = IK_LIFT_H_REAR_MAX > IK_SWING_H_REAR ? IK_LIFT_H_REAR_MAX : IK_SWING_H_REAR;
  return h > top ? top : h;
}
// One paw correction moves toward a * IK_PAW_RANGE_CM, full range in IK_PAW_RATE_S (ik_gait_gen.correction_step).
inline void ikCorrection(float &c, float a, float dt) {
  a = a < -1 ? -1 : (a > 1 ? 1 : a);
  float step = 2.0f * IK_PAW_RANGE_CM * dt / IK_PAW_RATE_S, d = a * IK_PAW_RANGE_CM - c;
  c += d > step ? step : (d < -step ? -step : d);
}
#else
static const int IK_SHIFT_AT = IK_NPAR;
// Swing height of leg k [cm] (ik_gait_gen.swing_heights).
inline float ikSwingHeight(const IkState &s, int k) {
  if (k < 2) return s.params[4] + IK_LIFT_F * s.lift;
  float h = s.params[5] + IK_LIFT_R * s.lift;
  return h > IK_LIFT_H_REAR_MAX ? IK_LIFT_H_REAR_MAX : h;
}
#endif
// Phase of every leg against the gait [cycles]: footfall order (ik_gait_gen.gait_offsets) + its own shift.
inline void ikLegOffsets(const IkState &s, float off[4]) {
  float dc = s.dir < -1 ? -1 : (s.dir > 1 ? 1 : s.dir);
#ifdef IK_GAIT_FAMILY
  float lag = s.params[8] + 0.5f * (1.0f - dc) * (1.0f - 2.0f * s.params[8]);   // rear_lag(dir, lam)
  off[0] = 0.5f; off[1] = 0.0f; off[2] = 0.5f + lag; off[3] = lag;
#else
  off[0] = 0.5f; off[1] = 0.0f; off[2] = 0.5f + 0.25f * dc; off[3] = 0.5f - 0.25f * dc;   // walk_offsets(dir)
#endif
  for (int k = 0; k < 4; k++) off[k] += s.dphi[k];
}
// One control step (env.step, action_space "ik"): policy outputs a (tanh, 7 [+ 4 phase shifts if
// dphiMax > 0]) + command the policy saw -> rate-limited params -> phase / direction [-> shifts]
// -> foot path -> IK. Output: joint-space action (target - default) / range, unclipped
// (actionToTargets clips like the env).
inline void ikStep(IkState &s, const PolicyCfg &p, const float *a, const float cmd[2],
                   bool feedforward, float rateS, float jointAct[PC_ACT],
                   float dphiMax = 0.0f, float dphiRateS = 0.3f) {
  const float dt = p.dt * p.nFrames;
  float target[IK_NPAR];
#ifdef IK_AVERAGE                          // back and forth from step to step cancels out
  float mean[PC_NOUT];
  for (int i = 0; i < PC_NOUT; i++) { mean[i] = 0.5f * (a[i] + s.output[i]); s.output[i] = a[i]; }
  a = mean;
#endif
#ifdef IK_PAWS
  (void)feedforward;                       // the gait comes from the command alone; without R2 with its own lag
  float calm = 1.0f - s.lift / IK_LIFT_MAX_CM;
  ikFeedforward(cmd[0], cmd[1], target, IK_LAM_FF + (IK_LAG - IK_LAM_FF) * calm, 1.0f + (IK_LAG_GAIN - 1.0f) * calm);
  target[5] -= IK_DROP_H_REAR * s.drop;
#ifdef IK_RHYTHM                           // ik_gait_gen.rhythm
  {
    float slow = a[12] < -1 ? -1.0f : (a[12] > 1 ? 1.0f : a[12]);
    float T = target[6] * (1.0f + 0.4f * slow);
    T = T < IK_LO[6] ? IK_LO[6] : (T > IK_HI[6] ? IK_HI[6] : T);
    for (int k = 0; k < 4; k++) {
      float L = target[k] * (T / target[6]);
      target[k] = L < IK_LO[k] ? IK_LO[k] : (L > IK_HI[k] ? IK_HI[k] : L);
    }
    target[6] = T;
  }
#endif
  for (int k = 0; k < 4; k++) { ikCorrection(s.pawX[k], a[k], dt); ikCorrection(s.pawUp[k], a[4 + k], dt); }
#else
  if (feedforward) {
    ikFeedforward(cmd[0], cmd[1], target);
    target[5] -= IK_DROP_H_REAR * s.drop;
    for (int i = 0; i < IK_NPAR; i++) {
      float ai = a[i] < -1 ? -1 : (a[i] > 1 ? 1 : a[i]);
      float t = target[i] + ai * IK_RES[i];
#ifdef IK_GAIT_FAMILY
      if (i == 6) t = target[6] * (1.0f + ai * IK_RES[6]);   // cycle correction relative
#endif
      float lo = IK_LO[i];
#ifdef IK_GAIT_FAMILY
      if (i == 7) lo = IK_S_MIN;
#endif
      target[i] = t < lo ? lo : (t > IK_HI[i] ? IK_HI[i] : t);
    }
  } else {
    for (int i = 0; i < IK_NPAR; i++) {
      float ai = a[i] < -1 ? -1 : (a[i] > 1 ? 1 : a[i]);
      target[i] = IK_LO[i] + (ai + 1.0f) * 0.5f * (IK_HI[i] - IK_LO[i]);
    }
  }
#endif
  for (int i = 0; i < IK_NPAR; i++) {
#ifdef IK_GAIT_FAMILY
    float step = (IK_HI[i] - IK_LO[i]) * dt / (i == 7 || i == 8 ? IK_GF_RATE_S_PATTERN : rateS);
#else
    float step = (IK_HI[i] - IK_LO[i]) * dt / rateS;
#endif
    float d = target[i] - s.params[i];
    s.params[i] += d > step ? step : (d < -step ? -step : d);
  }
  s.phase += dt / s.params[6];
  s.phase -= floorf(s.phase);
  float dTarget = 0.25f * (s.params[0] + s.params[1] + s.params[2] + s.params[3]) / IK_DIR_L0;
  dTarget = dTarget < -1 ? -1 : (dTarget > 1 ? 1 : dTarget);
  float dStep = 2.0f * dt / IK_DIR_RATE_S, dd = dTarget - s.dir;
  s.dir += dd > dStep ? dStep : (dd < -dStep ? -dStep : dd);
#ifdef IK_LEG_CLOCKS
  (void)dphiMax; (void)dphiRateS;
  for (int k = 0; k < 4; k++) {            // a clock per leg: faster or slower than the gait
    float ak = a[IK_SHIFT_AT + k] < -1 ? -1 : (a[IK_SHIFT_AT + k] > 1 ? 1 : a[IK_SHIFT_AT + k]);
    float d = s.dphi[k] + IK_LEG_CLOCKS * ak * dt / s.params[6] + 0.5f;
    s.dphi[k] = d - floorf(d) - 0.5f;
  }
#else
  if (dphiMax > 0) {                       // per-leg phase shift: env residual_step + offsets
    float stepPh = 2.0f * dphiMax * dt / dphiRateS;
    for (int k = 0; k < 4; k++) {
      float ak = a[IK_SHIFT_AT + k] < -1 ? -1 : (a[IK_SHIFT_AT + k] > 1 ? 1 : a[IK_SHIFT_AT + k]);
      float d = ak * dphiMax - s.dphi[k];
      s.dphi[k] += d > stepPh ? stepPh : (d < -stepPh ? -stepPh : d);
    }
  }
#endif
  float off[4];
  ikLegOffsets(s, off);
  for (int k = 0; k < 4; k++) {
    float lon, ver;
#ifdef IK_GAIT_FAMILY
    ikGaitPathS(s.phase + off[k], s.params[7], lon, ver);
#else
    ikGaitPath(s.phase + off[k], lon, ver);
#endif
    float H = ikSwingHeight(s, k);
    float cx, ch;
    ikCentre(s, k, cx, ch);
#if defined(IK_GAIT_FAMILY) && IK_LEAN >= 1
    cx -= s.params[9];                                    // lean forward / backward
#endif
#if defined(IK_GAIT_FAMILY) && IK_LEAN >= 2
    ch -= (k % 2 == 0 ? 1.0f : -1.0f) * s.params[10];     // lean sideways: left legs (LF, LB) lower for +
#endif
    float x = cx + s.params[k] * lon;
    float h = ch - H * ver;
#ifdef IK_PAWS
    x += s.pawX[k];
    h -= s.pawUp[k];
#endif
    float q1, q2;
    ikTwoLink(x, -h, q1, q2);
    float up = q1 * 57.29577951f - 90.0f, lo = q2 * 57.29577951f + 90.0f;
    jointAct[2 * k] = (up - p.defaultDeg[2 * k]) / p.rangeDeg[2 * k];
    jointAct[2 * k + 1] = (lo - p.defaultDeg[2 * k + 1]) / p.rangeDeg[2 * k + 1];
  }
}
// IK policy obs (33): [0:22] head, [22:29] params normalised to [-1, 1], [29:31] phase sin/cos,
// [31:33] command. lastJointAct = the joint-space action of the last step (ikStep output).
// With phase shifts (dphiMax > 0): + [31:35] shifts / dphiMax, command at [35:37] (37).
inline void buildObsCoreIk(const PolicyCfg &p, const float qMj[4], const float yawRef[4],
                           const float wBody[3], const float lastJointAct[PC_ACT],
                           const SimActuator &sim, const IkState &s, const float cmd[2], float *obs,
                           float dphiMax = 0.0f) {
  buildObsHead(p, qMj, yawRef, wBody, lastJointAct, sim, obs);
#ifdef IK_PAWS
  for (int k = 0; k < 4; k++) { obs[22 + k] = s.pawX[k] / IK_PAW_RANGE_CM; obs[26 + k] = s.pawUp[k] / IK_PAW_RANGE_CM; }
  const int ph = 30;
#else
  for (int i = 0; i < IK_NPAR; i++) obs[22 + i] = 2.0f * (s.params[i] - IK_LO[i]) / (IK_HI[i] - IK_LO[i]) - 1.0f;
  const int ph = 22 + IK_NPAR;             // 29 (7 params) / 31 (gait family, 9)
#endif
  obs[ph] = sinf(2.0f * IK_PI * s.phase);
  obs[ph + 1] = cosf(2.0f * IK_PI * s.phase);
  int c = ph + 2;
#ifdef IK_LEG_CLOCKS
  (void)dphiMax;
  float off[4];
  ikLegOffsets(s, off);
  for (int k = 0; k < 4; k++) { float q = 2.0f * IK_PI * (s.phase + off[k]); obs[c + k] = sinf(q); obs[c + 4 + k] = cosf(q); }
  c += 8;
#else
  if (dphiMax > 0) { for (int k = 0; k < 4; k++) obs[ph + 2 + k] = s.dphi[k] / dphiMax; c = ph + 6; }
#endif
#ifdef IK_RHYTHM
  obs[c++] = 2.0f * (s.params[6] - IK_LO[6]) / (IK_HI[6] - IK_LO[6]) - 1.0f;
#endif
#ifdef IK_DROP_MAX_CM
  obs[c++] = s.drop / IK_DROP_MAX_CM;
#endif
#ifdef IK_LIFT_MAX_CM
  obs[c++] = s.lift / IK_LIFT_MAX_CM;
#endif
  obs[c] = cmd[0] / CMD_OBS_SCALE;
  obs[c + 1] = cmd[1] / YAW_OBS_SCALE;
}
