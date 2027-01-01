// bittle-rl-controller -- developer firmware (USB / Bluetooth serial, no gamepad).
// Same policy core as the DualShock firmware, plus: policy upload without reflashing (`U`),
// command programs and telemetry streaming for tools/robot.py (see docs/developer.md).
// IMU (MPU6050 DMP or ICM42670 Madgwick) + policy network + IK gait layer (policy_core.h) + servos.
// Third-party drivers (ESP32Servo, MPU6050/I2Cdev, ICM42670) are not part of this repository:
// run `python scripts/fetch_firmware_deps.py` once before compiling.

#include <Wire.h>
#include <Preferences.h>
#include "soc/soc.h"
#include "soc/rtc_cntl_reg.h"
#include "I2Cdev.h"
#include "MPU6050_6Axis_MotionApps_V6_12.h"
#include "petoi_icm42670p.h"
#include "ESP32Servo.h"
#include "BluetoothSerial.h"
#include "policy_weights.h"
#include <LittleFS.h>
#include "policy_core.h"
#include "policy_store.h"
#include "step_timing.h"
#ifdef IK_PAWS                       // the networks for rough ground; bittle_step keeps the sensor code tested on the robot
#include "imu_burst.h"
#endif
#include "servo_step.h"
#include "imu_filter.h"
#ifdef POLICY_IK
#ifdef IK_PHASE_SHIFT_ON
#define IK_DPHI_MAX IK_PHASE_SHIFT
#define IK_DPHI_RATE IK_PHASE_SHIFT_RATE_S
#else
#define IK_DPHI_MAX 0.0f
#define IK_DPHI_RATE 0.3f
#endif
#endif
#include "esp_sleep.h"
#include "driver/gpio.h"

// Servos are never switched off (see signalsLowForSleep); stops and 'c' ramp to the zero pose.
#define PARK_RAMP_MS 1000
void parkPose();                     // ramp to the zero pose and hold (defined near stopAutonomous)
void rampToZero(unsigned long ms);

// Declared up here: the Arduino preprocessor inserts auto-prototypes (e.g. `ImuType detectIMU();`)
// before the first function definition.
enum ImuType { IMU_NONE, IMU_MPU6050, IMU_ICM42670 };

// ============================================================
// Constants
// ============================================================
#define DOF         16
#define PWM_NUM     12
#define WALKING_DOF  8
#define SERVO_FREQ  240

// BiBoard V1.0 GPIO pins for Bittle
const uint8_t PWM_pin[PWM_NUM] = {
  18, 14,  5, 27,   // head/shoulder-roll (0-3)
  23,  4, 12, 33,   // shoulder (4-7)  — maps to DOF 8-11
  19, 15, 13, 32    // knee (8-11)     — maps to DOF 12-15
};

// Bittle servo configuration
int8_t middleShift[DOF]       = { 0,-90, 0, 0,  -45,-45,-45,-45,  55, 55,-55,-55,  -55,-55,-55,-55 };
int8_t rotationDirection[DOF] = { 1, -1,-1, 1,    1, -1,  1, -1,   1, -1, -1,  1,   -1,  1,  1, -1 };
int8_t servoCalib[DOF]        = { 0 };  // loaded from NVS

// Angle limits per joint (degrees)
int angleLimit[DOF][2] = {
  {-120,120}, {-85, 85}, {-120,120}, {-120,120},  // head (0-3)
  { -90, 60}, {-90, 60}, { -90, 90}, { -90, 90},  // shoulder (4-7) → DOF 8-11
  {-200, 80}, {-200,80}, { -80,200}, { -80,200},  // knee (8-11) → DOF 12-15
  { -80,200}, {-80,200}, { -80,200}, { -80,200}   // unused (12-15) but keep for indexing
};

// Servo model: P1S 290° range, 500-2500µs
#define SERVO_RANGE    290
#define SERVO_MIN_US   500
#define SERVO_MAX_US   2500

// ============================================================
// Globals
// ============================================================
Preferences config;
Servo servo[PWM_NUM];
float calibratedZeroPosition[DOF];
float currentAng[DOF] = { 0 };

SemaphoreHandle_t servoMutex = NULL;    // protects servo[] hw access between cores (head servos only now)

// Last time a command or control step touched the servos (kept for the G-mode bookkeeping).
// There is NO servo timeout any more: switching the servos off (detach) leaves the signal pins
// floating and the joints thrash (2026-12-11). The servos stay powered until power-off.
unsigned long lastCommandTime = 0;

// ============================================================
// Policy configuration (runtime): network + every constant of the observation/actuator
// model, taken from the trained run by bittle_rl_controller/export.py. Compiled in (policy_weights.h) or
// uploaded over USB / Bluetooth with the `U` command (policy_store.h). Python reference of all math
// below: bittle_rl_controller/firmware_model.py (tests/test_export.py checks it against the sim).
// ============================================================
static const int SERVO_MAP[8] = {8, 12, 9, 13, 11, 15, 10, 14};
PolicyCfg pol;                     // active policy (types and math: policy_core.h)
PolicyStore policyStore;           // uploaded policies in flash (policy_store.h)
PolicyRam policyRam;               // copy of a small network's weights in RAM
StepTiming timing;                 // measured computing times (step_timing.h)
static_assert(POLICY_OBS_SIZE == PC_OBS && POLICY_ACT_SIZE == PC_NOUT, "policy header != firmware core");
static_assert(POLICY_FORMAT_VERSION == PC_FORMAT, "policy_weights.h format != firmware (re-run bittle_rl_controller.export)");

// Names used throughout the (older) diagnostic commands now read the active policy.
#define DEFAULT_ANGLES_DEG pol.defaultDeg
#define JOINT_RANGE_DEG    pol.rangeDeg
#define BOUND_ANG_DEG      pol.boundDeg
#define ANG_FACTOR         pol.angFactor
#define JOINT_VEL_MAX      pol.jointVelMax
#define DEG2RAD         0.017453293f
#define RAD2DEG         57.29577951f

void loadCompiledPolicy() {
  strncpy(pol.name, POLICY_NAME, sizeof(pol.name) - 1);
  pol.name[sizeof(pol.name) - 1] = 0;
  pol.fromFlash = false;
  pol.nLayers = POLICY_NUM_LAYERS;
  static const float *cw[] = {L0_W, L1_W,
#if POLICY_NUM_LAYERS > 2
                              L2_W,
#endif
#if POLICY_NUM_LAYERS > 3
                              L3_W,
#endif
                             };
  static const float *cb[] = {L0_B, L1_B,
#if POLICY_NUM_LAYERS > 2
                              L2_B,
#endif
#if POLICY_NUM_LAYERS > 3
                              L3_B,
#endif
                             };
  static_assert(sizeof(cw) / sizeof(cw[0]) == POLICY_NUM_LAYERS, "two to four layers");
  for (int k = 0; k < POLICY_NUM_LAYERS; k++) {
    pol.layerIn[k] = LAYER_IN[k]; pol.layerOut[k] = LAYER_OUT[k];
    pol.W[k] = cw[k]; pol.B[k] = cb[k];
  }
  for (int i = 0; i < 8; i++) {
    pol.defaultDeg[i] = POL_DEFAULT_ANGLES_DEG[i];
    pol.rangeDeg[i] = POL_JOINT_RANGE_DEG[i];
    pol.minDeg[i] = POL_JOINT_MIN_DEG[i];
    pol.maxDeg[i] = POL_JOINT_MAX_DEG[i];
    pol.inertia[i] = POL_SIM_INERTIA[i];
  }
  pol.boundDeg = POL_BOUND_ANG_DEG; pol.angFactor = POL_ANG_FACTOR; pol.jointVelMax = POL_JOINT_VEL_MAX;
  pol.kp = POL_SIM_KP; pol.forceRange = POL_SIM_FORCERANGE; pol.damping = POL_SIM_DAMPING;
  pol.frictionLoss = POL_SIM_FRICTIONLOSS; pol.dt = POL_SIM_DT; pol.nFrames = POL_SIM_NFRAMES;
  pol.nTest = POLICY_N_TEST; pol.testObs = TEST_OBS; pol.testAct = TEST_ACT;
}

SimActuator simActuator(&pol);     // load-free actuator model -> obs[14:22] (policy_core.h)

// ============================================================
// Policy inference & autonomous mode
// ============================================================


// Autonomous mode state
volatile bool autonomousMode = false;
// Joint-space actions (8). IK policies (POLICY_IK): the IK layer's output, so everything below the
// policy (clipping, servos, SimActuator, joint obs) is the same for both kinds.
float lastAction[PC_ACT] = {0};
float actionVelNorm[PC_ACT] = {0};  // (action - prevAction) / dt, normalized
#ifdef POLICY_IK
IkState ikState;                    // gait parameters, phase, direction (policy_core.h ikStep)
#endif
unsigned long lastStepTime = 0;

// G-mode phases. Sim episodes start standing in the default pose with zero actions, so the
// robot first ramps into that pose and holds it before the policy takes over.
enum GPhase { G_OFF, G_RAMP, G_HOLD, G_RUN };
volatile GPhase gPhase = G_OFF;
unsigned long gRunLimitMs = 30000;   // policy phase auto-stops after this (`G <seconds>`)
bool gStartedFromBT = false;         // stop when that Bluetooth client disconnects

extern BluetoothSerial SerialBT;   // defined further down; used by shutdownLowBattery()

// Battery (BiBoard V1.0 Rev D/E: divider on GPIO 37, ADC1 -> usable with Bluetooth on).
// Conversion and 2S thresholds from Petoi's OpenCat (reaction.h lowBattery(), OpenCat.h).
// Added 2026-11-27 after a battery was deep-discharged by long policy runs.
#define BATT_PIN          37
#define BATT_LOW_START_V  7.0f   // G refuses to start below this (Petoi LOW_VOLTAGE)
#define BATT_LOW_STOP_V   6.8f   // a running policy stops below this (filtered, see updateBattery)
// General deep-discharge protection, active in EVERY mode: a present battery (>= BATT_PRESENT_V)
// that stays below BATT_SHUTDOWN_V for BATT_SHUTDOWN_MS -> park, servo signals held LOW, deep sleep.
// 6.4 V = 3.2 V/cell, well above typical BMS cutoffs (2.5-2.8 V/cell), so the firmware switches
// off before the pack's protection latches. Below BATT_PRESENT_V there is no usable battery
// (USB power only, or the BMS already cut off): stay awake so USB keeps working.
#define BATT_SHUTDOWN_V   6.4f
#define BATT_PRESENT_V    4.0f
#define BATT_SHUTDOWN_MS  3000
float battVolt = 0.0f;           // EMA-filtered battery voltage
unsigned long lastBattMs = 0;
unsigned long battLowSince = 0;
float battSimV = -1.0f;          // `Q <volts>` test override (until reboot); <0 = real reading

float readBatteryRaw() {
  if (battSimV >= 0.0f) return battSimV;
  long sum = 0;
  for (int i = 0; i < 16; i++) sum += analogRead(BATT_PIN);
  return (sum / 16.0f) / 515.0f + 1.9f;
}

// Every 200 ms; EMA time constant ~2 s so load dips while walking do not trigger the cutoff.
void updateBattery() {
  unsigned long now = millis();
  if (lastBattMs != 0 && now - lastBattMs < 200) return;
  float v = readBatteryRaw();
  battVolt = (lastBattMs == 0) ? v : battVolt + 0.1f * (v - battVolt);
  lastBattMs = now;
}

// Switch off to protect the battery: servos limp, ESP32 into deep sleep (no wake source --
// only a reset / power cycle wakes it). Called from loop() in every mode.
void shutdownLowBattery() {
  autonomousMode = false;
  gPhase = G_OFF;
  parkPose();
  signalsLowForSleep();
  const char *msg = "LOW BATTERY %.2f V < %.1f V: parked, servo signals off, deep sleep. Charge the battery, then power-cycle.\n";
  Serial.printf(msg, battVolt, BATT_SHUTDOWN_V);
  if (SerialBT.hasClient()) SerialBT.printf(msg, battVolt, BATT_SHUTDOWN_V);
  Serial.flush();
  delay(300);
  esp_deep_sleep_start();
}

void checkDeepDischarge() {
  bool low = battVolt >= BATT_PRESENT_V && battVolt < BATT_SHUTDOWN_V;
  if (!low) { battLowSince = 0; return; }
  if (battLowSince == 0) battLowSince = millis();
  if (millis() - battLowSince >= BATT_SHUTDOWN_MS) shutdownLowBattery();
}
unsigned long gPhaseStart = 0;
float rampFrom[8];
#define G_RAMP_MS 1000
#define G_HOLD_MS 500

// ---- Walking command (speed + curvature) ----------------------------------------------------
// The policy sees obs[30:32] = [vx / CMD_OBS_SCALE, omega / YAW_OBS_SCALE], omega = kappa * vx
// (curvature kappa [1/m], + = left; the turn radius is the same at every speed). The heading
// reference yawRef turns with omega every control step (env psi_ref). Until the PS4 controller
// is connected, the command comes from the G line:
//   `G <s> <vx> [kappa]`               constant
//   `G <s> H <cm> <vx> [kappa]`        the same with the body <cm> lower (0 .. IK_DROP_MAX_CM)
//   `G <s> U <cm> <vx> [kappa]`        the same with <cm> higher steps (0 .. IK_LIFT_MAX_CM)
//   `G <s> S <v0> <v1> <n> <hold_s>`   speed staircase, n levels up and back down (straight)
//   `G <s> K <vx> <kmax> <hold_s>`     curve course: kappa 0, +kmax/2, +kmax, 0, -kmax/2, -kmax, 0
//   `G <s> P <hold_s> v1 k1 v2 k2 ...` program of up to 12 (v, kappa) segments; v may be negative
//                                      (backward) or 0 (stand), like a joystick passing the centre
// It can't be streamed: any byte stops G mode. Below CMD_DEADZONE the robot holds the default
// stance without the policy; above it speed and curvature are clamped to the trained range.
// Python reference: firmware_model.firmware_command (tests pin these constants).
#define CMD_DEADZONE 0.02
#define CMD_VX_MIN 0.03
#ifndef POLICY_CMD_VX_MAX
#define CMD_VX_MAX 0.08
#else
#define CMD_VX_MAX POLICY_CMD_VX_MAX   // forward top speed from the policy header
#endif
#define CMD_DEFAULT 0.06          // `G <s>` without a speed
#define CMD_CURV_MAX 2.5          // |kappa| clamp [1/m] (radius >= 0.4 m)
#ifndef POLICY_CMD_VX_BACK_MAX
#define CMD_VX_BACK_MIN -0.05     // backward speed range [m/s] (dead zone |v| < CMD_DEADZONE)
#else
#define CMD_VX_BACK_MIN (-(POLICY_CMD_VX_BACK_MAX))   // backward top speed from the policy header
#endif
#define CMD_VX_BACK_MAX -0.03
#define YAW_REF_MAX_ERR_DEG 15.0  // anti-wind-up: reference at most this far from the IMU heading
// Body height (policies with IK_DROP_MAX_CM): the applied drop ikState.drop follows dropRequested.
// The top speeds shrink linearly with the drop, from the values above to the *_LOW values at
// full drop (what the policy reaches there, set at export).
#ifdef IK_DROP_MAX_CM
#define DROP_MAX_CM IK_DROP_MAX_CM
#else
#define DROP_MAX_CM 0.0f
#endif
#ifndef POLICY_CMD_VX_MAX_LOW
#define POLICY_CMD_VX_MAX_LOW CMD_VX_MAX
#endif
#ifndef POLICY_CMD_VX_BACK_MAX_LOW
#define POLICY_CMD_VX_BACK_MAX_LOW (-(CMD_VX_BACK_MIN))
#endif
// Higher steps (policies with IK_LIFT_MAX_CM): the applied lift ikState.lift follows liftRequested, only
// at normal body height. Top speeds: the same scheme, *_LIFT values at full lift.
#ifdef IK_LIFT_MAX_CM
#define LIFT_MAX_CM IK_LIFT_MAX_CM
#else
#define LIFT_MAX_CM 0.0f
#endif
#ifndef POLICY_CMD_VX_MAX_LIFT
#define POLICY_CMD_VX_MAX_LIFT CMD_VX_MAX
#endif
#ifndef POLICY_CMD_VX_BACK_MAX_LIFT
#define POLICY_CMD_VX_BACK_MAX_LIFT (-(CMD_VX_BACK_MIN))
#endif
#ifndef POLICY_CMD_VX_MIN_LIFT
#define POLICY_CMD_VX_MIN_LIFT CMD_VX_MIN   // slowest forward walk at full lift (slow + high steps tip over)
#endif
#ifndef POLICY_LIFT_BACKWARD
#define POLICY_LIFT_BACKWARD 1              // 0: normal steps when walking backward
#endif
#define CMD_CURV_BACK 1           // 1: curves also backward; 0: kappa forced to 0 backward
// Policies trained with command.yaw_max: tight curves and turning on the spot. The second number of a command is then the
// yaw rate [rad/s] if the speed is 0, else the curvature as before; |yaw rate| <= yawMaxNow(speed).
#ifndef POLICY_YAW_MAX
#define POLICY_YAW_MAX 0.0f
#define POLICY_YAW_MAX_PER_V 0.0f
#define POLICY_YAW_LIFT_FACTOR 1.0f
#define POLICY_SPIN_MIN 0.2f
#endif
#define TURN_ON_SPOT (POLICY_YAW_MAX > 0.0f)
#define CMD_MAX_SEGMENTS 31
#define STAND_RAMP_MS 500         // policy pose -> default stance when the command drops to ~0
float cmdSegV[CMD_MAX_SEGMENTS] = {CMD_DEFAULT};
float cmdSegK[CMD_MAX_SEGMENTS] = {0};
int cmdNSeg = 1;
unsigned long cmdHoldMs = 0;
float cmdNow[2] = {0, 0};          // command in the obs [vx m/s, yaw rate]
float cmdRequested = -1.0f;        // last requested speed / curvature (for change messages)
float cmdRequestedK = 0.0f;
float dropRequested = 0.0f;        // requested body drop [cm]
float liftRequested = 0.0f;        // requested higher steps [cm]
bool gStanding = false;            // dead zone: stance hold, policy paused
unsigned long gStandStart = 0;
float standFrom[8];

int requestedSegment(unsigned long tRunMs) {
  if (cmdNSeg <= 1 || cmdHoldMs == 0) return 0;
  unsigned long k = tRunMs / cmdHoldMs;
  if (k >= (unsigned long)cmdNSeg) k = cmdNSeg - 1;
  return (int)k;
}

// ---- Trajectory playback (system identification) ------------------------------------------------
// "G <s> T" plays /traj.bin (uploaded with `U`, magic BRLT) instead of the policy: same G-mode
// ramp/hold, 20 ms loop, clamps (joint limits via applyAction + a 1500 deg/s slew guard),
// telemetry and stop paths (any byte, BT loss, run limit, battery) -> park and hold.
// File (little endian): char[4] "BRLT" | u16 version 1 | u16 n_frames | u16 period_ms 20 |
// u16 n_joints 8 | char[32] name | n_frames x 8 x int16 joint target [centi-deg], policy order.
// Python writer/reader: bittle_rl_controller/traj.py.
#define TRAJ_HEADER 44
#define TRAJ_MAX_FRAMES 3000
#define TRAJ_SLEW_DEG_S 1500.0f   // guard only: the policy itself runs unclamped (sim gait peaks ~1200 deg/s)
bool trajMode = false;
File trajFile;
uint16_t trajFrames = 0;
uint16_t trajIndex = 0;
char trajName[33] = {0};

const char *checkTrajFile(const char *path, uint16_t *nFrames, char *name) {
  File f = LittleFS.open(path, "r");
  if (!f) return "no trajectory file (upload one first)";
  uint8_t h[TRAJ_HEADER];
  size_t len = f.size();
  size_t got = f.read(h, TRAJ_HEADER);
  f.close();
  if (got != TRAJ_HEADER || memcmp(h, "BRLT", 4) != 0) return "not a BRLT trajectory";
  uint16_t ver = h[4] | (h[5] << 8), n = h[6] | (h[7] << 8), per = h[8] | (h[9] << 8), nj = h[10] | (h[11] << 8);
  if (ver != 1) return "trajectory version != 1";
  if (per != 20 || nj != WALKING_DOF) return "trajectory period/joints mismatch";   // 20 = CONTROL_PERIOD_MS
  if (n < 2 || n > TRAJ_MAX_FRAMES) return "trajectory frame count out of range";
  if (len != (size_t)TRAJ_HEADER + (size_t)n * WALKING_DOF * 2) return "trajectory size mismatch";
  *nFrames = n;
  memcpy(name, h + 12, 32);
  name[32] = 0;
  return nullptr;
}

// "G <s> [vx]" or "G <s> H|U <cm> <vx> [kappa]" or "G <s> S <v0> <v1> <n> <hold_s>" or "G <s> T". Returns an error text or nullptr.
const char *parseCommandProfile(const String &args) {
  char buf[200];
  args.toCharArray(buf, sizeof(buf));
  char *tok[32]; int nt = 0;
  for (char *t = strtok(buf, " \t\r"); t && nt < 32; t = strtok(nullptr, " \t\r")) tok[nt++] = t;
  cmdNSeg = 1; cmdHoldMs = 0; cmdSegV[0] = CMD_DEFAULT; cmdSegK[0] = 0;
  dropRequested = 0.0f;
  liftRequested = 0.0f;
  for (int k = 0; k < CMD_MAX_SEGMENTS; k++) cmdSegK[k] = 0;
  trajMode = false;
  if (nt <= 1) return nullptr;
  if ((tok[1][0] == 'T' || tok[1][0] == 't') && tok[1][1] == 0) {
    if (nt != 2) return "trajectory needs: G <s> T";
    const char *e = checkTrajFile("/traj.bin", &trajFrames, trajName);
    if (e) return e;
    trajMode = true;
    return nullptr;
  }
  if ((tok[1][0] == 'P' || tok[1][0] == 'p') && tok[1][1] == 0) {
    int np = (nt - 3) / 2;
    if (nt < 5 || (nt - 3) % 2 != 0 || np > 12) return "program needs: G <s> P <hold_s> v1 k1 [v2 k2 ...] (<= 12)";
    float hold = atof(tok[2]);
    if (hold <= 0.0f) return "program: hold > 0";
    for (int k = 0; k < np; k++) { cmdSegV[k] = atof(tok[3 + 2 * k]); cmdSegK[k] = atof(tok[4 + 2 * k]); }
    cmdNSeg = np;
    cmdHoldMs = (unsigned long)(hold * 1000.0f);
    return nullptr;
  }
  if ((tok[1][0] == 'K' || tok[1][0] == 'k') && tok[1][1] == 0) {
    if (nt != 5) return "course needs: G <s> K <vx> <kmax> <hold_s>";
    float v = atof(tok[2]), kmax = atof(tok[3]), hold = atof(tok[4]);
    if (hold <= 0.0f) return "course: hold > 0";
    const float f[7] = {0, 0.5f, 1, 0, -0.5f, -1, 0};
    for (int k = 0; k < 7; k++) { cmdSegV[k] = v; cmdSegK[k] = f[k] * kmax; }
    cmdNSeg = 7;
    cmdHoldMs = (unsigned long)(hold * 1000.0f);
    return nullptr;
  }
  if ((tok[1][0] == 'S' || tok[1][0] == 's') && tok[1][1] == 0) {
    if (nt != 6) return "sweep needs: G <s> S <v0> <v1> <n> <hold_s>";
    float v0 = atof(tok[2]), v1 = atof(tok[3]), hold = atof(tok[5]);
    int n = atoi(tok[4]);
    if (n < 1 || 2 * n - 1 > CMD_MAX_SEGMENTS || hold <= 0.0f) return "sweep: 1 <= n <= 16, hold > 0";
    for (int k = 0; k < n; k++) cmdSegV[k] = (n == 1) ? v0 : v0 + (v1 - v0) * k / (n - 1);
    for (int k = 0; k < n - 1; k++) cmdSegV[n + k] = cmdSegV[n - 2 - k];
    cmdNSeg = 2 * n - 1;
    cmdHoldMs = (unsigned long)(hold * 1000.0f);
    return nullptr;
  }
  if ((tok[1][0] == 'H' || tok[1][0] == 'h') && tok[1][1] == 0) {
    if (nt < 4 || nt > 5) return "low walk needs: G <s> H <cm> <vx> [kappa]";
    float cm = atof(tok[2]);
    if (cm < 0.0f || cm > DROP_MAX_CM) return "low walk: height outside this policy's range";
    dropRequested = cm;
    cmdSegV[0] = atof(tok[3]);
    if (nt == 5) cmdSegK[0] = atof(tok[4]);
    return nullptr;
  }
  if ((tok[1][0] == 'U' || tok[1][0] == 'u') && tok[1][1] == 0) {
    if (nt < 4 || nt > 5) return "high steps need: G <s> U <cm> <vx> [kappa]";
    float cm = atof(tok[2]);
    if (cm < 0.0f || cm > LIFT_MAX_CM) return "high steps: lift outside this policy's range";
    liftRequested = cm;
    cmdSegV[0] = atof(tok[3]);
    if (nt == 5) cmdSegK[0] = atof(tok[4]);
    return nullptr;
  }
  cmdSegV[0] = atof(tok[1]);
  if (nt >= 3) cmdSegK[0] = atof(tok[2]);
  return nullptr;
}

// Yaw reference quaternion (captured at G-mode start)
float yawRef[4] = {1, 0, 0, 0};  // [w, x, y, z]
#define CONTROL_PERIOD_MS 20  // 50Hz control loop
float actionSmooth = 0.0f;  // EMA factor: 0=no smoothing (raw policy), 1=frozen. Tunable via 'S' cmd.
float actionScale = 1.0f;   // Scale down action magnitude (1.0=full, 0.5=half speed). Tunable.


// IMU — auto-detect MPU6050 (0x68) or ICM42670 (0x69)
ImuType imuType = IMU_NONE;

// MPU6050
MPU6050 mpu(0x68);
bool dmpReady = false;
uint8_t fifoBuffer[64];
uint16_t packetSize;
Quaternion q;
VectorInt16 gy;

// ICM42670
imu42670p icm(Wire, 1);  // address_lsb=1 → 0x69

// Shared IMU output
float imu_quat[4] = {1, 0, 0, 0};
float imu_gyro_dps[3] = {0, 0, 0};

// Bluetooth Serial
BluetoothSerial SerialBT;

// Serial protocol — use activeSerial pointer so commands work from USB or BT
Stream *activeSerial = &Serial;  // default to USB, switches on BT connect
bool streaming = false;

// ============================================================
// Policy inference functions (need IMU globals above)
// ============================================================

// Raw policy outputs (self-test).
void policyRaw(const float obs[POLICY_OBS_SIZE], float out[PC_NOUT]) {
  mlpForward(pol, obs, out);
}

// Policy step -> joint-space action (8). IK policies: 7 gait parameters -> IK layer (uses the
// command the policy saw, cmdNow) -> joint targets as (target - default) / range.
void policyInference(const float obs[POLICY_OBS_SIZE], float action[PC_ACT]) {
#ifdef POLICY_IK
  float raw[PC_NOUT];
  mlpForward(pol, obs, raw);
  ikStep(ikState, pol, raw, cmdNow, IK_FEEDFORWARD != 0, IK_PARAM_RATE_S, action, IK_DPHI_MAX, IK_DPHI_RATE);
#else
  mlpForward(pol, obs, action);
#endif
}

// Top speeds at the applied body height and lift [m/s, all > 0].
float topSpeed(float vNormal, float vLow, float vLift) {
  float v = vNormal;
  if (DROP_MAX_CM > 0.0f) v = fminf(v, vNormal + (vLow - vNormal) * ikState.drop / DROP_MAX_CM);
  if (LIFT_MAX_CM > 0.0f) v = fminf(v, vNormal + (vLift - vNormal) * ikState.lift / LIFT_MAX_CM);
  return v;
}
float vxFwdMax() { return topSpeed(CMD_VX_MAX, POLICY_CMD_VX_MAX_LOW, POLICY_CMD_VX_MAX_LIFT); }
float vxBackMax() { return topSpeed(-(CMD_VX_BACK_MIN), POLICY_CMD_VX_BACK_MAX_LOW, POLICY_CMD_VX_BACK_MAX_LIFT); }

// Slowest forward walk at the applied lift [m/s].
float vxFwdMin() {
  if (LIFT_MAX_CM <= 0.0f) return CMD_VX_MIN;
  return CMD_VX_MIN + (POLICY_CMD_VX_MIN_LIFT - CMD_VX_MIN) * ikState.lift / LIFT_MAX_CM;
}

// Stance at the applied body height [deg]; the default stance without a drop.
float yawMaxNow(float v) {
#ifdef IK_LIFT_MAX_CM
  return yawLimit(v, POLICY_YAW_MAX, POLICY_YAW_MAX_PER_V, ikState.lift / LIFT_MAX_CM, POLICY_YAW_LIFT_FACTOR);
#else
  return 0.0f;
#endif
}

void stanceDeg(float deg[8]) {
  if (DROP_MAX_CM > 0.0f) ikStanceDeg(ikState, deg);
  else for (int i = 0; i < 8; i++) deg[i] = DEFAULT_ANGLES_DEG[i];
}

// Episode start state of the policy (sim reset): standing still at the given body height and lift.
void resetPolicyState(float drop, float lift) {
  float deg[8];
  ikReset(ikState, pol, drop, lift);
  stanceDeg(deg);
  simActuator.reset(deg);
  for (int i = 0; i < PC_ACT; i++) {
    lastAction[i] = (deg[i] - DEFAULT_ANGLES_DEG[i]) / JOINT_RANGE_DEG[i];
    actionVelNorm[i] = 0;
  }
}

// IMU -> MuJoCo body axes (x forward, y left, z up): orientation and body-frame gyro [rad/s].
// The single place that knows how the IMU is mounted; used by the observation and the
// heading capture alike.
void imuToMujoco(float q[4], float wb[3]) {
  if (imuType == IMU_MPU6050) {
    // MPU6050 DMP (mapping not re-verified on hardware: the test robot has an ICM42670)
    q[0] = imu_quat[0]; q[1] = imu_quat[3]; q[2] = imu_quat[2]; q[3] = imu_quat[1];
    wb[0] = -imu_gyro_dps[2] * DEG2RAD;
    wb[1] = -imu_gyro_dps[1] * DEG2RAD;
    wb[2] = -imu_gyro_dps[0] * DEG2RAD;
  } else {
    // ICM42670: sensor frame is rotated 180 deg about the vertical against MuJoCo -- verified
    // 2026-11-26 with `robot.py imu`: with the identity mapping, nose-down read as negative
    // pitch and right-side-down as negative roll, while a left turn read correctly as +yaw.
    // A 180 deg rotation about z negates x and y of vectors and quaternion vector parts.
    q[0] = imu_quat[0]; q[1] = -imu_quat[1]; q[2] = -imu_quat[2]; q[3] = imu_quat[3];
    wb[0] = -imu_gyro_dps[0] * DEG2RAD;
    wb[1] = -imu_gyro_dps[1] * DEG2RAD;
    wb[2] = imu_gyro_dps[2] * DEG2RAD;
  }
}

// Capture current IMU heading as yaw = 0 (at policy start, like a sim episode)
void captureYawRef() {
  float q[4], wb[3];
  imuToMujoco(q, wb);
  quatYawOnly(q, yawRef);
}

// Observation exactly as bittle_rl_controller/env.py builds it -- math in policy_core.h:buildObsCore.
// Here only the IMU -> MuJoCo axis mapping (quaternion and body-frame gyro).
void buildObservation(float obs[POLICY_OBS_SIZE]) {
  float q[4], wb[3];
  imuToMujoco(q, wb);
#ifdef POLICY_IK
  buildObsCoreIk(pol, q, yawRef, wb, lastAction, simActuator, ikState, cmdNow, obs, IK_DPHI_MAX);
#else
  buildObsCore(pol, q, yawRef, wb, lastAction, simActuator, cmdNow, obs);
#endif
}

// ============================================================
// Servo functions
// ============================================================
void loadCalibration() {
  config.begin("config", true);  // read-only
  config.getBytes("calib", servoCalib, DOF);
  config.end();
}

void attachAllServos() {
  for (int s = 0; s < PWM_NUM; s++) {
    int joint = (s < 4) ? s : s + 4;
    float zeroPos = SERVO_RANGE / 2.0f + middleShift[joint] * rotationDirection[joint];
    calibratedZeroPosition[joint] = zeroPos + servoCalib[joint] * rotationDirection[joint];

    // All servos use LEDC via ESP32Servo
    ServoModel model(SERVO_RANGE, SERVO_FREQ, SERVO_MIN_US, SERVO_MAX_US);
    servo[s].attach(PWM_pin[s], model);
    writeServoDeg(s, calibratedZeroPosition[joint]);
  }
}

// Servos are NEVER detached: ESP32Servo::detach() leaves the signal pin floating, and the servos
// read the noise as commands -- the joints thrash in all directions, then freeze (2026-12-11).
// The only place the pulses end is the low-battery deep sleep: there every signal pin is driven
// to a steady LOW and latched through the sleep, so the servos see "no pulse", never noise.
void signalsLowForSleep() {
  for (int s = 0; s < PWM_NUM; s++) {
    pinMode(PWM_pin[s], OUTPUT);          // takes the pin from LEDC straight to a driven LOW
    digitalWrite(PWM_pin[s], LOW);
    gpio_hold_en((gpio_num_t)PWM_pin[s]);
  }
  gpio_deep_sleep_hold_en();
}

// Servo command in whole MICROSECONDS (1 us = 0.145 deg; P1S dead band <= 2 us), rounded.
// Until 2026-12-12 the angle went through Servo::write((int)duty): whole degrees, TRUNCATED --
// on average 0.5 deg low on the servo scale, i.e. +-0.5 deg mirrored between the left and right
// legs (opposite rotationDirection), while the sim commands continuous angles.
void writeServoDeg(int s, float duty) {
  if (duty < 0) duty = 0;
  if (duty > SERVO_RANGE) duty = SERVO_RANGE;
  float us = SERVO_MIN_US + duty * (float)(SERVO_MAX_US - SERVO_MIN_US) / SERVO_RANGE;
  servo[s].writeMicroseconds((int)lroundf(us));
}

void setServoRaw(int joint, float angle) {
  // Low-level: no mutex
  angle = max(float(angleLimit[joint][0]), min(float(angleLimit[joint][1]), angle));
  currentAng[joint] = angle;

  int s;
  if (joint < 4) {
    s = joint;
  } else if (joint >= 8 && joint < 12) {
    s = joint - 4;
  } else if (joint >= 12 && joint < 16) {
    s = joint - 4;
  } else {
    return;
  }

  // All servos use LEDC
  writeServoDeg(s, calibratedZeroPosition[joint] + angle * rotationDirection[joint]);
}

void setServo(int joint, float angle) {
  xSemaphoreTake(servoMutex, portMAX_DELAY);
  setServoRaw(joint, angle);
  xSemaphoreGive(servoMutex);
}

// ---- Servo position read-back (Petoi smart servos) -----------------------------------------
// The servo answers a 3.5 ms trigger pulse with a pulse whose width encodes its position, on
// the same signal line. SAFE version (2026-12-11; the old diagnostics left pins floating and the
// joints thrashed):
//   * one servo at a time, only on request outside G mode; the other servos keep their PWM;
//   * the line is released only for the reply window: 3.5 ms trigger pulses on the normal PWM
//     for 10 ms -> LEDC off, plain input (a pull-down blocks the servo's reply) -> listen at
//     most FB_LISTEN_US (15 ms) -> re-attached. Never longer (an endless float after 'd' made
//     the joints thrash);
//   * the servo is ALWAYS re-attached right after and gets its last commanded angle again,
//     whether or not it answered (worst case ~20 ms without pulses -- the servo just holds).
#define FB_TRIGGER_US 3500
#define FB_TRIGGER_MS 10
#define FB_LISTEN_US 15000
#define FB_MAX_PULSE_US 4000
// Diagnostics printed by 'F': [state of the reply decoder (4 = pulse timed), pulse width us, 0].
int32_t fbRawPw[3] = {0, 0, 0};
// Returns the measured joint angle [deg, same convention as currentAng], or NAN (no reply).
float readServoPosition(int joint) {
  int s;
  if (joint >= 8 && joint < 16) s = joint - 4; else return NAN;
  if (autonomousMode) return NAN;
  uint8_t pin = PWM_pin[s];
  ServoModel mdl(SERVO_RANGE, SERVO_FREQ, SERVO_MIN_US, SERVO_MAX_US);

  xSemaphoreTake(servoMutex, portMAX_DELAY);
  // 1) trigger as the old firmware's 'F' read that worked on this robot: 3.5 ms pulses on the
  //    normal PWM for FB_TRIGGER_MS, then LEDC off and the pin a plain input (a pull-down
  //    suppressed the reply, 2026-12-11). The line floats for at most FB_LISTEN_US.
  servo[s].writeMicroseconds(FB_TRIGGER_US);
  delay(FB_TRIGGER_MS);
  servo[s].detach();
  pinMode(pin, INPUT);
  // 2) skip the first pulse, time the second (old firmware state machine)
  int n = 0;
  for (int k = 0; k < 3; k++) fbRawPw[k] = 0;
  int32_t pw = -1;
  uint8_t st = 0;
  uint32_t riseT = 0;
  unsigned long t0 = micros();
  while (micros() - t0 < FB_LISTEN_US && st < 4) {
    bool high = digitalRead(pin);
    switch (st) {
      case 0: if (high) st = 1; break;
      case 1: if (!high) st = 2; break;
      case 2: if (high) { riseT = micros(); st = 3; } break;
      case 3:
        if (!high) { pw = micros() - riseT; st = 4; }
        else if (micros() - riseT > FB_MAX_PULSE_US) { pw = -2; st = 4; }
        break;
    }
  }
  fbRawPw[0] = st; fbRawPw[1] = pw; n = 0;
  // 5) ALWAYS back to PWM with the last commanded angle
  pinMode(pin, OUTPUT);
  digitalWrite(pin, LOW);
  servo[s].attach(pin, &mdl);
  writeServoDeg(s, calibratedZeroPosition[joint] + currentAng[joint] * rotationDirection[joint]);
  xSemaphoreGive(servoMutex);

  if (pw < 400) return NAN;
  float rawAngle = (pw - SERVO_MIN_US) / (float)(SERVO_MAX_US - SERVO_MIN_US) * SERVO_RANGE;
  return (rawAngle - calibratedZeroPosition[joint]) / rotationDirection[joint];
}

// Slow move of one walking joint (smoothstep, at most about 100 deg/s), blocking.
void rampJoint(int joint, float to) {
  float from = currentAng[joint];
  unsigned long ms = 300 + (unsigned long)(fabsf(to - from) * 10.0f), t0 = millis();
  while (true) {
    float f = (millis() - t0) / (float)ms;
    if (f > 1.0f) f = 1.0f;
    setServo(joint, from + (to - from) * f * f * (3.0f - 2.0f * f));
    lastCommandTime = millis();
    if (f >= 1.0f) break;
    delay(CONTROL_PERIOD_MS);
  }
}

// Servo speed test, robot held in the air (user's idea 2026-12-21): slow ramp to `from`, full-speed step to `to`, one
// position reading after waitMs, slow ramp back to zero. The normal PWM runs until the reading starts;
// readServoPosition reconnects the servo to `to` whether or not it answered. One call = one reading.
void servoStepTest(Stream &port, const ServoStep &st) {
  rampJoint(st.dof, st.from);
  delay(300);
  unsigned long t0 = micros();
  setServo(st.dof, st.to);
  if (st.waitMs > 2) delay(st.waitMs - 2);
  while (micros() - t0 < (unsigned long)st.waitMs * 1000UL) {}
  unsigned long waited = micros() - t0;
  float a = readServoPosition(st.dof);
  long state = (long)fbRawPw[0], pw = (long)fbRawPw[1];
  delay(200);
  rampJoint(st.dof, 0.0f);
  port.printf("W %d %.1f %.1f %d %lu %.2f %ld %ld\n", st.dof, st.from, st.to, st.waitMs, waited, a, pw, state);
}

void setAllJoints(int8_t angles[DOF]) {
  xSemaphoreTake(servoMutex, portMAX_DELAY);
  for (int i = 0; i < DOF; i++) {
    if (i >= 4 && i < 8) continue;
    setServoRaw(i, (float)angles[i]);
  }
  xSemaphoreGive(servoMutex);
}

void restPose() {
  for (int i = 0; i < DOF; i++) {
    if (i >= 4 && i < 8) continue;
    setServo(i, 0);
  }
}

// Convert action[-1,1] to servo degrees and write
// Walking servos (softPWM) can be updated without mutex; head servos need it
void applyAction(const float action[PC_ACT]) {
  float cmdDeg[WALKING_DOF];
  actionToTargets(pol, action, cmdDeg);   // clip(default + a*range, +-bound), as env.step
  for (int i = 0; i < PC_ACT; i++) {
    setServoRaw(SERVO_MAP[i], cmdDeg[i]);  // No mutex needed — walking servos handled by softPwmTask
  }
  simActuator.step(cmdDeg);
}

// ============================================================
// IMU functions
// ============================================================
ImuType detectIMU() {
  // Scan I2C for known IMU addresses
  Wire.begin();
  Wire.setClock(400000);
  delay(100);

  // Check MPU6050 at 0x68
  Wire.beginTransmission(0x68);
  if (Wire.endTransmission() == 0) {
    Serial.println("I2C: found device at 0x68 (MPU6050)");
    return IMU_MPU6050;
  }
  // Check ICM42670 at 0x69
  Wire.beginTransmission(0x69);
  if (Wire.endTransmission() == 0) {
    Serial.println("I2C: found device at 0x69 (ICM42670)");
    return IMU_ICM42670;
  }
  Serial.println("I2C: no IMU found!");
  return IMU_NONE;
}

void setupMPU6050() {
  Serial.println("Initializing MPU6050...");
  mpu.initialize();
  delay(100);
  if (!mpu.testConnection()) {
    Serial.println("MPU6050 connection FAILED!");
    imuType = IMU_NONE;
    return;
  }
  Serial.println("MPU6050 connected.");

  uint8_t devStatus = mpu.dmpInitialize();

  // Load MPU offsets from NVS
  config.begin("config", true);
  int16_t mpuOffset[6];
  for (int m = 0; m < 6; m++) {
    char key[8];
    sprintf(key, "mpu%d", m);
    mpuOffset[m] = (int16_t)config.getShort(key);
    Serial.print(mpuOffset[m]);
    Serial.print('\t');
  }
  config.end();
  Serial.println();

  mpu.setXAccelOffset(mpuOffset[0]);
  mpu.setYAccelOffset(mpuOffset[1]);
  mpu.setZAccelOffset(mpuOffset[2]);
  mpu.setXGyroOffset(mpuOffset[3]);
  mpu.setYGyroOffset(mpuOffset[4]);
  mpu.setZGyroOffset(mpuOffset[5]);

  if (devStatus == 0) {
    mpu.setDMPEnabled(true);
    dmpReady = true;
    packetSize = mpu.dmpGetFIFOPacketSize();
    Serial.println("DMP ready!");
  } else {
    Serial.print("DMP init failed (code ");
    Serial.print(devStatus);
    Serial.println(")");
    imuType = IMU_NONE;
  }
}

void setupICM42670() {
  Serial.println("Initializing ICM42670...");
  icm.begin();
  icm.init(200, 2, 250);  // 200Hz ODR, ±2g accel, ±250dps gyro
  delay(10);

  // Load ICM offsets from NVS
  config.begin("config", true);
  icm.offset_accel[0] = config.getFloat("icm_acc0", 0);
  icm.offset_accel[1] = config.getFloat("icm_acc1", 0);
  icm.offset_accel[2] = config.getFloat("icm_acc2", 0);
  icm.offset_gyro[0] = config.getFloat("icm_gyro0", 0);
  icm.offset_gyro[1] = config.getFloat("icm_gyro1", 0);
  icm.offset_gyro[2] = config.getFloat("icm_gyro2", 0);
  config.end();

  bool hasCalib = (icm.offset_gyro[0] != 0 || icm.offset_gyro[1] != 0 || icm.offset_gyro[2] != 0);
  if (!hasCalib) {
    Serial.println("No ICM calibration found, calibrating now...");
    Serial.println("Keep robot flat and still!");
    delay(1000);
    icm.getOffset(200);
    // Save offsets to NVS
    config.begin("config", false);
    config.putFloat("icm_acc0", icm.offset_accel[0]);
    config.putFloat("icm_acc1", icm.offset_accel[1]);
    config.putFloat("icm_acc2", icm.offset_accel[2]);
    config.putFloat("icm_gyro0", icm.offset_gyro[0]);
    config.putFloat("icm_gyro1", icm.offset_gyro[1]);
    config.putFloat("icm_gyro2", icm.offset_gyro[2]);
    config.end();
    Serial.println("ICM calibration saved.");
  }

  Serial.print("ICM offsets: acc=");
  for (int i = 0; i < 3; i++) { Serial.print(icm.offset_accel[i]); Serial.print(' '); }
  Serial.print(" gyro=");
  for (int i = 0; i < 3; i++) { Serial.print(icm.offset_gyro[i]); Serial.print(' '); }
  Serial.println();

  // Warm up the Madgwick filter
  for (int i = 0; i < 100; i++) {
    icm.getImuGyro();
    delay(5);
  }
  Serial.println("ICM42670 ready!");
}

void imuSetup() {
  imuType = detectIMU();
  if (imuType == IMU_MPU6050) {
    setupMPU6050();
  } else if (imuType == IMU_ICM42670) {
    setupICM42670();
  }
  readIMU();  // initial read
}

ImuFilter imuFilter;               // tilt from gyro + accelerometer (imu_filter.h), ICM42670
bool imuFilterReady = false;       // false: take over the driver's orientation first
#ifdef IK_PAWS
ImuBurst imuBurst;                 // one short transfer instead of the driver's four (imu_burst.h)
#endif

bool readIMU() {
  if (imuType == IMU_MPU6050) {
    if (!dmpReady) return false;
    int8_t result = mpu.dmpGetCurrentFIFOPacket(fifoBuffer);
    if (result <= 0) return false;
    mpu.dmpGetQuaternion(&q, fifoBuffer);
    mpu.dmpGetGyro(&gy, fifoBuffer);
    imu_quat[0] = q.w;
    imu_quat[1] = q.x;
    imu_quat[2] = q.y;
    imu_quat[3] = q.z;
    imu_gyro_dps[0] = gy.x / 16.4f;
    imu_gyro_dps[1] = gy.y / 16.4f;
    imu_gyro_dps[2] = gy.z / 16.4f;
    return true;

  } else if (imuType == IMU_ICM42670) {
#ifdef IK_PAWS
    const unsigned long t0 = micros();
    if (!imuBurst.read(Wire, t0, icm.imuData.accel, icm.imuData.gyro)) return false;   // nothing new
    timing.imu.add(micros() - t0);
    icm.transformIMUDataWithOffset();
#else
    icm.getImuGyro();
#endif
    static float last[6];
    static unsigned long tLast = 0;
    const float v[6] = {icm.ax_real, icm.ay_real, icm.az_real, icm.gx_real, icm.gy_real, icm.gz_real};
    if (!imuFilterReady) {
      for (int i = 0; i < 4; i++) imuFilter.q[i] = icm.q[i];
      imuFilterReady = true;
      tLast = micros();
    } else if (memcmp(v, last, sizeof v) != 0) {        // a new sample (200 Hz)
      const unsigned long t = micros();
      const float gyr[3] = {v[3] * DEG2RAD, v[4] * DEG2RAD, v[5] * DEG2RAD};
      const bool walking = autonomousMode && gPhase == G_RUN && !gStanding;
      imuFilter.update(v, gyr, (t - tLast) * 1e-6f, walking ? IMU_GAIN_WALK : IMU_GAIN_FAST);
      tLast = t;
    }
    memcpy(last, v, sizeof v);
    for (int i = 0; i < 4; i++) imu_quat[i] = imuFilter.q[i];
    // Gyro in deg/s (already offset-corrected)
    imu_gyro_dps[0] = icm.gx_real;
    imu_gyro_dps[1] = icm.gy_real;
    imu_gyro_dps[2] = icm.gz_real;
    return true;
  }

  return false;
}

// ============================================================
// Serial protocol
// ============================================================
void printIMUStream() {
  // Build entire line in buffer, then write atomically
  // Format: "v qw qx qy qz gx gy gz j8..j15 f8..f15 w8..w15\n"
  char buf[320];
  int pos = 0;

  pos += snprintf(buf+pos, sizeof(buf)-pos, "v %.4f %.4f %.4f %.4f %.2f %.2f %.2f",
    imu_quat[0], imu_quat[1], imu_quat[2], imu_quat[3],
    imu_gyro_dps[0], imu_gyro_dps[1], imu_gyro_dps[2]);

  for (int i = 8; i < 16; i++)
    pos += snprintf(buf+pos, sizeof(buf)-pos, " %d", (int)currentAng[i]);

  // f8..f15: servo feedback columns, kept as 0.0 so the line format stays the same (the
  // feedback reads detached servos and were removed, 2026-12-11)
  for (int i = 0; i < 8; i++)
    pos += snprintf(buf+pos, sizeof(buf)-pos, " %.1f", 0.0f);
  // Simulated joint velocity (rad/s, normalized) from SimActuator
  for (int i = 0; i < 8; i++)
    pos += snprintf(buf+pos, sizeof(buf)-pos, " %.3f", simActuator.getVelNorm(i));

  buf[pos++] = '\n';
  buf[pos] = '\0';
  activeSerial->write(buf, pos);
}

void processSerialFrom(Stream &port) {
  if (!port.available()) return;
  activeSerial = &port;  // replies go to whichever port sent the command

  char cmd = port.read();

  switch (cmd) {
    case 'v': {
      // Enable IMU streaming (idempotent)
      if (port.available() && port.peek() == '\n') port.read();
      streaming = true;
      port.println("streaming ON");
      break;
    }

    case 'V': {
      // Disable IMU streaming (idempotent)
      if (port.available() && port.peek() == '\n') port.read();
      streaming = false;
      port.println("streaming OFF");
      break;
    }

    case '?': {
      // Info: active policy + IMU type + heap, then one IMU line (as before)
      if (port.available() && port.peek() == '\n') port.read();
      port.printf("POLICY %s source=%s weights=%s layers=%d obs=%d act=%d kp=%.3f force=%.3f damp=%.4f I0=%.2e jvmax=%.2f\n",
                  pol.name, pol.fromFlash ? "uploaded" : "compiled", policyRam.used() ? "RAM" : "flash", pol.nLayers, POLICY_OBS_SIZE,
                  POLICY_ACT_SIZE, pol.kp, pol.forceRange, pol.damping, pol.inertia[0], pol.jointVelMax);
      port.printf("IMU %s  heap_free=%u  fw=%s %s\n", imuType == IMU_MPU6050 ? "MPU6050" : "ICM42670",
                  (unsigned)ESP.getFreeHeap(), __DATE__, __TIME__);
      port.printf("BATT %.2f V (raw now %.2f V; %s; G needs >= %.1f V, policy stops < %.1f V, "
                  "shutdown < %.1f V)%s\n",
                  battVolt, readBatteryRaw(),
                  battVolt < BATT_PRESENT_V ? "no battery / BMS off" : "battery present",
                  BATT_LOW_START_V, BATT_LOW_STOP_V, BATT_SHUTDOWN_V,
                  battSimV >= 0.0f ? " [SIMULATED]" : "");
      timing.print(port);
      port.print("CALIB");
      for (int i = 8; i < DOF; i++) port.printf(" %d:%d", i, servoCalib[i]);
      port.println();
      printIMUStream();
      break;
    }

    case 'L': {
      // Binary instant joint command: 'L' + 16 int8 bytes + '~'
      lastCommandTime = millis();
      uint8_t buf[DOF];
      unsigned long t0 = millis();
      int received = 0;
      while (received < DOF && (millis() - t0) < 100) {
        if (port.available()) {
          buf[received++] = port.read();
        }
      }
      // Read terminator '~'
      t0 = millis();
      while ((millis() - t0) < 50) {
        if (port.available()) {
          char term = port.read();
          if (term == '~') break;
        }
      }
      if (received == DOF) {
        int8_t angles[DOF];
        memcpy(angles, buf, DOF);
        setAllJoints(angles);
      }
      break;
    }

    case 'd': {
      // Disabled: detaching the servos made the joints thrash (floating signal pins).
      if (port.available() && port.peek() == '\n') port.read();
      port.println("d disabled: servos stay powered -- switch the robot off to relax them");
      break;
    }

    case 'a': {
      // Servos are attached once at boot and never detached: same as 'c' (smooth zero pose).
      if (port.available() && port.peek() == '\n') port.read();
      lastCommandTime = millis();
      rampToZero(PARK_RAMP_MS);
      restPose();
      port.println("Servos attached");
      break;
    }

    case 'c': {
      // Calibration pose (all joints to 0°), reached with a smooth 1 s ramp (no jump)
      if (port.available() && port.peek() == '\n') port.read();
      lastCommandTime = millis();
      rampToZero(PARK_RAMP_MS);
      restPose();
      port.println("Calibration pose");
      break;
    }

    case 'C': {
      // Calibration mode: read joint index and offset, update servoCalib
      // Format: "C joint offset\n" e.g., "C 8 3\n"
      unsigned long t0 = millis();
      while ((millis() - t0) < 100 && port.available() && port.peek() == ' ') {
        port.read();  // skip space
      }

      int joint = -1, offset = 0;
      char buf[20] = {0};
      int idx = 0;
      while ((millis() - t0) < 200 && idx < 19) {
        if (port.available()) {
          char c = port.read();
          if (c == '\n') break;
          buf[idx++] = c;
        }
      }
      buf[idx] = '\0';

      // Parse "joint offset" from buf
      sscanf(buf, "%d %d", &joint, &offset);

      if (joint >= 0 && joint < DOF) {
        servoCalib[joint] += offset;
        float zeroPos = SERVO_RANGE / 2.0f + middleShift[joint] * rotationDirection[joint];
        calibratedZeroPosition[joint] = zeroPos + servoCalib[joint] * rotationDirection[joint];
        setServo(joint, 0);
        port.print("Calib[");
        port.print(joint);
        port.print("] = ");
        port.println(servoCalib[joint]);
      }
      break;
    }

    case 'S': {
      // Sine gait test: "S\n" — 5 seconds, all 8 walking servos, 1Hz, 15° amplitude
      // Front legs (shoulders 8,9 and knees 12,13): phase 0
      // Back legs (shoulders 10,11 and knees 14,15): phase π (antiphase trot)
      lastCommandTime = millis();
      if (port.available() && port.peek() == '\n') port.read();
      while (port.available()) port.read();

      port.println("SINE GAIT TEST: 5s, all 8 walking servos, 1Hz, 15deg amplitude");
      port.println("t_ms,cmd0,cmd1,cmd2,cmd3,cmd4,cmd5,cmd6,cmd7,sim_ang0,sim_ang1,sim_ang2,sim_ang3,sim_ang4,sim_ang5,sim_ang6,sim_ang7,sim_vel0,sim_vel1,sim_vel2,sim_vel3,sim_vel4,sim_vel5,sim_vel6,sim_vel7");

      unsigned long sStart = millis();
      int sStepMs = 20;  // 50Hz
      const float sPi = 3.14159265f;

      while ((millis() - sStart) < 5000) {
        lastCommandTime = millis();
        unsigned long now = millis();
        float t = (now - sStart) / 1000.0f;
        const float sAmp = 15.0f;  // degrees
        const float sFreq = 1.0f;  // Hz

        // Build target array for SimActuator
        float targetDeg[WALKING_DOF];
        for (int i = 0; i < WALKING_DOF; i++) {
          int joint = SERVO_MAP[i];  // 8, 12, 9, 13, 11, 15, 10, 14
          float phase = (i < 4) ? 0.0f : sPi;  // front legs (0,1,2,3) = phase 0; back legs (4,5,6,7) = phase π
          targetDeg[i] = DEFAULT_ANGLES_DEG[i] + sAmp * sin(2.0f * sPi * sFreq * t + phase);
          setServo(joint, targetDeg[i]);
        }

        // Step SimActuator with target angles
        simActuator.step(targetDeg);
        delay(sStepMs);

        // Stream CSV: t_ms, cmd[0..7], sim_ang[0..7], sim_vel[0..7]
        port.print((unsigned long)(t * 1000));
        for (int i = 0; i < WALKING_DOF; i++) {
          port.print(","); port.print(targetDeg[i], 2);
        }
        // SimActuator angles
        for (int i = 0; i < WALKING_DOF; i++) {
          port.print(","); port.print(simActuator.pos[i] * RAD2DEG, 2);
        }
        // SimActuator velocities
        for (int i = 0; i < WALKING_DOF; i++) {
          port.print(","); port.print(simActuator.vel[i] * RAD2DEG, 1);
        }
        port.println();

        // Check for abort
        if (port.available()) { port.read(); break; }
      }

      // Return all servos to default rest pose
      for (int i = 0; i < WALKING_DOF; i++) {
        int joint = SERVO_MAP[i];
        setServo(joint, DEFAULT_ANGLES_DEG[i]);
      }
      port.println("SINE TEST DONE");
      break;
    }

    case 'I': {
      // Force IMU recalibration — robot must be flat and still!
      if (port.available() && port.peek() == '\n') port.read();
      if (imuType == IMU_ICM42670) {
        port.println("Calibrating ICM42670... keep flat and still!");
        delay(1000);
        // Reset offsets
        icm.offset_accel[0] = icm.offset_accel[1] = icm.offset_accel[2] = 0;
        icm.offset_gyro[0] = icm.offset_gyro[1] = icm.offset_gyro[2] = 0;
        icm.getOffset(200);
        // Save to NVS
        config.begin("config", false);
        config.putFloat("icm_acc0", icm.offset_accel[0]);
        config.putFloat("icm_acc1", icm.offset_accel[1]);
        config.putFloat("icm_acc2", icm.offset_accel[2]);
        config.putFloat("icm_gyro0", icm.offset_gyro[0]);
        config.putFloat("icm_gyro1", icm.offset_gyro[1]);
        config.putFloat("icm_gyro2", icm.offset_gyro[2]);
        config.end();
        // Re-warm Madgwick
        icm.q[0] = 1; icm.q[1] = 0; icm.q[2] = 0; icm.q[3] = 0;
        for (int i = 0; i < 100; i++) { icm.getImuGyro(); delay(5); }
        imuFilterReady = false;
        port.println("ICM calibration done and saved.");
      } else if (imuType == IMU_MPU6050) {
        port.println("MPU6050 uses stored offsets — re-flash to recalibrate.");
      } else {
        port.println("No IMU detected.");
      }
      break;
    }

    case 'm': {
      // Move single joint: "m joint angle\n" e.g. "m 8 30" or "m 12 -20"
      lastCommandTime = millis();
      unsigned long t0 = millis();
      char buf[30] = {0};
      int idx = 0;
      while ((millis() - t0) < 200 && idx < 29) {
        if (port.available()) {
          char c = port.read();
          if (c == '\n') break;
          buf[idx++] = c;
        }
      }
      buf[idx] = '\0';
      int joint = -1, angle = 0;
      sscanf(buf, "%d %d", &joint, &angle);
      if (joint >= 0 && joint < DOF && !(joint >= 4 && joint < 8)) {
        setServo(joint, (float)angle);
        port.print("j"); port.print(joint);
        port.print("="); port.println(angle);
      } else {
        port.println("err: invalid joint (use 0-3, 8-15)");
      }
      break;
    }

    case 'M': {
      // Move all 8 walking joints: "M s8 s9 s10 s11 k12 k13 k14 k15\n"
      lastCommandTime = millis();
      unsigned long t0 = millis();
      char buf[60] = {0};
      int idx = 0;
      while ((millis() - t0) < 200 && idx < 59) {
        if (port.available()) {
          char c = port.read();
          if (c == '\n') break;
          buf[idx++] = c;
        }
      }
      buf[idx] = '\0';
      int a[8] = {0};
      int n = sscanf(buf, "%d %d %d %d %d %d %d %d",
                     &a[0],&a[1],&a[2],&a[3],&a[4],&a[5],&a[6],&a[7]);
      if (n == 8) {
        for (int i = 0; i < 4; i++) setServo(8+i, (float)a[i]);
        for (int i = 0; i < 4; i++) setServo(12+i, (float)a[4+i]);
        port.print("walk joints:");
        for (int i = 0; i < 8; i++) { port.print(' '); port.print(a[i]); }
        port.println();
      } else {
        port.println("err: need 8 angles (DOF 8-15)");
      }
      break;
    }

    case 'A': {
      // Set action scale: "A0.7\n" sets actionScale=0.7
      lastCommandTime = millis();
      float val = port.parseFloat();
      if (val >= 0.0f && val <= 2.0f) {
        actionScale = val;
        port.print("actionScale="); port.println(actionScale, 2);
      } else {
        port.print("actionScale="); port.print(actionScale, 2);
        port.println(" (usage: A0.0-2.0)");
      }
      break;
    }

    case 'E': {
      // Set EMA smoothing: "E0.3\n" sets actionSmooth=0.3
      lastCommandTime = millis();
      float val = port.parseFloat();
      if (val >= 0.0f && val <= 1.0f) {
        actionSmooth = val;
        port.print("actionSmooth="); port.println(actionSmooth, 2);
      } else {
        port.print("actionSmooth="); port.print(actionSmooth, 2);
        port.println(" (usage: E0.0-1.0)");
      }
      break;
    }

    case 'O': {
      // IMU observation check: heading := now, then print obs[0:6] exactly as the policy
      // would see it ("O w x y z wx wy" at ~20 Hz) until any byte arrives. Servos untouched.
      if (port.available() && port.peek() == '\n') port.read();
      captureYawRef();
      unsigned long last = 0;
      while (!port.available()) {
        readIMU();
        if (millis() - last >= 50) {
          last = millis();
          float obs[POLICY_OBS_SIZE];
          buildObservation(obs);
          port.printf("O %.4f %.4f %.4f %.4f %.3f %.3f\n", obs[0], obs[1], obs[2], obs[3], obs[4], obs[5]);
        }
        delay(2);
      }
      while (port.available()) port.read();
      port.println("O END");
      break;
    }

    case 'Y': {
      // Tap test: "Y <taps> <timeout_s>". The servos keep holding; every tap on the body is recorded by
      // itself (raw gyro + accelerometer at 200 Hz, 0.2 s before to 1.3 s after), then sent as
      // "Y <tap> <us> <gyro x y z dps> <acc x y z g>" in body axes (x forward, y left, z up). Any byte ends it.
      String ya = port.readStringUntil('\n');
      int nTaps = 8, tmo = 90;
      sscanf(ya.c_str(), "%d %d", &nTaps, &tmo);
      nTaps = constrain(nTaps, 1, 8);
      tmo = constrain(tmo, 5, 180);
      if (imuType != IMU_ICM42670) { port.println("Y ERR needs the ICM42670"); break; }
      struct Sample { uint16_t dt; int16_t v[6]; };
      const int PRE = 40, LEN = 300;
      static Sample ring[PRE];
      Sample *tap[8] = {nullptr};
      int got = 0, nRing = 0, fill = -1, quiet = 0;
      float last[6] = {0}, rest[3] = {0, 0, 1};           // acceleration while standing still [g]
      unsigned long t0 = millis(), tPrev = micros();
      port.printf("Y READY %d taps, %d s\n", nTaps, tmo);
      while (!port.available() && got < nTaps && millis() - t0 < (unsigned long)tmo * 1000UL) {
        readIMU();
        float v[6] = {-icm.gx_real, -icm.gy_real, icm.gz_real, -icm.ax_real, -icm.ay_real, icm.az_real};
        if (memcmp(v, last, sizeof v) == 0) { delayMicroseconds(300); continue; }   // no new sample yet
        memcpy(last, v, sizeof v);
        Sample s;
        unsigned long now = micros();
        s.dt = (uint16_t)min(now - tPrev, 65535UL);
        tPrev = now;
        for (int i = 0; i < 6; i++) s.v[i] = (int16_t)lroundf(v[i] * (i < 3 ? 100.0f : 10000.0f));
        if (fill >= 0) {                                  // recording a tap
          tap[got][fill++] = s;
          if (fill == LEN) { got++; fill = -1; nRing = 0; quiet = 0; port.printf("Y TAP %d\n", got); tPrev = micros(); }
          continue;
        }
        if (nRing < PRE) ring[nRing++] = s;
        else { memmove(ring, ring + 1, sizeof(Sample) * (PRE - 1)); ring[PRE - 1] = s; }
        float g = sqrtf(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        float jolt = 0;                                   // a tap from above does not turn the body, it only jolts it
        for (int i = 0; i < 3; i++) jolt += (v[3 + i] - rest[i]) * (v[3 + i] - rest[i]);
        jolt = sqrtf(jolt);
        if (g < 4.0f) for (int i = 0; i < 3; i++) rest[i] += 0.05f * (v[3 + i] - rest[i]);
        if (quiet < PRE) { quiet = g < 4.0f && jolt < 0.06f ? quiet + 1 : 0; continue; }   // calm before the next tap
        if ((g > 10.0f || jolt > 0.12f) && nRing == PRE) {
          tap[got] = (Sample *)malloc(sizeof(Sample) * LEN);
          if (!tap[got]) { port.println("Y ERR memory"); break; }
          memcpy(tap[got], ring, sizeof(Sample) * PRE);
          fill = PRE;
        }
      }
      while (port.available()) port.read();
      for (int k = 0; k < got; k++) {
        unsigned long us = 0;
        for (int i = 0; i < LEN; i++) {
          const Sample &s = tap[k][i];
          us += i ? s.dt : 0;
          port.printf("Y %d %lu %.2f %.2f %.2f %.4f %.4f %.4f\n", k + 1, us, s.v[0] / 100.0f, s.v[1] / 100.0f,
                      s.v[2] / 100.0f, s.v[3] / 10000.0f, s.v[4] / 10000.0f, s.v[5] / 10000.0f);
          delay(4);                                       // Bluetooth drops lines that come faster
        }
      }
      for (int k = 0; k < 8; k++) free(tap[k]);
      port.printf("Y END %d\n", got);
      break;
    }

    case 'Q': {
      // Test the battery protection without a low battery: "Q 6.0" fakes the battery reading
      // (filter included) until reboot; "Q -1" returns to the real reading.
      String qa = port.readStringUntil('\n');
      battSimV = qa.toFloat();
      if (qa.length() == 0) battSimV = -1.0f;
      port.printf("BATTERY SIMULATION %s\n", battSimV >= 0.0f ? qa.c_str() : "off");
      break;
    }

    case 'F': {
      // Servo positions (safe read-back, see readServoPosition): "F\n" = all 8 walking joints,
      // "F <dof>\n" = one. Reply: "FB <dof>:<measured> (cmd <commanded>) ..." in joint degrees,
      // "nan" = no reply. ~25 ms per servo; refused in G mode (commands aren't parsed there).
      String fa = port.readStringUntil('\n');
      fa.trim();
      int only = fa.length() ? fa.toInt() : -1;
      port.print("FB");
      for (int j = 8; j < 16; j++) {
        if (only >= 0 && j != only) continue;
        float a = readServoPosition(j);
        port.printf(" %d:%.1f (cmd %.1f) [%ld %ld %ld]", j, a, currentAng[j],
                    (long)fbRawPw[0], (long)fbRawPw[1], (long)fbRawPw[2]);
        delay(5);
      }
      port.println();
      break;
    }

    case 'W': {
      // Servo speed test (servo_step.h, servoStepTest): "W <dof> <from> <to> <wait_ms>", robot in the air. Reply
      // "W <dof> <from> <to> <wait_ms> <waited_us> <measured deg | nan> <pulse us> <state>" or "W ERR <reason>".
      String wa = port.readStringUntil('\n');
      ServoStep st;
      const char *e = parseServoStep(wa.c_str(), st);
      if (!e && autonomousMode) e = "stop G mode first";
      if (!e && battVolt < BATT_LOW_START_V) e = "battery off or low";
      if (e) { port.printf("W ERR %s\n", e); break; }
      servoStepTest(port, st);
      break;
    }

    case 'K': {
      // Save the current servo calibration offsets (servoCalib, joint-angle degrees, as set
      // with "C <joint> <offset>") to NVS; loadCalibration() reads them at every boot.
      // (`S` is the sine gait test, not save.)
      if (port.available() && port.peek() == '\n') port.read();
      config.begin("config", false);
      size_t n = config.putBytes("calib", servoCalib, DOF);
      config.end();
      port.printf("CALIB SAVED (%u bytes):", (unsigned)n);
      for (int i = 8; i < DOF; i++) port.printf(" %d:%d", i, servoCalib[i]);
      port.println();
      break;
    }

    case 'X': {
      // Self-test: run the active policy on its golden vectors (sim obs -> JAX actions)
      if (port.available() && port.peek() == '\n') port.read();
      float worst = 0.0f;
      unsigned long t0 = micros();
      for (int k = 0; k < pol.nTest; k++) {
        float act[PC_NOUT];
        policyRaw(pol.testObs + k * POLICY_OBS_SIZE, act);
        for (int i = 0; i < PC_NOUT; i++) {
          float e = fabsf(act[i] - pol.testAct[k * PC_NOUT + i]);
          if (e > worst) worst = e;
        }
      }
      unsigned long us = (micros() - t0) / (pol.nTest > 0 ? pol.nTest : 1);
      port.printf("SELFTEST %s n=%d max_err=%.2e infer_us=%lu %s\n", pol.name, pol.nTest, worst, us,
                  (pol.nTest > 0 && worst < 1e-4f) ? "PASS" : "FAIL");
      break;
    }

    case 'U': {
      // Upload over USB or Bluetooth: "U <size> <crc32 hex>\n", then the bytes (receiveUpload). The first four
      // tell what it is: a policy (BRLP -> policy_store.h) or a trajectory (BRLT -> /traj.bin; the policy stays).
      // Any error keeps the current policy / trajectory.
      String args = port.readStringUntil('\n');
      unsigned long size = 0, crcHex = 0;
      if (sscanf(args.c_str(), " %lu %lx", &size, &crcHex) != 2 || size < 64) { port.println("ERR usage: U <size> <crc32hex>"); break; }
      if (autonomousMode) { port.println("ERR stop G mode first"); break; }
      bool isTraj = false;
      File f;
      bool ok = receiveUpload(port, size, crcHex, [&](const uint8_t *d, size_t n, size_t total) -> const char * {
        if (total == 0) {
          isTraj = memcmp(d, "BRLT", 4) == 0;
          if (isTraj) {
            if (size > TRAJ_HEADER + TRAJ_MAX_FRAMES * WALKING_DOF * 2) return "trajectory too long";
            f = LittleFS.open("/traj.tmp", "w");
            if (!f) return "cannot open /traj.tmp";
          } else {
            const char *err = policyStore.beginWrite(size);
            if (err) return err;
          }
        }
        if (isTraj) return f.write(d, n) == n ? nullptr : "write failed";
        return policyStore.write(d, n);
      });
      if (isTraj) {
        f.close();
        uint16_t n = 0; char nm[33];
        const char *e = ok ? checkTrajFile("/traj.tmp", &n, nm) : nullptr;
        if (e) { ok = false; port.printf("ERR trajectory rejected: %s\n", e); }
        if (ok) {
          LittleFS.remove("/traj.bin");
          LittleFS.rename("/traj.tmp", "/traj.bin");
          port.printf("DONE TRAJ %s (%u frames)\n", nm, (unsigned)n);
        } else {
          LittleFS.remove("/traj.tmp");
        }
      } else if (ok) {
        const char *err = policyStore.finish(pol);
        if (err) port.printf("ERR policy rejected: %s\n", err);
        else { policyRam.load(pol); simActuator.reset(); port.printf("DONE %s (%lu bytes)\n", pol.name, size); }
      }
      lastCommandTime = 0;
      break;
    }

    case 'R': {
      // Back to the compiled-in policy; an uploaded one is no longer used.
      if (port.available() && port.peek() == '\n') port.read();
      loadCompiledPolicy();
      policyStore.forget();
      policyRam.load(pol);
      simActuator.reset();
      port.printf("DONE %s (compiled-in)\n", pol.name);
      break;
    }

    case 'G': {
      // Start autonomous RL policy mode: "G\n" or "G <seconds>\n" (policy-phase limit,
      // default 30 s, max 120 s). While running, ANY received byte stops it (see loop()).
      String gArgs = port.readStringUntil('\n');
      gArgs.trim();
      float gSec = gArgs.toFloat();
      if (!autonomousMode) {
        const char *perr = parseCommandProfile(gArgs);
        if (perr) { port.printf("REFUSED: %s\n", perr); break; }
      }
      gRunLimitMs = (gSec > 0.0f) ? (unsigned long)(min(gSec, 120.0f) * 1000.0f) : 30000UL;
      gStartedFromBT = (&port == (Stream *)&SerialBT);
      if (!autonomousMode && battVolt < BATT_LOW_START_V) {
        port.printf("REFUSED: battery %.2f V < %.1f V (low or not connected) -- charge it\n",
                    battVolt, BATT_LOW_START_V);
        break;
      }
      autonomousMode = !autonomousMode;
      if (autonomousMode) {
        // Phase 1: ramp from the current pose into the default stance (see loop()).
        for (int i = 0; i < WALKING_DOF; i++) rampFrom[i] = currentAng[SERVO_MAP[i]];
        lastCommandTime = millis();
        lastStepTime = millis();
        gPhaseStart = millis();
        gPhase = G_RAMP;
        port.printf("AUTONOMOUS ON: ramp to stance (%d ms), hold (%d ms), then policy '%s' for %.1f s. Any key stops.\n",
                    G_RAMP_MS, G_HOLD_MS, pol.name, gRunLimitMs / 1000.0f);
        if (trajMode)
          port.printf("TRAJECTORY '%s': %u frames (%.1f s) instead of the policy\n", trajName,
                      (unsigned)trajFrames, trajFrames * CONTROL_PERIOD_MS / 1000.0f);
        port.print("COMMAND vx [m/s] / kappa [1/m]:");
        for (int k = 0; k < cmdNSeg; k++) port.printf(" %.4f/%+.2f", cmdSegV[k], cmdSegK[k]);
        if (cmdNSeg > 1) port.printf("  (%.1f s each)", cmdHoldMs / 1000.0f);
        port.printf("  dead zone |v| < %.2f, clamp %.2f..%.2f / back %.2f..%.2f, |kappa| <= %.1f%s\n",
                    CMD_DEADZONE, CMD_VX_MIN, CMD_VX_MAX, CMD_VX_BACK_MIN, CMD_VX_BACK_MAX, CMD_CURV_MAX,
                    CMD_CURV_BACK ? "" : " (0 when backward)");
      } else {
        gPhase = G_OFF;
        parkPose();         // zero pose, servos keep holding
        port.println("AUTONOMOUS OFF (parked, holding)");
      }
      break;
    }

    default:
      // Ignore unknown commands, consume until newline
      while (port.available() && port.read() != '\n') {}
      break;
  }
}

void processSerial() {
  processSerialFrom(Serial);
  processSerialFrom(SerialBT);
}

// ============================================================
// Setup & Loop
// ============================================================
void setup() {
  WRITE_PERI_REG(RTC_CNTL_BROWN_OUT_REG, 0);  // disable brownout detector
  // 921600, not 115200: 50 Hz telemetry lines (~260 chars) need ~13 KB/s, more than 115200
  // baud carries; a blocking Serial.write would stretch the 20 ms control period.
  Serial.begin(921600);
  while (!Serial && millis() < 3000) {}  // wait up to 3s for serial
  SerialBT.begin("BittleRLCtrl");  // Bluetooth Classic SPP
  Serial.println("\n=== Bittle RL Controller Firmware ===");
  Serial.println("Bluetooth: BittleRLCtrl");

  servoMutex = xSemaphoreCreateMutex();

  // Policy: the uploaded one if it is valid and belongs to this build, else the compiled-in one.
  loadCompiledPolicy();
  {
    const char *err = policyStore.begin(pol);
    if (err) Serial.printf("Uploaded policy: %s -- using the compiled-in one\n", err);
  }
  if (!LittleFS.begin(true)) Serial.println("LittleFS mount failed -- no trajectories");   // format on first use
  LittleFS.remove("/policy.bin");              // firmware 1.2 and older kept uploaded policies here
  policyRam.load(pol);
  Serial.printf("Policy: %s (%s, weights in %s)\n", pol.name, pol.fromFlash ? "uploaded" : "compiled", policyRam.used() ? "RAM" : "flash");

  loadCalibration();
  attachAllServos();
  Serial.println("Servos attached.");

  restPose();
  simActuator.reset();
  Serial.println("Rest pose set.");

  imuSetup();

  Serial.println("Ready. Commands: v/V (stream on/off), ? (info + IMU), X (policy self-test), U (policy upload), R (back to the compiled-in policy), I (IMU recalib)");
  Serial.println("  c (zero pose), C/K (calib offset/save), m/M (joints), G (autonomous RL); servos are never switched off");
}

// Smoothstep from the last commanded angles of the walking joints to the zero pose (= boot /
// calibration pose). Blocking, ms long. The servos stay powered and hold the pose.
void rampToZero(unsigned long ms) {
  float from[WALKING_DOF];
  for (int i = 0; i < WALKING_DOF; i++) from[i] = currentAng[SERVO_MAP[i]];
  unsigned long t0 = millis();
  while (true) {
    float frac = (millis() - t0) / (float)ms;
    if (frac > 1.0f) frac = 1.0f;
    float sm = frac * frac * (3.0f - 2.0f * frac);
    for (int i = 0; i < WALKING_DOF; i++) setServoRaw(SERVO_MAP[i], from[i] * (1.0f - sm));
    lastCommandTime = millis();
    if (frac >= 1.0f) break;
    delay(CONTROL_PERIOD_MS);
  }
}

// Park after a run: ramp to the zero pose and HOLD it (servos stay powered until power-off).
// Never detach: a detached servo's signal pin floats and the joints thrash (2026-12-11).
// The stop message is printed BEFORE this, so the stop latency seen by the host is unchanged.
void parkPose() {
  rampToZero(PARK_RAMP_MS);
}

// Telemetry line of one control step (policy or trajectory):
// "T <ms> q <4> g <2> jp <8> jv <8> la <8> a <8> cmd <2>\n"
void sendTelemetry(unsigned long loopMs, const float *obs, const float *action) {
    char buf[400];
    int p = 0;
    p += snprintf(buf+p, sizeof(buf)-p, "T %lu", loopMs);
    // obs: quat(4)
    p += snprintf(buf+p, sizeof(buf)-p, " %.4f %.4f %.4f %.4f",
      obs[0], obs[1], obs[2], obs[3]);
    // obs: angvel_scaled(2)
    p += snprintf(buf+p, sizeof(buf)-p, " %.3f %.3f", obs[4], obs[5]);
    // obs: joint_ang_norm(8)
    for (int i = 0; i < 8; i++) p += snprintf(buf+p, sizeof(buf)-p, " %.3f", obs[6+i]);
    // obs: joint_vel_norm(8)
    for (int i = 0; i < 8; i++) p += snprintf(buf+p, sizeof(buf)-p, " %.3f", obs[14+i]);
    // obs: last_action(8) — from obs vector
    for (int i = 0; i < 8; i++) p += snprintf(buf+p, sizeof(buf)-p, " %.3f", obs[22+i]);
    // current action output
    for (int i = 0; i < 8; i++) p += snprintf(buf+p, sizeof(buf)-p, " %.3f", action[i]);
    // speed command in the obs [m/s]
    p += snprintf(buf+p, sizeof(buf)-p, " %.4f %.4f", obs[PC_OBS - 2] * CMD_OBS_SCALE, obs[PC_OBS - 1] * YAW_OBS_SCALE);
    buf[p++] = '\n'; buf[p] = '\0';
    activeSerial->write(buf, p);
}

// One trajectory playback step (G mode, 20 ms): next /traj.bin frame -> action (policy units),
// slew-clamped to TRAJ_SLEW_DEG_S, applied like a policy action (joint limits in applyAction).
void trajStep(unsigned long loopMs) {
  int16_t fr[WALKING_DOF];
  if (trajIndex >= trajFrames || trajFile.read((uint8_t *)fr, sizeof(fr)) != sizeof(fr)) {
    stopAutonomous("trajectory done");
    return;
  }
  trajIndex++;
  cmdNow[0] = 0.0f; cmdNow[1] = 0.0f;
  float obs[POLICY_OBS_SIZE];
  buildObservation(obs);
  float action[PC_ACT];
  const float maxStepDeg = TRAJ_SLEW_DEG_S * CONTROL_PERIOD_MS * 0.001f;
  for (int i = 0; i < PC_ACT; i++) {
    float a = (fr[i] * 0.01f - DEFAULT_ANGLES_DEG[i]) / JOINT_RANGE_DEG[i];
    float da = maxStepDeg / JOINT_RANGE_DEG[i];
    if (a > lastAction[i] + da) a = lastAction[i] + da;
    if (a < lastAction[i] - da) a = lastAction[i] - da;
    action[i] = a;
  }
  applyAction(action);
  for (int i = 0; i < PC_ACT; i++) {
    float vel_rad = (action[i] - lastAction[i]) * JOINT_RANGE_DEG[i] * DEG2RAD / (CONTROL_PERIOD_MS * 0.001f);
    float vn = vel_rad / JOINT_VEL_MAX;
    actionVelNorm[i] = (vn > 1.0f) ? 1.0f : ((vn < -1.0f) ? -1.0f : vn);
    lastAction[i] = action[i];
  }
  if (streaming) sendTelemetry(loopMs, obs, action);
}

void stopAutonomous(const char *reason) {
  autonomousMode = false;
  gPhase = G_OFF;
  if (trajFile) trajFile.close();
  trajMode = false;
  Serial.printf("EMERGENCY STOP (%s)\n", reason);
  if (SerialBT.hasClient()) SerialBT.printf("EMERGENCY STOP (%s)\n", reason);
  parkPose();
  Serial.println("PARKED (zero pose, holding)");
  timing.print(Serial);
  if (SerialBT.hasClient()) SerialBT.println("PARKED (zero pose, holding)");
}

bool killRequested() {
  // ANY byte on any link stops autonomous mode. Checked before AND after the IMU read, and
  // commands are never parsed while autonomous -- in an earlier firmware a byte arriving
  // during readIMU() went to processSerial(), was dropped as an unknown command, and the
  // robot kept walking after the host had disconnected.
  if (Serial.available() || SerialBT.available()) {
    while (Serial.available()) Serial.read();
    while (SerialBT.available()) SerialBT.read();
    return true;
  }
  return false;
}

void loop() {
  updateBattery();
  checkDeepDischarge();             // every mode: protect the battery from deep discharge
  if (autonomousMode && battVolt < BATT_LOW_STOP_V) { stopAutonomous("battery low"); return; }
  if (autonomousMode) {
    if (killRequested()) { stopAutonomous("key"); return; }
    if (gStartedFromBT && !SerialBT.hasClient()) { stopAutonomous("bluetooth disconnected"); return; }
    if (gPhase == G_RUN && millis() - gPhaseStart >= gRunLimitMs) { stopAutonomous("run time limit"); return; }
  }

  bool updated = readIMU();
  if (updated && streaming && !autonomousMode) {
    printIMUStream();
  }
  if (autonomousMode) {
    if (killRequested()) { stopAutonomous("key"); return; }
  } else {
    processSerial();
  }

  // Autonomous RL policy control loop at 50Hz
  if (autonomousMode) {
    unsigned long now = millis();
    if (now - lastStepTime >= CONTROL_PERIOD_MS && gPhase != G_RUN) {
      lastStepTime = now;
      lastCommandTime = now;  // keep safety timer alive
      if (gPhase == G_RAMP) {
        float frac = (now - gPhaseStart) / (float)G_RAMP_MS;
        if (frac > 1.0f) frac = 1.0f;
        float sm = frac * frac * (3.0f - 2.0f * frac);   // smoothstep
        for (int i = 0; i < WALKING_DOF; i++)
          setServoRaw(SERVO_MAP[i], rampFrom[i] + (DEFAULT_ANGLES_DEG[i] - rampFrom[i]) * sm);
        if (frac >= 1.0f) { gPhase = G_HOLD; gPhaseStart = now; }
      } else if (gPhase == G_HOLD) {
        for (int i = 0; i < WALKING_DOF; i++) setServoRaw(SERVO_MAP[i], DEFAULT_ANGLES_DEG[i]);
        if (now - gPhaseStart >= G_HOLD_MS) {
          // Same start state as a sim episode: default pose, zero actions, heading = 0.
          captureYawRef();
          resetPolicyState(0.0f, 0.0f);
          gPhase = G_RUN;
          gPhaseStart = now;
          gStanding = false;
          cmdRequested = -1.0f;
          if (trajMode) {
            trajFile = LittleFS.open("/traj.bin", "r");
            if (!trajFile || !trajFile.seek(TRAJ_HEADER)) { stopAutonomous("trajectory file"); return; }
            trajIndex = 0;
            activeSerial->println("TRAJECTORY RUNNING");
          } else {
            timing.reset();
            activeSerial->println("POLICY RUNNING");
          }
        }
      }
    }
    if (gPhase == G_RUN && now - lastStepTime >= CONTROL_PERIOD_MS) {
      float stepDt = (now - lastStepTime) * 0.001f;   // real control period (heading reference)
      lastStepTime = now;
      lastCommandTime = now;  // keep safety timer alive
      if (trajMode) { trajStep(now - (lastStepTime - CONTROL_PERIOD_MS)); return; }

      // 0) Joystick command (emulated: constant, sweep or course). Dead zone -> stance hold.
      int seg = requestedSegment(now - gPhaseStart);
      float vReq = cmdSegV[seg], kReq = cmdSegK[seg];
      if (DROP_MAX_CM > 0.0f) ikDropStep(ikState, dropRequested, DROP_MAX_CM, CONTROL_PERIOD_MS * 0.001f);
      if (!POLICY_LIFT_BACKWARD && vReq < 0.0f) liftRequested = 0.0f;
      if (LIFT_MAX_CM > 0.0f) ikLiftStep(ikState, liftRequested, LIFT_MAX_CM, CONTROL_PERIOD_MS * 0.001f);
      if (vReq != cmdRequested || kReq != cmdRequestedK) {
        cmdRequested = vReq; cmdRequestedK = kReq;
        activeSerial->printf("CMD %.4f m/s kappa %+.2f 1/m (t %.1f s)\n", vReq, kReq, (now - gPhaseStart) / 1000.0f);
      }
      const bool spin = TURN_ON_SPOT && fabsf(vReq) < CMD_DEADZONE && fabsf(kReq) >= 0.9f * POLICY_SPIN_MIN;
      const bool stand = fabsf(vReq) < CMD_DEADZONE && !spin;
      if (stand) {
        if (!gStanding) {                    // policy pose -> default stance
          gStanding = true;
          gStandStart = now;
          for (int i = 0; i < WALKING_DOF; i++) standFrom[i] = currentAng[SERVO_MAP[i]];
          activeSerial->println("STAND (command in dead zone)");
        }
      }
      if (gStanding) {
        float frac = (now - gStandStart) / (float)STAND_RAMP_MS;
        if (frac > 1.0f) frac = 1.0f;
        float sm = frac * frac * (3.0f - 2.0f * frac);
        float stance[8];
        stanceDeg(stance);                   // follows the body height, also while standing
        for (int i = 0; i < WALKING_DOF; i++)
          setServoRaw(SERVO_MAP[i], standFrom[i] + (stance[i] - standFrom[i]) * sm);
        if (stand || frac < 1.0f) return;   // stay until the stance is reached
        // Resume walking from the stance exactly like a sim episode start: the current heading
        // becomes the new reference (like psi_ref = 0 at an episode start).
        gStanding = false;
        captureYawRef();
        resetPolicyState(ikState.drop, ikState.lift);
        activeSerial->println("WALK");
      }
      if (vReq > 0) cmdNow[0] = vReq < vxFwdMin() ? vxFwdMin() : (vReq > vxFwdMax() ? vxFwdMax() : vReq);
      else cmdNow[0] = vReq > CMD_VX_BACK_MAX ? CMD_VX_BACK_MAX : (vReq < -vxBackMax() ? -vxBackMax() : vReq);
      float kap = kReq < -CMD_CURV_MAX ? -CMD_CURV_MAX : (kReq > CMD_CURV_MAX ? CMD_CURV_MAX : kReq);
      if (cmdNow[0] < 0 && !CMD_CURV_BACK) kap = 0.0f;   // backward curves not trained yet
      cmdNow[1] = kap * cmdNow[0];                     // yaw rate [rad/s]
      if (TURN_ON_SPOT) {
        if (spin) cmdNow[0] = 0.0f;
        const float lim = yawMaxNow(cmdNow[0]), w = spin ? kReq : kReq * cmdNow[0];
        cmdNow[1] = w < -lim ? -lim : (w > lim ? lim : w);
      }

      const unsigned long tStep = micros();
      timing.period.add((uint32_t)(stepDt * 1e6f + 0.5f));

      // 1) Build observation from IMU + SimActuator + last action + command
      float obs[POLICY_OBS_SIZE];
      buildObservation(obs);

      // 2) Run policy inference
      float action[PC_ACT];
      const unsigned long tNet = micros();
      policyInference(obs, action);
      timing.net.add(micros() - tNet);

      // 2b) EMA smoothing on actions
      for (int i = 0; i < PC_ACT; i++)
        action[i] = actionSmooth * lastAction[i] + (1.0f - actionSmooth) * action[i];

      // 2c) Scale down action magnitude for speed control
      for (int i = 0; i < PC_ACT; i++)
        action[i] *= actionScale;

      // 3) Apply action to servos via SimActuator (physics-filtered)
      // Note: softPwmTask on Core 0 handles walking servo PWM and reads feedback round-robin
      applyAction(action);

      // 4) Compute action-derivative velocity and store action
      for (int i = 0; i < PC_ACT; i++) {
        float vel_rad = (action[i] - lastAction[i]) * JOINT_RANGE_DEG[i] * DEG2RAD / (CONTROL_PERIOD_MS * 0.001f);
        float vn = vel_rad / JOINT_VEL_MAX;
        actionVelNorm[i] = (vn > 1.0f) ? 1.0f : ((vn < -1.0f) ? -1.0f : vn);
        lastAction[i] = action[i];
      }

      // 5) Heading reference turns with the commanded yaw rate (env: psi_ref += omega * dt);
      //    omega = 0 (straight) leaves it at the heading captured at the start.
      //    Anti-wind-up: at most YAW_REF_MAX_ERR_DEG ahead of the measured heading (robot turning
      //    slower than commanded: 30 deg error froze the policy on 2026-12-11).
      quatYawStep(yawRef, cmdNow[1], stepDt);
      {
        float qNow[4], wbNow[3];
        imuToMujoco(qNow, wbNow);
        yawRefLimit(yawRef, qNow, YAW_REF_MAX_ERR_DEG * DEG2RAD);
      }

      timing.step.add(micros() - tStep);

      // 6) Full telemetry every step when streaming (~50Hz)
      if (streaming) sendTelemetry(now - (lastStepTime - CONTROL_PERIOD_MS), obs, action);
    }
  }

}
