// Closed-loop simulation for tools/fit_model.py: the firmware's own policy core (policy_core.h) drives
// the MuJoCo model (C library), with the robot's IMU filter. Built and called by fit_model.py.
//   fit_sim <policy.bin> <model.xml> <commands.txt> < parameter lines > float32 output
// commands.txt: per control step "vx omega drop_cm lift_cm". Parameter line, see struct Par. Output per
// parameter line: steps x OUT float32. Below 0.02 m/s the robot stands and restarts like the firmware.
#include <mujoco/mujoco.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "../firmware/bittle_rl_dualshock/policy_core.h"

struct Par {
  double k, c, play;          // soft legs: stiffness [N m/rad], damping [N m s/rad], play +- [deg]
  double com, batt, height;   // centre of gravity of the whole robot to the left / forward / up [mm]
  double imu;                 // IMU zero error, roll [deg], + = reads right side down
  double slopeX, slopeY;      // floor slope: downhill forward / to the left [deg]
  double upR, loR;            // calibration error of the right legs: upper, lower joints [deg]
  double servo[8];            // angle error of each servo [deg], policy joint order
  double friction;            // paw on floor (absolute)
  double kp;                  // servo stiffness [N m/rad]
  double gear;                // play of every servo gear, total [deg] (joints gear_* in the model)
  double pawT, pawD;          // paw contact: time constant [s], damping ratio (MuJoCo solref)
  double filter;              // 1: IMU orientation from the firmware's filter, 0: exact orientation
  long seed;                  // start noise
};
enum { OUT = 15 };            // roll, pitch (as measured) [deg], roll / pitch rate [rad/s], phase, true roll,
                              // x, y [m], yaw [deg], paw heights LF RF LB RB [m], commanded rear lag [cycles],
                              // swing share

static void qmul(const double a[4], const double b[4], double o[4]) { mju_mulQuat(o, a, b); }

struct Madgwick {             // bittle's petoi_icm42670p.cpp: beta 40 deg/s, zeta 2 deg/s
  float q[4] = {1, 0, 0, 0}, gb[3] = {0, 0, 0};
  void update(const double acc[3], const double gyr[3], float dt) {
    const float beta = sqrtf(0.75f) * 40.0f * 0.017453293f, zeta = sqrtf(0.75f) * 2.0f * 0.017453293f;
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

static int jid(const mjModel *m, const char *n) { return mj_name2id(m, mjOBJ_JOINT, n); }
static double rollOf(const double *q) { return atan2(2 * (q[0] * q[1] + q[2] * q[3]), 1 - 2 * (q[1] * q[1] + q[2] * q[2])) * 57.29577951; }
static double pitchOf(const double *q) { double s = 2 * (q[0] * q[2] - q[3] * q[1]); return asin(s > 1 ? 1 : (s < -1 ? -1 : s)) * 57.29577951; }
static double yawOf(const double *q) { return atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] * q[2] + q[3] * q[3])); }

static int gUnstable = 0;     // MuJoCo warnings (unstable simulation); they must not end up in the output
static void onWarning(const char *) { gUnstable++; }

int main(int argc, char **argv) {
  mju_user_warning = onWarning;
  if (argc != 4) { fprintf(stderr, "usage: fit_sim policy.bin model.xml commands.txt\n"); return 2; }
  std::vector<uint8_t> blob;
  {
    FILE *f = fopen(argv[1], "rb");
    if (!f) return 3;
    fseek(f, 0, SEEK_END);
    blob.resize(ftell(f));
    rewind(f);
    if (fread(blob.data(), 1, blob.size(), f) != blob.size()) return 3;
    fclose(f);
  }
  PolicyCfg pol;
  const char *err = parsePolicyBlob(blob.data(), blob.size(), pol);
  if (err) { fprintf(stderr, "policy: %s\n", err); return 3; }
  char e[500];
  mjModel *m0 = mj_loadXML(argv[2], nullptr, e, sizeof e);
  if (!m0) { fprintf(stderr, "model: %s\n", e); return 3; }
  std::vector<float> cmd;
  { FILE *f = fopen(argv[3], "r"); float v; while (f && fscanf(f, "%f", &v) == 1) cmd.push_back(v); if (f) fclose(f); }
  const int N = (int)cmd.size() / 4;
  const char *servo[8] = {"joint_left_upper_arm", "joint_left_lower_arm", "joint_right_upper_arm", "joint_right_lower_arm",
                          "joint_left_upper_leg", "joint_left_lower_leg", "joint_right_upper_leg", "joint_right_lower_leg"};
  const char *leg[4] = {"LF", "RF", "LB", "RB"};
  int act[8], qa[8], body = mj_name2id(m0, mjOBJ_BODY, "body"), site[4];
  for (int i = 0; i < 8; i++) {
    int j = jid(m0, servo[i]); qa[i] = m0->jnt_qposadr[j]; act[i] = -1;
    for (int a = 0; a < m0->nu; a++) if (m0->actuator_trnid[2 * a] == j) act[i] = a;
  }
  for (int k = 0; k < 4; k++) { char n[32]; snprintf(n, 32, "site_paw_%s", leg[k]); site[k] = mj_name2id(m0, mjOBJ_SITE, n); }
  std::vector<float> out((size_t)N * OUT);
  Par p;
  auto readPar = [&p]() {
    double *v[] = {&p.k, &p.c, &p.play, &p.com, &p.batt, &p.height, &p.imu, &p.slopeX, &p.slopeY, &p.upR, &p.loR,
                   &p.servo[0], &p.servo[1], &p.servo[2], &p.servo[3], &p.servo[4], &p.servo[5], &p.servo[6], &p.servo[7],
                   &p.friction, &p.pawT, &p.pawD, &p.kp, &p.gear, &p.filter};
    for (double *x : v) if (scanf("%lf", x) != 1) return false;
    return scanf("%ld", &p.seed) == 1;
  };
  while (readPar()) {
    mjModel *m = mj_copyModel(nullptr, m0);
    mjData *d = mj_makeData(m);
    double ratio = m->body_subtreemass[body] / m->body_mass[body];
    m->body_ipos[3 * body + 1] += p.com * 0.001 * ratio;
    m->body_ipos[3 * body] += p.batt * 0.001 * ratio;
    m->body_ipos[3 * body + 2] += p.height * 0.001 * ratio;
    for (int k = 0; k < 4; k++) {
      char n[32]; snprintf(n, 32, "flex_%s", leg[k]); int j = jid(m, n);
      if (j >= 0) { m->jnt_stiffness[j] = p.k; m->dof_damping[m->jnt_dofadr[j]] = p.c; }
      snprintf(n, 32, "play_%s", leg[k]); j = jid(m, n);
      if (j >= 0) { m->jnt_range[2 * j] = -p.play / 57.29577951; m->jnt_range[2 * j + 1] = p.play / 57.29577951; }
    }
    for (int j = 0; j < m->njnt; j++) {
      const char *n = mj_id2name(m, mjOBJ_JOINT, j);
      if (n && !strncmp(n, "gear_", 5)) { m->jnt_range[2 * j] = -0.5 * p.gear / 57.29577951; m->jnt_range[2 * j + 1] = 0.5 * p.gear / 57.29577951; }
    }
    double sx = p.slopeX / 57.29577951, sy = p.slopeY / 57.29577951;
    m->opt.gravity[0] = 9.81 * sin(sx); m->opt.gravity[1] = 9.81 * sin(sy); m->opt.gravity[2] = -9.81 * sqrt(1 - sin(sx) * sin(sx) - sin(sy) * sin(sy));
    for (int a = 0; a < m->nu; a++) { m->actuator_gainprm[mjNGAIN * a] = p.kp; m->actuator_biasprm[mjNBIAS * a + 1] = -p.kp; }
    mj_setConst(m, d);
    mj_resetData(m, d);
    srand48(p.seed);
    double off[8] = {0, 0, p.upR, p.loR, 0, 0, p.upR, p.loR};
    for (int i = 0; i < 8; i++) off[i] += p.servo[i];
    for (int g = 0; g < m->ngeom; g++) { m->geom_friction[3 * g] = p.friction; m->geom_solref[2 * g] = p.pawT; m->geom_solref[2 * g + 1] = p.pawD; }
    float stance[8], target[8];
    SimActuator sim(&pol);
    IkState ik;
    ikReset(ik, pol, cmd[2], cmd[3]);
    ikStanceDeg(ik, stance);
    sim.reset(stance);
    d->qpos[2] -= 0.01 * cmd[2];
    for (int i = 0; i < 8; i++) d->qpos[qa[i]] = (stance[i] + off[i] + 2.0 * (drand48() - 0.5)) / 57.29577951;
    Madgwick mad;
    double qImu[4] = {cos(p.imu / 114.591559), sin(p.imu / 114.591559), 0, 0}, qm[4], gyro[3];
    { double g[3] = {m->opt.gravity[0], m->opt.gravity[1], m->opt.gravity[2]}, up[3] = {-g[0], -g[1], -g[2]}, z[3] = {0, 0, 1}, ax[3], q0[4];
      mju_cross(ax, up, z); double s = mju_normalize3(ax), an = asin(s / 9.81 > 1 ? 1 : s / 9.81);   // earth frame: z along -gravity
      mju_axisAngle2Quat(q0, ax, an); double q1[4]; qmul(q0, qImu, q1); for (int i = 0; i < 4; i++) mad.q[i] = (float)q1[i]; }
    double qEarth[4];
    { double q1c[4]; mju_negQuat(q1c, qImu); double t[4] = {mad.q[0], mad.q[1], mad.q[2], mad.q[3]}; qmul(t, q1c, qEarth); }
    float buf[2][8];
    for (int b = 0; b < 2; b++) for (int i = 0; i < 8; i++) buf[b][i] = stance[i];
    auto physics = [&](const float *tgt) {        // one control step, dead time 2 steps
      float now[8];
      for (int i = 0; i < 8; i++) { now[i] = buf[0][i]; buf[0][i] = buf[1][i]; buf[1][i] = tgt[i]; }
      for (int i = 0; i < 8; i++) d->ctrl[act[i]] = (now[i] + off[i]) / 57.29577951;
      for (int s = 0; s < pol.nFrames; s++) {
        mj_step(m, d);
        double a[3] = {d->qacc[0] - m->opt.gravity[0], d->qacc[1] - m->opt.gravity[1], d->qacc[2] - m->opt.gravity[2]}, qi[4], qc[4], f[3], gy[3], c[4];
        qmul(d->qpos + 3, qImu, qi); mju_negQuat(qc, qi); mju_rotVecQuat(f, a, qc);
        for (int i = 0; i < 3; i++) { f[i] /= 9.81; f[i] = f[i] > 2 ? 2 : (f[i] < -2 ? -2 : f[i]); }
        mju_negQuat(c, qImu); mju_rotVecQuat(gy, d->qvel + 3, c);
        mad.update(f, gy, (float)m->opt.timestep);
        for (int i = 0; i < 3; i++) gyro[i] = gy[i];
      }
      if (p.filter > 0.5) for (int i = 0; i < 4; i++) qm[i] = mad.q[i];
      else { double t[4]; qmul(qEarth, d->qpos + 3, t); qmul(t, qImu, qm); }
    };
    for (int t = 0; t < 50; t++) physics(stance);         // the firmware's hold before the policy starts
    float yawRef[4], lastAct[8] = {0}, obs[PC_OBS], raw[PC_NOUT], qf[4], wf[3];
    auto readImu = [&]() { for (int i = 0; i < 4; i++) qf[i] = (float)qm[i]; for (int i = 0; i < 3; i++) wf[i] = (float)gyro[i]; };
    readImu(); quatYawOnly(qf, yawRef);
    for (int i = 0; i < 8; i++) lastAct[i] = (stance[i] - pol.defaultDeg[i]) / pol.rangeDeg[i];
    bool standing = false;
    for (int t = 0; t < N; t++) {
      const float *c = &cmd[4 * t];
      float cm[2] = {c[0], c[1]};
#ifdef IK_DROP_MAX_CM
      if (t) ikDropStep(ik, c[2], IK_DROP_MAX_CM, 0.02f);
#endif
#ifdef IK_LIFT_MAX_CM
      if (t) ikLiftStep(ik, c[3], IK_LIFT_MAX_CM, 0.02f);
#endif
      readImu();
      if (fabsf(c[0]) < 0.02f) {
        standing = true; ikStanceDeg(ik, stance); physics(stance);
      } else {
        if (standing) {
          standing = false; quatYawOnly(qf, yawRef); ikReset(ik, pol, ik.drop, ik.lift); ikStanceDeg(ik, stance); sim.reset(stance);
          for (int i = 0; i < 8; i++) lastAct[i] = (stance[i] - pol.defaultDeg[i]) / pol.rangeDeg[i];
        }
        buildObsCoreIk(pol, qf, yawRef, wf, lastAct, sim, ik, cm, obs, 0.1f);
        float *o = &out[(size_t)t * OUT];
        double q[4] = {qf[0], qf[1], qf[2], qf[3]};
        o[0] = rollOf(q); o[1] = pitchOf(q); o[2] = obs[4] / pol.angFactor; o[3] = obs[5] / pol.angFactor; o[4] = ik.phase;
        mlpForward(pol, obs, raw);
        ikStep(ik, pol, raw, cm, true, 0.3f, lastAct, 0.1f, 0.3f);
        actionToTargets(pol, lastAct, target);
        sim.step(target);
        physics(target);
        quatYawStep(yawRef, cm[1], 0.02f);
        readImu(); yawRefLimit(yawRef, qf, 15.0f * 0.017453293f);
      }
      float *o = &out[(size_t)t * OUT];
      if (standing) { double q[4] = {qf[0], qf[1], qf[2], qf[3]}; o[0] = rollOf(q); o[1] = pitchOf(q); o[2] = wf[0]; o[3] = wf[1]; o[4] = 0; }
      o[5] = rollOf(d->qpos + 3); o[6] = d->qpos[0]; o[7] = d->qpos[1]; o[8] = yawOf(d->qpos + 3) * 57.29577951;
      for (int k = 0; k < 4; k++) o[9 + k] = d->site_xpos[3 * site[k] + 2];
      o[13] = ik.params[8] + 0.5f * (ik.dphi[2] - ik.dphi[0] + ik.dphi[3] - ik.dphi[1]); o[14] = ik.params[7];
    }
    if (gUnstable) for (float &v : out) v = NAN;      // unusable parameters
    gUnstable = 0;
    fwrite(out.data(), sizeof(float), out.size(), stdout);
    mj_deleteData(d); mj_deleteModel(m);
  }
  return 0;
}
