// Host harness for firmware/*/policy_core.h and pad_map.h (built by tests/test_firmware.py).
//   fw_harness selftest <policy.bin>   -> "OK <name> <max_err>"  or  "ERR <message>"
//   fw_harness rollout  <policy.bin>   stdin: line 1 "yawref w x y z omega0" (omega0 = yaw-rate
//                                      command of the first obs), then per control step
//                                      "q0 q1 q2 q3 wx wy wz a0..a7 vx omega" (state after the step,
//                                      action applied in it, command of the next obs); the heading
//                                      reference advances by the previous obs' omega * dt;
//                                      stdout per step: obs[32] then policy(obs)[8]
#include <cstdio>
#include <cstring>
#include <vector>

#include "../firmware/bittle_rl_dualshock/policy_core.h"
#include "../firmware/bittle_rl_dualshock/pad_map.h"

static std::vector<uint8_t> readFile(const char *path) {
  std::vector<uint8_t> buf;
  FILE *f = fopen(path, "rb");
  if (!f) return buf;
  fseek(f, 0, SEEK_END);
  buf.resize(ftell(f));
  fseek(f, 0, SEEK_SET);
  if (fread(buf.data(), 1, buf.size(), f) != buf.size()) buf.clear();
  fclose(f);
  return buf;
}

int main(int argc, char **argv) {
  if (argc != 3) { fprintf(stderr, "usage: fw_harness selftest|rollout policy.bin\n"); return 2; }
  std::vector<uint8_t> blob = readFile(argv[2]);
  PolicyCfg pol;
  const char *err = parsePolicyBlob(blob.data(), blob.size(), pol);
  if (err) { printf("ERR %s\n", err); return 0; }

  if (strcmp(argv[1], "pad") == 0) {
    // stdin lines "axisX axisY" -> stdout "vx kappa"
    long ax, ay;
    while (scanf("%ld %ld", &ax, &ay) == 2) {
      float v, k;
      padToCommand((int32_t)ax, (int32_t)ay, v, k);
      printf("%.7f %.7f\n", v, k);
    }
    return 0;
  }
  if (strcmp(argv[1], "trigger") == 0) {
    long b;                                  // stdin: raw L2 / R2 values -> stdout 0..1
    while (scanf("%ld", &b) == 1) printf("%.7f\n", padTrigger((int32_t)b));
    return 0;
  }
  if (strcmp(argv[1], "yawlimit") == 0) {
    // stdin lines "psi_ref psi_imu max_err" [rad] -> stdout limited psi_ref [rad]
    float pr, pi_, me;
    while (scanf("%f %f %f", &pr, &pi_, &me) == 3) {
      float yRef[4] = {cosf(0.5f * pr), 0, 0, sinf(0.5f * pr)};
      float q[4] = {cosf(0.5f * pi_), 0, 0, sinf(0.5f * pi_)};
      yawRefLimit(yRef, q, me);
      printf("%.7f\n", 2.0f * atan2f(yRef[3], yRef[0]));
    }
    return 0;
  }
  if (strcmp(argv[1], "selftest") == 0) {
    float worst = 0;
    for (int k = 0; k < pol.nTest; k++) {
      float act[PC_NOUT];
      mlpForward(pol, pol.testObs + k * PC_OBS, act);
      for (int i = 0; i < PC_NOUT; i++) {
        float e = fabsf(act[i] - pol.testAct[k * PC_NOUT + i]);
        if (e > worst) worst = e;
      }
    }
    printf("OK %s %.3e\n", pol.name, worst);
    return 0;
  }

  if (strcmp(argv[1], "ikrollout") == 0) {
    // action_space "ik" (build with -DPOLICY_IK): stdin line 1 "yawref w x y z omega0 ff rate_s",
    // then per env step t: "vx_t omega_t a0..a6 q0..q3 wx wy wz vx_next omega_next" (command the
    // policy saw, its raw action, IMU state after the step, command of the next obs); stdout per
    // step: joint-space action[8], obs[PC_OBS] of the next step, policy(obs)[PC_NOUT].
    float yawRef[4], omegaPrev = 0, rateS = 0.3f, dphiMax = 0.0f, dphiRate = 0.3f;
    int ff = 1;
    if (scanf(" yawref %f %f %f %f %f %d %f %f %f", &yawRef[0], &yawRef[1], &yawRef[2], &yawRef[3], &omegaPrev,
              &ff, &rateS, &dphiMax, &dphiRate) != 9) return 3;
    SimActuator sim(&pol);
    sim.reset();
    IkState ik;
    ikReset(ik, pol);
    float cmdCur[2], a[PC_NOUT], q[4], wb[3], cmdNext[2], jact[PC_ACT];
#ifdef IK_DROP_MAX_CM
    // + "drop_0" after the first line: the body height at the start; every step line ends with the
    // height target (here: the env's next applied drop, so the firmware's rate limit must allow it)
    float drop0, dropTarget, stance[PC_ACT];
    if (scanf("%f", &drop0) != 1) return 3;
    ikReset(ik, pol, drop0);
    ikStanceDeg(ik, stance);
    sim.reset(stance);
#endif
#ifdef IK_LIFT_MAX_CM
    // + "lift_0"; every step line ends with "drop target, lift target". The lift target may be the raw
    // trigger value: the firmware has to apply the rate limit and the priority of the body height.
    float liftTarget;
    if (scanf("%f", &ik.lift) != 1) return 3;
#endif
    while (true) {
      int n = scanf("%f %f", &cmdCur[0], &cmdCur[1]);
      for (int k = 0; k < PC_NOUT; k++) n += scanf("%f", &a[k]);
      for (int k = 0; k < 4; k++) n += scanf("%f", &q[k]);
      for (int k = 0; k < 3; k++) n += scanf("%f", &wb[k]);
      n += scanf("%f %f", &cmdNext[0], &cmdNext[1]);
      if (n != 2 + PC_NOUT + 4 + 3 + 2) break;
#ifdef IK_DROP_MAX_CM
      if (scanf("%f", &dropTarget) != 1) break;
#endif
#ifdef IK_LIFT_MAX_CM
      if (scanf("%f", &liftTarget) != 1) break;
#endif
      ikStep(ik, pol, a, cmdCur, ff != 0, rateS, jact, dphiMax, dphiRate);
      float deg[PC_ACT];
      actionToTargets(pol, jact, deg);
      sim.step(deg);
      quatYawStep(yawRef, omegaPrev, pol.dt * pol.nFrames);
      omegaPrev = cmdNext[1];
      float obs[64], out[PC_NOUT];
#ifdef IK_DROP_MAX_CM
      ikDropStep(ik, dropTarget, IK_DROP_MAX_CM, pol.dt * pol.nFrames);
#endif
#ifdef IK_LIFT_MAX_CM
      ikLiftStep(ik, liftTarget, IK_LIFT_MAX_CM, pol.dt * pol.nFrames);
#endif
      buildObsCoreIk(pol, q, yawRef, wb, jact, sim, ik, cmdNext, obs, dphiMax);
      mlpForward(pol, obs, out);
      for (int k = 0; k < PC_ACT; k++) printf("%.9g ", jact[k]);
      for (int k = 0; k < PC_OBS; k++) printf("%.9g ", obs[k]);
      for (int k = 0; k < PC_NOUT; k++) printf("%.9g ", out[k]);
      printf("\n");
    }
    return 0;
  }

  // rollout: same order as the firmware loop -- apply action (SimActuator steps), then build
  // the next observation from the IMU state and the last action, then run the policy on it.
  float yawRef[4];
  float omegaPrev = 0;
  if (scanf(" yawref %f %f %f %f %f", &yawRef[0], &yawRef[1], &yawRef[2], &yawRef[3], &omegaPrev) != 5) return 3;
  SimActuator sim(&pol);
  sim.reset();
  float q[4], wb[3], act[PC_ACT], cmd[2] = {0, 0};
  while (true) {
    int n = 0;
    for (int k = 0; k < 4; k++) n += scanf("%f", &q[k]);
    for (int k = 0; k < 3; k++) n += scanf("%f", &wb[k]);
    for (int k = 0; k < PC_ACT; k++) n += scanf("%f", &act[k]);
    n += scanf("%f %f", &cmd[0], &cmd[1]);
    if (n != 4 + 3 + PC_ACT + 2) break;
    quatYawStep(yawRef, omegaPrev, pol.dt * pol.nFrames);   // the firmware loop: after each step
    omegaPrev = cmd[1];
    float deg[PC_ACT];
    actionToTargets(pol, act, deg);
    sim.step(deg);
    float obs[64], out[PC_NOUT];
    buildObsCore(pol, q, yawRef, wb, act, sim, cmd, obs);
    mlpForward(pol, obs, out);
    for (int k = 0; k < PC_OBS; k++) printf("%.9g ", obs[k]);
    for (int k = 0; k < PC_NOUT; k++) printf("%.9g ", out[k]);
    printf("\n");
  }
  return 0;
}
