# Developer notes

## Repository layout

| Path | What |
|---|---|
| `bittle_rl_controller/env.py` | Brax / MuJoCo-MJX environment: IK gait layer, commands, rewards, observations |
| `bittle_rl_controller/ik_gait_gen.py` | gait generator: feed-forward gait, foot path, 2-link IK |
| `bittle_rl_controller/config.py` | all settings with their defaults (= the released baseline) |
| `bittle_rl_controller/train.py` | PPO training (Brax), checkpoints, early stop |
| `bittle_rl_controller/symmetry.py` | mirror-symmetry loss |
| `bittle_rl_controller/evaluate.py` | sim rollout, tracking report, video, viewer |
| `bittle_rl_controller/export.py` | policy → `policy_weights.h` / `policy.bin` for the firmware |
| `bittle_rl_controller/firmware_model.py` | Python reference of the firmware math (tests compare it with the C++) |
| `bittle_rl_controller/model/bittle.xml` | MuJoCo model of Bittle with the measured values |
| `firmware/bittle_rl_dualshock/` | DualShock firmware (main variant) |
| `firmware/bittle_rl_dev/` | developer firmware (USB / Bluetooth serial) |
| `firmware/*/policy_core.h` | policy network, IK layer and observation builder (identical in both sketches) |
| `pretrained/bittle_crawl/` | the released policy (1.1, with body height): params, config, model snapshot, export |
| `pretrained/bittle_walk/` | the 1.0 policy (normal height only) |
| `tools/robot.py` | host tool for both firmwares (info, calibration, upload, runs, telemetry) |
| `tools/ckpt_scan.py` | compare checkpoints of runs at fixed commands |
| `modal_train/` | training on a Modal cloud GPU |
| `tests/` | `pytest tests` — env, gait, symmetry, export, and the firmware C++ compiled with g++ |

## Training details

* PPO (Brax) with 8192 parallel environments, episodes of 5 s (250 steps), 60 M steps.
  An L40S or A100 GPU needs about 8 minutes, plus a few minutes of JIT compilation.
* Commands are re-sampled every 2–5 s, also within an episode:
  * forward 0.03–0.20 m/s;
  * 30 % backward 0.03–0.20 m/s;
  * curvature ±2.5 1/m (radius ≥ 0.4 m), with 25 % straight commands;
  * with `bittle_crawl.yaml`, a body height 0–2 cm below normal, with its own timer (see below).
* Rewards, with the weights in `config.py`:
  * **speed tracking** along a heading reference that turns with the commanded yaw rate;
  * **turn-rate tracking**;
  * **heading error and sideways drift**;
  * **body roll**;
  * **smoothness** of the gait parameters;
  * a **penalty for joint speeds above 900°/s**;
  * a **fall cost**.
* Sim-to-real:
  * a measured servo model (P1S: kp, torque limit, damping, armature, friction);
  * 40 ms dead time of the joint targets;
  * the measured masses and battery position;
  * joint-velocity observations from the same actuator model the firmware runs;
  * a mirror-symmetry loss (no preferred side).
* The critic sees privileged state that the policy does not: body velocity, paw contacts, swing timing.
* `ppo.seed` changes the result noticeably. Train two seeds and pick the better one: video,
  `tools/ckpt_scan.py`, and the robot.

```bash
python tools/ckpt_scan.py runs/my_walk_s0 runs/my_walk_s1 --from 50
python tools/ckpt_scan.py runs/my_walk_s0 --from 50 --cmds 0.10:0:0,0.10:0:2,0.15:2.5:2     # speed:curvature:drop [cm]
```

### Body height (crawling)

`command.drop_max_cm` turns the height command on (2.0 in `configs/bittle_crawl.yaml`, 0 = off).

* The drop is applied in the IK (`ik_gait_gen.lowered_stance`), rate-limited to the full range in
  0.3 s. The network can't change it, so no height reward is needed.
* Per cm of drop the front paws move 1 cm and the rear paws 0.25 cm forward, and the rear swing
  gets 0.25 cm flatter. This keeps the shoulders and hips away from their limits.
* The policy gets one more input (40 instead of 39): the applied drop / `drop_max_cm`.
* The height is drawn every 1–4 s, independent of speed and curve: 35 % normal, 20 % lowest, the
  rest in between. Episodes also start lowered.
* At the lowest position the front knee servos come down to the floor. The model has no floor
  contact for them, so check the clearance there before you increase `drop_max_cm`.
* `export.py --cmd-vx-low FWD BACK` can lower the top speeds at the lowest position.

## Firmware

Both sketches run the same `policy_core.h`:

* the MLP;
* the IK layer;
* the observation builder;
* a load-free servo model for the joint-velocity observation.

Every constant comes from the exported policy header. `X` runs the policy on golden vectors
from the sim and prints `SELFTEST ... PASS`.

The input size is fixed when the firmware is compiled. The shipped firmware takes policies **with**
body height. For a policy without it (`bittle_walk`), export its header into the sketch and flash once:

```bash
python -m bittle_rl_controller.export --run pretrained/bittle_walk --cmd-vx-back-max 0.10 \
    --header firmware/bittle_rl_dualshock/policy_weights.h      # or firmware/bittle_rl_dev/policy_weights.h
```

The DualShock firmware takes only the compiled-in policy. The Bluetooth gamepad stack needs the
RAM that the upload buffer would use.

### Developer firmware

* Listens on USB (921600 baud) and on Bluetooth serial (device name `BittleRLCtrl`).
* Policies can be uploaded without reflashing; they are stored in LittleFS and survive a reboot:

  ```bash
  python -m bittle_rl_controller.export --run runs/my_walk --no-header
  python tools/robot.py upload --run runs/my_walk            # or --bt
  python tools/robot.py info                                 # SELFTEST ... PASS
  ```

* Runs with telemetry (CSV): the robot ramps into the stance, then walks the command program.
  **Ctrl-C, or any byte sent to the robot, stops it.**

  ```bash
  python tools/robot.py run --cmd 0.10 --seconds 10
  python tools/robot.py run --cmd -0.06 --curv 2.0 --seconds 8
  python tools/robot.py run --cmd 0.10 --drop 1.5 --seconds 10     # 1.5 cm lower
  python tools/robot.py run --program 4 0.10 0 0.15 2.5 -0.06 0 -0.06 -2.0
  ```

### Serial commands (both firmwares)

| Command | Effect |
|---|---|
| `?` | info: policy, IMU, battery, calibration offsets |
| `X` | policy self-test |
| `c` | calibration pose (all joints 0°, smooth ramp) |
| `C <dof> <deg>` | change one joint's zero offset by `deg` (relative) |
| `K` | save the calibration offsets (NVS, kept across firmware changes) |
| `I` | IMU calibration (ICM42670): robot flat and still |
| `G [s] ...` | developer firmware: walk with the policy for `s` seconds (see `tools/robot.py run`) |

**The firmware never switches the servos off.** A stop ramps to the calibration pose and holds it.
Switch the robot off to relax the joints.

Battery protection:

| Battery voltage | Effect |
|---|---|
| below 7.0 V | no start |
| below 6.8 V | the policy stops |
| below 6.4 V | the robot parks and sleeps |

## Changing the model or the gait layer

The firmware must compute exactly what the env computes. If you change the observation, the IK
layer or the actuator model, change all three places together, then run `pytest tests`:

* `env.py` / `ik_gait_gen.py`;
* `policy_core.h`, in both sketches;
* `firmware_model.py`.

The tests compare these three:

* `test_firmware.py` and `test_firmware_drop.py` compile `policy_core.h` with g++ and replay an env
  rollout through it, without and with body height.
* `test_baseline_trace.py` checks that the env still reproduces the environment `bittle_walk` was
  trained in.
