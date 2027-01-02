# Developer notes

## Repository layout

| Path | What |
|---|---|
| `bittle_rl_controller/env.py` | Brax / MuJoCo-MJX environment: IK gait layer, commands, rewards, observations |
| `bittle_rl_controller/ik_gait_gen.py` | gait generator: feed-forward gait, foot path, 2-link IK |
| `bittle_rl_controller/terrain.py` | slopes and rough ground for training |
| `bittle_rl_controller/config.py` | all settings with their defaults (robot model = `bittle.xml`) |
| `bittle_rl_controller/train.py` | PPO training (Brax), checkpoints, early stop |
| `bittle_rl_controller/symmetry.py` | mirror-symmetry loss |
| `bittle_rl_controller/evaluate.py` | sim rollout, tracking report, video, viewer |
| `bittle_rl_controller/export.py` | policy → `policy_weights.h` / `policy.bin` for the firmware |
| `bittle_rl_controller/firmware_model.py` | Python reference of the firmware math (tests compare it with the C++) |
| `bittle_rl_controller/model/bittle.xml` | MuJoCo model of Bittle with the values measured on 2026-12-21 (see its comment) |
| `firmware/bittle_rl_dualshock/` | DualShock firmware (main variant) |
| `firmware/bittle_rl_dev/` | developer firmware (USB / Bluetooth serial) |
| `firmware/*/policy_core.h` | policy network, IK layer and observation builder (identical in both sketches) |
| `firmware/*/policy_store.h`, `partitions.csv` | uploaded policies in flash, small ones copied to RAM (identical in both sketches) |
| `firmware/*/imu_burst.h`, `step_timing.h` | fast sensor read, measured computing times (identical in both sketches) |
| `firmware/bittle_rl_dualshock/bt_serial.h` | Bluetooth serial port next to the gamepad |
| `pretrained/bittle_step/` | the 1.2 policy, in both firmwares (higher steps, body height, lean): params, config, model snapshot, export |
| `pretrained/bittle_step_64_48_32/` | small policy with the same functions as `bittle_step`; tested only in simulation so far |
| `pretrained/bittle_crawl/` | the 1.1 policy (with body height) |
| `pretrained/bittle_walk/` | the 1.0 policy (normal height only) |
| `tools/robot.py` | host tool for both firmwares (info, calibration, upload, runs, telemetry, servo speed test) |
| `tools/servo_speed.py` | servo top speed from the step test of `robot.py servospeed` |
| `tools/fit_model.py`, `tools/fit_sim.cpp`, `tools/fit_worker.py`, `modal_train/fit_modal.py` | fit model values to recordings of Bittle (feed-forward walks, finger taps) |
| `tools/ckpt_scan.py` | compare checkpoints of runs at fixed commands |
| `tools/film/` | film of a training: the robots at several of its stages, to the horizon |
| `modal_train/` | training on a Modal cloud GPU |
| `tests/` | `pytest tests` — env, gait, symmetry, export, and the firmware C++ compiled with g++ |

## Training details

* PPO (Brax) with 8192 parallel environments, episodes of 5 s (250 steps), 60 M steps.
  An L40S or A100 GPU needs about 8 minutes, plus a few minutes of JIT compilation.
* Commands are re-sampled every 2–5 s, also within an episode:
  * forward 0.03–0.20 m/s;
  * 30 % backward 0.03–0.20 m/s;
  * curvature ±2.5 1/m (radius ≥ 0.4 m), with 25 % straight commands;
  * with `bittle_crawl.yaml`, a body height 0–2 cm below normal, with its own timer (see below);
  * with `bittle_step.yaml`, a body height 0–1.4 cm and higher steps 0–1.75 cm, each with its own timer (the
    lift is 0 while the body is lowered; with lift the forward range narrows to 0.03–0.08 m/s).
* Rewards, with the weights in `config.py`:
  * **speed tracking** along a heading reference that turns with the commanded yaw rate;
  * **turn-rate tracking**;
  * **heading error and sideways drift**;
  * **body roll**;
  * **smoothness** of the gait parameters;
  * a **penalty for joint speeds above 900°/s**;
  * a **fall cost**.
* Sim-to-real:
  * a measured servo model (`bittle.xml`: top speed from the servo step test, torque limit from the datasheet);
  * 40 ms dead time of the joint targets;
  * the measured masses and the centre of gravity from the kitchen scale (`bittle_step`: varied by ±4 / ±2 mm
    per episode, `model.cog_rand_mm`; the critic sees the offset);
  * joint-velocity observations from the same actuator model the firmware runs;
  * a mirror-symmetry loss (no preferred side).
* The critic sees privileged state that the policy does not: body velocity, paw contacts, swing timing.
* `ppo.seed` changes the result noticeably. Train two seeds and pick the better one: video,
  `tools/ckpt_scan.py`, and the robot.

```bash
python tools/ckpt_scan.py runs/my_walk_s0 runs/my_walk_s1 --from 50
python tools/ckpt_scan.py runs/my_walk_s0 --from 50 --cmds 0.10:0:0,0.10:0:2,0.15:2.5:2     # speed:curvature:drop [cm]
```

### Smaller policy

`configs/bittle_step_32_16.yaml` trains `bittle_step` with two hidden layers (32, 16) and 15 policy outputs instead
of 30 (`network.state_dependent_std: false`). By default brax's policy also outputs how much each action is varied
while training; here that is one learned number per action, which stays in `params.pkl`. `export.py` fills the
unused half of the last layer with zeros, so `policy.bin` works in the developer firmware as it is.
Compiled-in policies may have two to four layers.

`pretrained/bittle_step_64_48_32` is a trained small policy (hidden layers 64, 48, 32; 7,999 instead of 16,958
numbers; config `configs/bittle_step_64_48_32.yaml`, seed 4, trained from scratch). It has four layers and runs in both
firmwares without a change. **It is tested only in simulation so far, not on a robot.** The compiled-in policy is still
`bittle_step`. To try it, [upload it](#upload-a-policy-without-flashing); `infer_us` in the answer is the computing time
of the network.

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

### Film of a training

`tools/film` shows a training on rough ground: 64 robots at five of its stages, repeated to the horizon, in front of a sun into which
a thread runs from every robot. All robots share one policy, and it learns from what all of them experience.

```bash
python -m tools.film --run runs/my_run --out runs/check --look plain --pictures 0:150        # quick check, 6 s
python -m tools.film --run runs/my_run --out runs/film --name my_run --font Bangers-Regular.ttf
```

* `--run` needs the checkpoints of a training (`params_<step>.pkl`) with `terrain.walls`. `pretrained/` only has the last one.
* Needs ffmpeg, `opencv-python-headless`, `pillow` and, without a screen, OSMesa (`apt install libosmesa6`). The title looks best in
  [Bangers](https://fonts.google.com/specimen/Bangers) (not part of this repository); without `--font` Pillow's own font is used.
* Steps: `simulate.py` (~2 min per stage), `draw.py` (`anime.py` is the look), `finish.py` (sun, threads, waves). On 4 CPU cores the
  film of 35 s takes about an hour. It skips what is already in `--out`, so it can be stopped and go on later.
* **Real:** the policies, their random variations and when a robot falls. **For the film only:** all walk forward, a robot stays down
  after a fall and its tile sinks, and a robot without a fall keeps its ground.

## Firmware

Both sketches run the same `policy_core.h`:

* the MLP;
* the IK layer;
* the observation builder;
* a load-free servo model for the joint-velocity observation.

Every constant comes from the exported policy header. `X` runs the policy on golden vectors
from the sim and prints `SELFTEST ... PASS`.

The input size is fixed when the firmware is compiled. The shipped firmware takes policies like
`bittle_step` (43 inputs: body height, higher steps, two lean values). For another layout (`bittle_crawl`,
`bittle_walk`), export its header into the sketch and flash once:

```bash
python -m bittle_rl_controller.export --run pretrained/bittle_crawl --cmd-vx-back-max 0.10 \
    --header firmware/bittle_rl_dualshock/policy_weights.h      # or firmware/bittle_rl_dev/policy_weights.h
```

### Rough ground: `bittle_rough`

`pretrained/bittle_rough` walks on slopes, paving, cables and small stairs. Its 12 outputs move every paw by itself, 50 times a
second: up to 2 cm forward / back, up to 2 cm up / down and a small phase shift. The gait itself comes from the command. It has
its own input and output layout, so it needs its own build of the firmware. **Not yet tested on a robot.**

```bash
python scripts/fetch_firmware_deps.py                      # once: the third-party drivers
POLICY=bittle_rough firmware/flash_dualshock.sh PORT       # arduino-cli
python scripts/make_sketch.py bittle_rough                 # or: a ready sketch for the Arduino IDE (prints the folder)
firmware/flash_dualshock.sh PORT                           # back to bittle_step
```

The normal sketch stays as it is, and so does the servo calibration on the robot. `X` answers `SELFTEST bittle_rough ... PASS`.
Header: exported with `--cmd-vx-back-max 0.10 --shoulder-max 75` (the knee servos clear the body, as in `bittle_step`).

Once this firmware is on the robot, other policies with the same inputs, outputs and paw settings can be [sent over
Bluetooth](#upload-a-policy-without-flashing). Policies of the `bittle_step` kind are refused, and the other way round. The weights
are stored neuron by neuron (`policy.bin` version 3), so the network takes 64,000 instead of 185,000 instructions.

Simulation (original MuJoCo with solid steps, 6 m track with a hill, 2 cm bumps, cables, paving and four 2 cm steps), with the 75°
limit:

| | Finished | Fell |
|---|---|---|
| normal | 9 of 12 | 2 of 12 |
| servos react after 14 / 20 / 30 / 40 ms instead of 8 | 6 of 6 each | 0 |
| tilt wrong by up to 1.5°, noisy sensor | 3 of 6 | 0 of 6 |
| the same and servos after 14 ms | 4 of 6 | 2 of 6 |

So calibrate the IMU on a level floor first (`I`, or `tools/robot.py imucal`).

First tests on the robot, one step at a time, battery charged, a hand ready to catch it and Cross to stop:

1. Hold Bittle in the air and walk slowly: the legs must move smoothly, no servo may hum or hit the body. Tilt it a little by
   hand: the paws have to react.
2. Flat floor with grip: stand, walk slowly, curves, then L2 and R2.
3. A 1 cm edge (a thin book that can't slide) with R2, slowly and straight on.
4. A gentle slope, then 1.5 cm and 2 cm edges.

### One layer of 64: `bittle_stairs_64`

`pretrained/bittle_stairs_64` does the same with one hidden layer of 64 neurons (3,404 instead of 15,980 numbers), trained with
more and higher stairs (`configs/bittle_stairs_64_ahead.yaml`, seed 2). Same inputs and outputs as `bittle_rough`, so the two can be
exchanged over Bluetooth. **Not yet tested on a robot.**

```bash
POLICY=bittle_stairs_64 firmware/flash_dualshock.sh PORT                 # once over USB
python tools/robot.py --bt upload --run pretrained/bittle_stairs_64      # or: onto a robot with the bittle_rough firmware
```

| 6 m track with R2, 75° limit | Finished | Fell |
|---|---|---|
| normal | 11 of 12 | 0 |
| servos react after 14 / 20 / 30 / 40 ms instead of 8 | 6 / 6 / 6 / 4 of 6 | 0 / 0 / 0 / 2 |
| tilt wrong by up to 1.5°, noisy sensor | 6 of 6 | 0 |
| the same and servos after 14 ms | 4 of 6 | 0 |

The paw corrections of these networks jump by 1 to 2 mm from step to step. If the servos hum or get warm, stop:
the command `E0.3` (`E0` = off) smooths the joint angles until the next restart, but it also delays them and is not tested
with these policies.

**Speed.** In firmware built for these policies (`IK_PAWS`):

* The weights of networks up to 32 kB are copied to RAM at the start and after an upload (`PolicyRam`). `?` shows `weights=RAM`.
  Larger networks, or too little free memory: they run from the flash as before, with the same results.
* The ICM42670 is read with one I2C transfer instead of four (`imu_burst.h`), only when a new sample can be there.
* `?` and the end of every walk print the measured times: `TIME us mean/max: imu .. net .. step .. period ..`.

| Per step, emulated ESP32 | Instructions |
|---|---|
| network | 15,800 (`bittle_rough`: 64,000) |
| inputs, paws and legs, servo model | 16,400 |

### Tight curves and turning on the spot: `bittle_turn_64`

`pretrained/bittle_turn_64` (`configs/bittle_turn_64.yaml`, seed 2) also turns on the spot, up to 69°/s, and walks curves down to
about 10 cm radius. Same network size, inputs and outputs as `bittle_stairs_64`. **Not yet tested on a robot.**

```bash
POLICY=bittle_turn_64 firmware/flash_dualshock.sh PORT                 # once over USB: sets up the stick for turning
```

* **Stick:** sideways = turn on the spot; forward and sideways = the tightest curve at that speed; backward as before (like a car).
  With full R2 it turns at most 31°/s.
* **Limit:** yaw rate <= `POLICY_YAW_MAX` - `POLICY_YAW_MAX_PER_V` × speed (1.2 rad/s, 3.5 rad/m; `command.yaw_max`, `yaw_max_per_v`).
* **Developer firmware:** `G 10 0 1.0` turns on the spot: with speed 0 the second number is the yaw rate [rad/s].
* The stick mapping belongs to the firmware. In this firmware other uploaded policies turn on the spot too: `bittle_stairs_64` does it on flat
  ground, but falls on uneven ground at full speed.

| Simulation, 3 runs each of 7 s | `bittle_turn_64` | `bittle_stairs_64` |
|---|---|---|
| on the spot 69°/s, flat / bumps / paving, falls | 0 of 18 | 8 of 18 |
| 6 m track with R2, finished | 22 of 24 | 24 of 24 |
| the same with the 75° limit | 10 of 12 | 11 of 12 |
| ... servos after 20 / 30 / 40 ms | 5 / 5 / 3 of 6 | 6 / 6 / 4 of 6 |
| ... tilt wrong by up to 1.5°, noisy sensor | 4 of 6 | 6 of 6 |

### Calm on easy ground, R2 for rough ground: `bittle_calm_64`

`pretrained/bittle_calm_64` (`configs/bittle_calm_64.yaml`, seed 2) is the successor of `bittle_turn_64`: the same inputs, outputs, size
and stick, and a calmer walk. **Not yet tested on a robot.**

```bash
POLICY=bittle_calm_64 firmware/flash_dualshock.sh PORT                 # once over USB
```

* **R2 is the gait switch.** Without it the paws lift only 1 / 1.3 cm (front / rear): for ground up to about 0.7 cm. For everything
  higher (bumps, paving, cables, steps) pull R2.
* **Basic gait without R2:** the hind legs follow 0.34 instead of 0.25 of a cycle later (`model.ik_lag`). That gives 1.3 times the way
  per cycle (`ik_lag_gain`), so the rhythm is slower, and the body rocks far less.
* **One smoothness penalty** (`reward.fac_jitter`, back and forth of the servo targets) instead of four. At 3 the servo targets tremble by
  +-1.0°, as those of `bittle_step`.
* **The basic gait belongs to the firmware, not to `policy.bin`.** Upload only policies trained with the same `ik_lag`, `ik_lag_gain` and
  `ik_swing_h_cm`; `bittle_rough`, `bittle_stairs_64` and `bittle_turn_64` have the same size and are accepted, but would walk on the wrong gait.

| Simulation, 6 m track, R2 on bumps, cables, paving and steps | Finished | Fell |
|---|---|---|
| normal | 22 of 24 | 0 |
| with the 75° limit | 11 of 12 | 0 |
| ... servos after 20 / 30 ms instead of 8 | 4 / 6 of 6 | 0 |
| ... tilt wrong by up to 1.5°, noisy sensor | 6 of 6 | 0 |
| ... the same and servos after 14 ms | 5 of 6 | 0 |
| on the spot 69°/s, flat / bumps / paving (7 s each) | 18 of 18 | 0 |

Slow tight curves on paving without R2 are the weak spot: 3 of 6 fell (5 cm/s, 57°/s).

### Every leg with its own clock: `bittle_clocks_64`

`pretrained/bittle_clocks_64` (`configs/bittle_clocks_64.yaml`, seed 1) is an alternative to `bittle_calm_64`, closer to ANYmal (Lee et al.
2020): the same basic gait, paw corrections, stick and R2, but every leg has its own clock and runs up to 50 % faster or slower
(`model.ik_leg_clocks`). The network finds the footfall order itself; with R2 it goes about halfway to a trot. **Not yet tested on a robot.**

```bash
POLICY=bittle_clocks_64 firmware/flash_dualshock.sh PORT               # once over USB
```

* **Its own firmware** (`IK_LEG_CLOCKS`, 44 inputs): policies of the other kinds are refused on upload, and the other firmwares refuse this one.
  Back to `bittle_calm_64`: flash that one again.
* **Weaker than `bittle_calm_64`** with a tilted, noisy motion sensor, on stairs, and for fast turns on uneven paving without R2. Test
  `bittle_calm_64` on the robot first.
* Seed 2 of the same training never finished the track (0 of 12).

| Simulation, 6 m track with R2 and the 75° limit, finished (fell) | `bittle_clocks_64` | `bittle_calm_64` |
|---|---|---|
| normal | 10 of 12 (0) | 11 of 12 (0) |
| servos after 20 / 30 ms instead of 8 | 3 (0) / 5 (1) of 6 | 4 (0) / 6 (0) of 6 |
| tilt wrong by up to 1.5°, noisy sensor | 3 of 6 (0) | 6 of 6 (0) |
| the same and servos after 14 ms | 2 of 6 (0) | 5 of 6 (0) |
| on the spot 69°/s, flat / bumps / paving (7 s each) | 16 of 18 (2) | 18 of 18 (0) |

### Upload a policy without flashing

Works with both firmwares, over Bluetooth or USB. Flash the firmware once over USB (it also sets up the flash area for
uploads), then:

```bash
python tools/robot.py --bt upload --run pretrained/bittle_step_64_48_32
python tools/robot.py --bt builtin                    # back to the compiled-in policy
```

* It takes a few seconds and ends with `SELFTEST ... PASS`. Bittle must not be walking. The policy stays after power-off.
* For your own run, write its `policy.bin` first: `python -m bittle_rl_controller.export --run runs/my_walk --no-header`.
* **Pair once:** switch Bittle on, leave the gamepad off (Bittle is visible only without one) and pair with
  `BittleRLCtrl`. Linux: `--bt`. Windows: `--bt-mac AA:BB:CC:DD:EE:FF`, or the COM port that Windows creates (`--port COM5`).
  macOS: `--port /dev/cu.BittleRLCtrl`. Without `--bt` the tool uses USB. The tool needs only `pip install pyserial`.
* Changed from one firmware to the other? Remove `BittleRLCtrl` from the computer's Bluetooth list and pair again: the two
  firmwares keep their pairings separately.
* Anyone nearby can pair with Bittle and send commands, as with Petoi's firmware. A byte that arrives while it walks stops it.
* A broken or wrong upload changes nothing: the new policy goes into a second slot and is used only after its checksum
  and self-test passed.
* After you flash another build of the firmware, Bittle starts with the policy compiled into that build.

Tested: the store on a simulated flash (`tests/test_policy_store.py`) and on an emulated ESP32 (Espressif's QEMU), and the
Bluetooth part of the DualShock firmware with the original BTstack and Bluepad32 sources on a simulated radio link.
**Not yet tested on a robot.**

### Developer firmware

* Listens on USB (921600 baud) and on Bluetooth serial (device name `BittleRLCtrl`).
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
| `X` | policy self-test, computing time |
| `U <size> <crc32>` | upload a policy (use `tools/robot.py upload`) |
| `R` | back to the compiled-in policy |
| `c` | calibration pose (all joints 0°, smooth ramp) |
| `C <dof> <deg>` | change one joint's zero offset by `deg` (relative) |
| `K` | save the calibration offsets (NVS, kept across firmware changes) |
| `I` | IMU calibration (ICM42670): robot flat and still |
| `G [s] ...` | developer firmware: walk with the policy for `s` seconds (see `tools/robot.py run`) |
| `F [dof]` | developer firmware: read the servo positions (one servo at a time, its signal line is released for at most 15 ms) |
| `W <dof> <from> <to> <ms>` | developer firmware: servo speed test, robot held in the air: one step within ±30°, one position reading after `ms` (use `tools/robot.py servospeed`) |

**The firmware never switches the servos off.** A stop ramps to the calibration pose and holds it.
The position read-back (`F`, `W`) releases one signal line for at most 15 ms and always reconnects it.

Servo speed test (all 8 joints took ~5 minutes; hold Bittle in the air, the legs must swing ±30° freely):

```bash
python tools/robot.py --bt servospeed --dof 15 11 --out runs/servo_speed/back_left.csv
python tools/servo_speed.py runs/servo_speed/back_left.csv     # top speed (slope), dead time, braking distance
```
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
  trained in; `test_model.py` that each config rebuilds the model of its pretrained run.

## Rough ground, 240 Hz (simulation only)

`configs/bittle_rough.yaml` (240 Hz), `bittle_rough_50hz.yaml` and `bittle_rough_hard.yaml` (50 Hz; slopes up to 20°, ground up
to 2 cm rough). The firmware runs them at 50 Hz ([`bittle_rough`](#rough-ground-bittle_rough)), not at 240 Hz (`export.py` refuses).

Two runs of `bittle_rough_50hz` (60M steps, 9 minutes each on an L40S), the better one against `bittle_step` on 400 grounds at full
difficulty (10°, 1 cm), same commands: no falls instead of 13; median 92 % instead of 83 % of the commanded way, on rough
slopes 86 % instead of 65 %. On flat ground it rolls a little more (3.3° instead of 2.6°). Simulation only.

* **Ground** (`terrain.py`): 25 % flat, 25 % slopes up to 10°, 25 % rough up to 1 cm (bumps, paving with 12 and 6 cm
  plates, cables), 25 % both. High and low rows of plates alternate, and half of the paving starts run along the joint
  between two rows, so that the left and right paws walk at different heights. New for
  every episode, in a random direction, and harder or easier depending on how the last episode went
  (`terrain.curriculum`). Every paw gets its own plane, moved under it before every physics step.
* **12 policy outputs** (`model.ik_mode: paws`), after Lee et al. 2020 (ANYmal, arXiv 2010.11251), with two instead of three
  directions per paw because Bittle has no sideways joint. The gait itself comes from the command.

  | Outputs | What | Range |
  |---|---|---|
  | 0–3 | paw forward / back (LF RF LB RB), also on the ground | ±2 cm |
  | 4–7 | paw up / down, also on the ground | ±2 cm |
  | 8–11 | phase shift per leg | ±10 % of a cycle |

* **Dead time** 8 ms instead of 40: an estimated 5 ms in the servo and about 3 ms for computing and the servo pulse.
* Off in all configs so far, new for every episode if set: grip 0.3–0.8 (`terrain.grip`), servo strength ±15 %, tilt error
  ±1.5° and sensor noise (`model.servo_strength_rand`, `tilt_bias_deg`, `tilt_noise_deg`, `gyro_noise`).
* **Friction:** the default solver lets the walking robot slip far too much on slopes (12° uphill: 3.5 instead of 7.4 cm/s
  without a policy). `bittle_rough_hard` uses half the time step, only paws and shins as contacts and 0.58 × 1.2 friction
  for the pyramidal cone: 0.7 instead of 2.2 cm/s error. Runs before that learned on too slippery slopes.
* **Body height** (`reward.fac_body_height`): without it the policy shortens all legs by 1.2 cm on every ground.
* The body may roll on a side slope: anything between level and parallel to the ground costs nothing.

## Robot model

`model/bittle.xml` holds the model of `bittle_step`, measured on Bittle on 2026-12-21:

| Value | How |
|---|---|
| total 249 g, battery 58 g | kitchen scale |
| centre of gravity | kitchen scale, robot standing in the walking stance, scaled to 249 g: front / rear paws 133 / 116 g, right / left 130 / 119 g = 3.9 mm in front of the geometric centre and 1.3 mm to the right; battery turned by 180° (connector to the front) and locked in the first position counted from the back of the belly slot; the model places the battery body so that the whole robot matches |
| servo top speed 1000°/s (1320°/s measured without load), slowing down over the last 26° | `robot.py servospeed` on all 8 joints, Bittle in the air |
| servo torque limit 0.3 N m | P1S datasheet |
| grip 0.58 | the paws start to slide on wood at 30° |
| rigid legs | the simplest model that matches the recorded walks (soft legs: `model.leg_flex_*`) |

`configs/bittle_walk.yaml` (and the configs built on it) sets the model of versions 1.0 / 1.1 again.
