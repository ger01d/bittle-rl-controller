# Changelog

## Unreleased

* **Policies over Bluetooth, also with the DualShock firmware:** `tools/robot.py --bt upload --run ...` sends a policy
  without flashing, `builtin` goes back to the compiled-in one. Uploaded policies now have their own flash area and run
  from there: up to 128 kB (so `bittle_step` fits) and 70 kB more free RAM in the developer firmware. Checksum and
  self-test before a policy is used; a broken upload keeps the old one. Not yet tested on a robot.
  **Flash once over USB** to get the new flash layout. The servo calibration stays; policies and trajectories uploaded to
  the developer firmware before have to be uploaded again.
* **Small policy** `pretrained/bittle_step_64_48_32` (hidden layers 64, 48, 32; 7,999 instead of 16,958 numbers) with the
  functions of `bittle_step`; tested only in simulation so far. The firmwares still compile in `bittle_step`. Config
  `configs/bittle_step_64_48_32.yaml`.
* **Rough ground and 240 Hz, simulation only:** `terrain.py` with slopes up to 10° and ground up to 1 cm rough, paw
  corrections instead of gait parameters (`model.ik_mode: paws`, 12 outputs), `model.control_hz`, `model.act_delay_ms`,
  `ppo.gae_lambda`; configs `bittle_rough.yaml`, `bittle_rough_50hz.yaml` and the harder
  `bittle_rough_hard.yaml` (20°, 2 cm); settings for changing grip, servo strength and sensor errors (off). Existing
  configs behave exactly as before.
* **Real edges in the rough-ground training** (`terrain.walls`, `configs/bittle_rough_walls.yaml`): paving and stairs stop a
  paw that arrives too low, and the helper plane under the body no longer carries the shins.
* **New policy `pretrained/bittle_rough` for rough ground** (40 inputs, 12 outputs: every paw forward / up and its phase) and
  the firmware for it: `IK_PAWS` in `policy_core.h`, `scripts/make_sketch.py`, `POLICY=bittle_rough firmware/flash_dualshock.sh`.
  Checked in simulation and on an emulated ESP32, **not yet on a robot**. The firmwares still compile in `bittle_step`, and
  their machine code is the same as before.
* **New policy `pretrained/bittle_stairs_64`:** rough ground and stairs with one hidden layer of 64 neurons. Same firmware layout
  as `bittle_rough`. Firmware for these policies: weights in RAM, one sensor transfer instead of four, measured times in `?`.
  `bittle_step` keeps its sensor code. Checked in simulation and on an emulated ESP32, **not yet on a robot**.
* **Tight curves and turning on the spot:** `command.yaw_max`, `p_spin`, policy `pretrained/bittle_turn_64` and the stick mapping for it
  (stick sideways = turn on the spot, up to 69°/s). Simulation only so far. Older policies are driven as before.
* **New policy `pretrained/bittle_calm_64`:** R2 as a gait switch for rough ground (`command.lift_from_cm`), a calmer basic gait without it
  (`model.ik_lag`), and one smoothness penalty instead of four (`reward.fac_jitter`). Checked in simulation and on an emulated ESP32,
  **not yet on a robot**. Tried and left off by default: the rhythm as an output (`model.ik_rhythm`), averaged outputs (`model.ik_average`).
* **Floors of any grip** in the training: `terrain.grip_any` (`configs/bittle_calm_64_grip.yaml`, experiment). Slippery floors need
  `model.solver_steps: 8`: with 4, the fast simulation makes the robot fall by mistake.
* **The network makes the steps itself** (experiment, `configs/bittle_loops_64.yaml`): with `model.ik_march` the basic gait only lifts the
  paws on the spot, as ANYmal's. It learned to tremble along at 8 Hz instead of walking. `configs/bittle_shape_64.yaml` (`model.ik_loop`):
  the network shapes the loops and the rhythm, the step clock draws them. Simulation only, the firmware can't run
  these two.
* **New policy `pretrained/bittle_clocks_64`: every leg has its own clock** (`model.ik_leg_clocks`, `configs/bittle_clocks_64.yaml`), as
  ANYmal's: the basic gait of `bittle_calm_64`, but each leg runs up to 50 % faster or slower, so the network finds the footfall order
  itself. 44 inputs, 12 outputs, firmware `IK_LEG_CLOCKS`. An alternative to `bittle_calm_64`, not its successor: more natural,
  weaker on stairs and with a bad motion sensor. Checked in simulation and on an emulated ESP32, **not yet on a robot**.
* **Faster, and time in the air** (experiments): `configs/bittle_clocks_64_fast.yaml` trains up to 0.30 m/s; `configs/bittle_clocks_64_air.yaml`
  (`model.ik_air_time`) has one more output, how long the paws are in the air (0.2 .. 0.5 of the cycle), so that the network can also trot.
  Simulation only, the firmware can't run `ik_air_time` yet. Result (2 seeds each, 12 runs on the 6 m track; `bittle_clocks_64` 10, its
  seed 2 0): up to 0.30 m/s 4 and 3, with time in the air 0 and 2, the same up to 0.20 m/s (`bittle_clocks_64_air_20.yaml`) 0 and 0. Good in
  fast curves, but none climbs well; the networks choose 0.20 .. 0.25, hardly ever more. Above about 0.25 m/s all of them, and `bittle_calm_64`,
  come close to a trot anyway.
* **Swinging paws higher than the edges ahead** (`reward.fac_clearance`, experiment `configs/bittle_clocks_64_clear.yaml`), as in ANYmal's
  training. Only a rule for the training: same network and firmware as `bittle_clocks_64`.
* **Film of a training:** `python -m tools.film` draws the robots at several stages of a training, to the horizon.
* An upload that breaks off no longer leaves bytes behind that the robot could read as commands.
* New setting `network.state_dependent_std`: `false` trains the exploration noise as one number per action instead of
  15 more policy outputs (`configs/bittle_step_32_16.yaml`).

## 1.2.0 — 2026-12-22

* **When you update from 1.0 / 1.1, move the battery:** turn it by 180° (connector to the front) and lock it in the
  first position counted from the back of the belly slot. Before, it sat at the very front, connector to the rear.
* **Higher steps:** the R2 trigger lifts the paws up to 1.75 cm higher (front; rear 0.75 times), to step over
  cables and small edges. The forward speed range narrows to 0.03–0.08 m/s at full R2; no effect backward.
* **Balance:** two new gait parameters let the policy shift the body forward/backward and sideways over the paws
  (`model.ik_lean`, firmware `IK_LEAN`). New released policy `pretrained/bittle_step` (43 inputs, 15 outputs), compiled
  into both firmwares; config `configs/bittle_step.yaml`.
* **Measured robot model** in `model/bittle.xml`: 249 g, servo speed from a step test on Bittle (top speed
  ~1320°/s without load, model 1000°/s; kp 0.661, damping 0.01719, armature 5e-5), grip 0.58, centre of gravity
  from the kitchen scale with the battery in its new position.
  `configs/bittle_walk.yaml` sets the model of 1.0 / 1.1 again, so `bittle_walk` / `bittle_crawl` train as before.
* The robot model has no explicit inertial any more: brax merges the battery body into the main body, and with an
  explicit inertial MuJoCo then drops the battery's mass (the training robot was 58 g too light). The centre of
  gravity is set by the battery position (`model.battery_pos`, `model.cog_offset_mm`).
* L2 lowers the body by up to 1.4 cm (2.0 in 1.1).
* New settings: `model.ik_lean`, `ik_swing_min`, `floor_friction`, `body_mass_g`, `battery_mass_g`,
  `cog_offset_mm`, `command.lift_*`; soft legs `model.leg_flex_*`, `knee_flex_*`, `leg_play_deg` (off).
* Tools: servo speed test (`tools/robot.py servospeed`, developer firmware command `W`, `tools/servo_speed.py`);
  model fit to recordings of Bittle (`tools/fit_model.py`, `modal_train/fit_modal.py --vmax/--clip`);
  `export.py --cmd-vx-max`.

## 1.1.0 — 2026-12-16

* **Crawling:** the L2 trigger lowers the body by up to 2 cm, continuously, while walking, turning or
  standing. New released policy `pretrained/bittle_crawl`, compiled into both firmwares.
* New config `configs/bittle_crawl.yaml` and the settings `command.drop_max_cm`, `p_drop_zero`,
  `p_drop_full`, `drop_resample_s`.
* `evaluate.py --drop`, `--side`; `export.py --cmd-vx-low`; `tools/robot.py run --drop`;
  `tools/ckpt_scan.py` commands with a drop.
* The shipped firmware takes policies with 40 inputs. Policies without body height (39 inputs,
  e.g. `bittle_walk`) need their own header, see `docs/developer.md`.

## 1.0.0 — 2026-12-13

* First release: forward, backward and curves with the DualShock (`pretrained/bittle_walk`).
