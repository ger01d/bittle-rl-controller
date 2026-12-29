# bittle-rl-controller

A learned walking controller for the [Petoi Bittle](https://www.petoi.com/pages/bittle-open-source-bionic-robot-dog),
driven with a PS4 DualShock 4. A small neural network runs on Bittle's own BiBoard (ESP32) at
50 Hz:

* forward up to 0.20 m/s, backward up to 0.10 m/s;
* curves down to a 0.4 m radius, in both directions;
* the speed follows the stick;
* **crawling:** the L2 trigger lowers the body, while walking, turning or standing;
* **higher steps:** the R2 trigger lifts the paws higher, to step over cables and small edges;
* no PC needed while it walks.

<img src="docs/media/bittle-rl-controller.webp" alt="Bittle walking with the DualShock" width="800">

*Bittle driven with the DualShock (version 1.2).*

**New in 1.2: higher steps and a measured robot model.** Pull R2 and Bittle lifts its
paws higher. The policy also learned to shift its body over the paws to keep its balance on three legs. It was
trained in a robot model measured on Bittle: servo speed, weights and the centre of gravity. **Put the battery
in as it was weighed: turned by 180° compared with Petoi's assembly (connector to the front) and locked in the
first position counted from the back of the belly slot.** With the weight further forward, Bittle can roll over
with R2.

<img src="docs/media/bittle-features-robot.webp" alt="The real Bittle in four views: walking and curves from above; crawling with L2; higher steps with R2 from the side; front view" width="800">

*On the robot. Top: walking and curves; crawling with L2. Bottom: higher steps with R2; from the front.*

<img src="docs/media/bittle-features-sim.webp" alt="Simulation in four views: walking forward, in curves and backward; crawling with L2; higher steps with R2 from the side and from the front" width="800">

*In the simulation, with the same policy. Top left: forward 0.20 m/s, curves, backward. Top right: crawling with L2.
Bottom: higher steps with R2, from the side and from the front.*

**New in 1.1: crawling.** Pull L2 and Bittle ducks, to get under obstacles. The height follows the trigger.

The network was trained in simulation (MuJoCo / Brax) with reinforcement learning. It doesn't
move the joints directly: it steers a classic inverse-kinematics gait. That keeps the walk clean
and the paws planted, and the network learns the rest: balance, speed, timing and turning.

There are two firmware variants:

| | |
|---|---|
| **DualShock firmware** (`firmware/bittle_rl_dualshock`) | Flash it, pair the controller, walk. This is the one to start with. New policies can be sent over Bluetooth. |
| **Developer firmware** (`firmware/bittle_rl_dev`) | USB / Bluetooth serial: upload your own trained policies without reflashing, scripted runs, telemetry. See [docs/developer.md](docs/developer.md). |

## What you need

* A **Petoi Bittle with BiBoard**.
  * IMU: the ICM42670 on the BiBoard V1 is tested. The MPU6050 on the V0 is supported in the code but not tested on a robot.
  * The stock P1S servos.
* The **battery turned by 180° compared with Petoi's assembly (connector to the front) and locked in the
  first position counted from the back of the belly slot**. The network was trained with this centre of
  mass; with the battery further forward, Bittle can roll over with R2. (Versions 1.0 and 1.1 had the battery
  at the very front, connector to the rear. **Move it when you update.**)
* A **PS4 DualShock 4** controller.
* A USB-C cable and a computer with Python 3 and the Arduino IDE 2 (or `arduino-cli`).

## Installation

```bash
git clone https://github.com/ger01d/bittle-rl-controller.git
cd bittle-rl-controller
python scripts/fetch_firmware_deps.py     # downloads the third-party firmware drivers (see THIRD_PARTY.md)
```

The download script only needs plain Python 3. It fetches the servo and IMU drivers from Petoi's
OpenCatEsp32 repository, which have their own licenses, and copies them next to the firmware.

The Python packages are only needed for simulation, training and `tools/robot.py`:

```bash
python -m venv .venv
source .venv/bin/activate                 # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Flash the DualShock firmware

**Arduino IDE 2:**
1. *File → Preferences → Additional boards manager URLs*: add
   `https://raw.githubusercontent.com/ricardoquesada/esp32-arduino-lib-builder/master/bluepad32_files/package_esp32_bluepad32_index.json`
2. *Boards Manager*: install **esp32_bluepad32** (by Ricardo Quesada), version **4.0.2**.
3. Open `firmware/bittle_rl_dualshock/bittle_rl_dualshock.ino`.
4. Board settings (*Tools*):

   | Setting | Value |
   |---|---|
   | Board | **ESP32 Dev Module** (from esp32_bluepad32) |
   | Partition Scheme | **No OTA (2MB APP/2MB SPIFFS)** |
   | CPU Frequency | 240 MHz |
   | Flash Mode | QIO |
   | Flash Frequency | 80 MHz |
   | Upload Speed | 921600 |
   | PSRAM | Disabled |

5. Connect Bittle by USB-C, pick its port, and press *Upload*.

**Or with arduino-cli** (Linux / macOS): `firmware/flash_dualshock.sh /dev/ttyACM0`

**Check:** open the Serial Monitor (921600 baud, newline) and send `X`. You should get
`SELFTEST bittle_step ... PASS`. With the Python packages installed, `python tools/robot.py info`
does the same.

For rough ground there is a second, experimental policy: see
[docs/developer.md](docs/developer.md#rough-ground-bittle_rough).

Your servo calibration stays when you switch between this firmware and Petoi's OpenCat firmware.

## Calibrate the joints — important

The network expects every joint exactly where the simulation has it. A joint a few degrees off
makes Bittle drift, roll, or drag a leg. If your Bittle walks well with OpenCat, its calibration
carries over (same storage). **Check it anyway.**

1. Send `c` in the Serial Monitor. All joints move slowly to 0° and hold there: the OpenCat
   calibration pose. Use Petoi's L-shaped calibration tool; see Petoi's
   [joint calibration guide](https://docs.petoi.com/).
2. Correct a joint with `C <joint> <degrees>`, for example `C 13 -2`. The value is added to the
   joint's offset, and the joint moves at once. Joint numbers (OpenCat):

   | | Left front | Right front | Right back | Left back |
   |---|---|---|---|---|
   | upper leg (shoulder / hip) | 8 | 9 | 10 | 11 |
   | lower leg (knee) | 12 | 13 | 14 | 15 |

3. Send `K` to save. The offsets stay on the robot, also after you change firmware.

The same with the Python tool: `python tools/robot.py calib --adjust 13 -2 --adjust 9 1 --save`

**IMU:** put Bittle in the calibration pose on a flat floor and run `python tools/robot.py imucal`
(or send `I` and keep the robot still).

The firmware never switches the servos off: they hold their pose until you switch Bittle off.

## Drive

1. Switch Bittle on and set it on the floor. The battery must be charged (≥ 7.0 V), turned by 180°
   (connector to the front) and locked in the first position counted from the back.
2. **Pair once:** hold **Share + PS** on the DualShock until the light bar flashes fast. Later,
   **PS** alone connects.
3. **Options:** Bittle stands up and starts walking with the stick.
4. **Left stick:**
   * up/down = speed forward/backward;
   * left/right = curve.
   * Centre = stand still.
5. **L2:** body height. Released = normal, fully pulled = 1.4 cm lower, and everything in between.
   It works while walking and while standing. Release it only when Bittle is clear of the
   obstacle: the body pushes up.
6. **R2:** higher steps, up to 1.75 cm more at the front. Pulled fully, the forward speed range becomes
   0.03–0.08 m/s; walking backward, R2 has no effect. It works at normal height only (not with L2).
7. **Cross:** stop. Bittle parks in the calibration pose.

The light bar shows blue = connected, green = walking, red = stopped.

A session ends after 10 minutes, when the controller disconnects, or when the battery gets low.

## How it works

```mermaid
flowchart LR
    PAD["DualShock<br/>speed v, curvature κ,<br/>body height h (L2), lift (R2)"] --> OBS
    IMU["IMU<br/>orientation, roll/pitch rate"] --> OBS
    JNT["joint targets +<br/>servo model velocities"] --> OBS
    GST["gait state<br/>parameters, phase, shifts"] --> OBS
    OBS["43 inputs"] --> MLP["MLP<br/>128-64-32"]
    MLP --> OUT["15 outputs:<br/>step length ×4, swing height ×2,<br/>cycle time, swing fraction,<br/>rear lag, lean ×2, phase shift ×4"]
    PAD --> FF["feed-forward gait<br/>for v, κ, h and lift"]
    FF --> ADD(("+"))
    OUT --> ADD
    ADD --> RL["rate limits"] --> OSC["phase<br/>oscillator"] --> PATH["foot path<br/>per leg"] --> IK["2-link IK"] --> SRV["8 servos<br/>50 Hz"]
```

* **Gait generator:** for every command, a feed-forward gait (the original walk, scaled to the
  speed and curve) produces a foot path for each leg. Inverse kinematics turns it into joint
  angles. The kinematic model and the original gait come from
  [kinematic-model-opencat](https://github.com/ger01d/kinematic-model-opencat).
* **Body height:** L2 goes straight into the inverse kinematics. The stance gets lower and the
  paws move a little forward. The network sees the height and adapts the gait.
* **Higher steps:** R2 adds to the swing height in the gait (front 1.75 cm, rear 0.75 times that).
* **The network corrects this gait.** Its 15 outputs adjust:
  * the step length of each leg;
  * the front and rear swing heights;
  * the cycle time (0.4–2.5 s);
  * the share of the cycle a paw is in the air;
  * the timing between front and rear legs (from the 4-beat walk towards a trot);
  * the body's position over the paws: forward/backward (±1.5 cm) and sideways (one side up to 1 cm lower);
  * a small phase shift per leg.

  Every parameter is rate-limited, so the gait can't jump.
* **The network sees:**
  * the body orientation relative to the commanded heading;
  * the roll and pitch rates;
  * the commanded joint angles and their velocities (from a servo model, as on the robot);
  * the current gait parameters and phase;
  * the command.
* **Training:** PPO in Brax / MuJoCo MJX with thousands of simulated Bittles in parallel.
  * The model uses values measured on Bittle: the weights and the centre of gravity (kitchen scale), the servo
    speed (a step test with the servos' position feedback, `tools/robot.py servospeed`) and the 40 ms dead time.
  * Every simulated Bittle has its centre of gravity a few millimetres elsewhere.
  * A mirror-symmetry loss keeps left and right turns alike.
  * The rewards ask for the commanded speed and turn rate, a steady heading, little roll, and
    smooth gait changes, and penalise joint speeds the servos can't follow.

## Train your own variant

Training needs an NVIDIA GPU (`jax[cuda12]`, see `requirements.txt`) or a [Modal](https://modal.com)
account. A full run is 60 M steps, about 10 minutes on an L40S / A100.

```bash
# local GPU
python -m bittle_rl_controller.train --config configs/bittle_step.yaml --run-name my_walk
# or on a Modal cloud GPU (results are copied to runs/my_walk)
modal run modal_train/train_modal.py --config configs/bittle_step.yaml --run-name my_walk
```

`bittle_step.yaml` is the current version 1.2 with higher steps, body height and balance, in the measured robot
model. `bittle_crawl.yaml` is version 1.1 (body height) and `bittle_walk.yaml` version 1.0 (normal height only);
both use the robot model of their release. Change settings in a copy, or on the command line, for example:

```bash
--set command.vx_range=[0.03,0.15]   # slower forward top speed
--set command.vx_back_range=[]       # no backward walking
--set ppo.seed=1                     # another seed (results differ: train two, keep the better one)
```

All settings are listed with comments in `bittle_rl_controller/config.py`.
`configs/examples/smoke.yaml` is a one-minute CPU test of the pipeline.

**Look at the result:**

```bash
python -m bittle_rl_controller.evaluate --run runs/my_walk --video my_walk.mp4   # or --viewer
python -m bittle_rl_controller.evaluate --run pretrained/bittle_step --cmd -0.10 --curv 2.5
python -m bittle_rl_controller.evaluate --run pretrained/bittle_step --viewer --program 4 0.10 0 0.10 0 0.10 0 --drop 0 1 1.4
```

**Put it on Bittle:** export the policy into the DualShock firmware and flash again. The
pretrained policy was exported with `--cmd-vx-back-max 0.10`, which caps backward at 0.10 m/s
on the robot.

```bash
python -m bittle_rl_controller.export --run runs/my_walk            # writes firmware/bittle_rl_dualshock/policy_weights.h
```

Or send it over Bluetooth, without flashing: `python tools/robot.py --bt upload --run runs/my_walk`, see
[docs/developer.md](docs/developer.md#upload-a-policy-without-flashing). Tests: `pytest tests`.

## How this was built

This project is a collaboration between a human and an AI.

**ger01d** had the project's main ideas and set its direction:
* The core concept: pair their own kinematic model and IK gait
  ([kinematic-model-opencat](https://github.com/ger01d/kinematic-model-opencat)) with
  reinforcement learning, so the network steers a gait generator instead of the raw joints.
* The base MuJoCo model of Bittle.
* The hardware measurements: weights, servo tests, calibration.
* Every design decision: gait style, per-leg phase shifts instead of free frequencies, no pace
  gait, speed targets, safety rules.
* All robot tests, and the video verdicts that picked each version.

**Claude** (Anthropic's AI model, working in Claude Code) implemented those ideas:
* Wrote the code: environment, training, export, firmware, tests.
* Ran the training runs on Modal and analysed the simulation and the robot telemetry.
* Proposed the concrete experiments, one change at a time.

## Acknowledgements

The ideas in this project build on:

* **Solo12:** M. Aractingi et al., *Controlling the Solo12 quadruped robot with deep reinforcement
  learning*, Scientific Reports 13, 2023. Reward design, and command following on a small robot.
* **ANYmal:**
  * J. Hwangbo et al., *Learning agile and dynamic motor skills for legged robots*, Science
    Robotics 2019. Sim-to-real with a modelled actuator.
  * J. Lee et al., *Learning quadrupedal locomotion over challenging terrain*, Science Robotics
    2020. A policy steering a foot-trajectory generator.
* **PMTG:** A. Iscen et al., *Policies Modulating Trajectory Generators*, CoRL 2018.
* **Symmetry loss:** W. Yu, G. Turk, C. K. Liu, *Learning Symmetric and Low-Energy Locomotion*,
  ACM TOG (SIGGRAPH) 2018.
* **PPO:** J. Schulman et al., *Proximal Policy Optimization Algorithms*, 2017.
* **Massively parallel training:** N. Rudin et al., *Learning to Walk in Minutes Using Massively
  Parallel Deep Reinforcement Learning*, CoRL 2021.
* **Tools:**
  * [MuJoCo / MJX](https://github.com/google-deepmind/mujoco) and [Brax](https://github.com/google/brax);
  * [Petoi OpenCat](https://github.com/PetoiCamp) (robot, BiBoard, drivers);
  * [Bluepad32](https://github.com/ricardoquesada/bluepad32) (DualShock support).

## License

MIT, see [LICENSE](LICENSE). The firmware drivers, the Arduino board packages and the Python
packages are third-party software under their own licenses. You download them yourself; see
[THIRD_PARTY.md](THIRD_PARTY.md).
