"""Python reference of the on-robot firmware math (policy_core.h, the .ino files, pad_map.h).

The firmware must compute exactly what the sim env computes. These functions are the
specification of the firmware side; the tests check them against the env / MuJoCo and against
the C++ code compiled on the host. Change both together.

Joint order everywhere: policy/env order
    [LF_shoulder, LF_elbow, RF_shoulder, RF_elbow, LB_hip, LB_knee, RB_hip, RB_knee]
"""
import numpy as np

# Firmware: SERVO_MAP[i] = OpenCat DOF index driven by policy joint i
SERVO_MAP = [8, 12, 9, 13, 11, 15, 10, 14]
# Firmware angleLimit[DOF] for those DOFs (degrees), copied from the .ino files.
# setServoRaw() clamps every command to these.
_ANGLE_LIMIT = {8: (-200, 80), 9: (-200, 80), 10: (-80, 200), 11: (-80, 200),
                12: (-80, 200), 13: (-80, 200), 14: (-80, 200), 15: (-80, 200)}
FIRMWARE_CLAMP_DEG = np.array([_ANGLE_LIMIT[d] for d in SERVO_MAP], dtype=float)

# Command obs = [vx_cmd / CMD_OBS_SCALE, omega / YAW_OBS_SCALE], omega = kappa * vx (policy_core.h;
# must equal the run's command.obs_scale / yaw_obs_scale, export checks it). Curvature is
# clamped to +-CMD_CURV_MAX [1/m].
CMD_OBS_SCALE = 0.1
YAW_OBS_SCALE = 0.25
CMD_CURV_MAX = 2.5
# Firmware command handling (.ino): below the dead zone the robot holds the stance without the
# policy; above it the command is clamped. These are the .ino defaults when the policy header
# does not set POLICY_CMD_VX_MAX / POLICY_CMD_VX_BACK_MAX (exported policies always do).
CMD_DEADZONE = 0.02
CMD_VX_MIN, CMD_VX_MAX = 0.03, 0.08
CMD_VX_BACK_MIN, CMD_VX_BACK_MAX = -0.05, -0.03
CMD_CURV_BACK = True


def command_obs(vx_cmd, yaw_rate_cmd=0.0):
    """Command part of the obs from the commanded speed [m/s] and yaw rate [rad/s]."""
    return np.array([vx_cmd / CMD_OBS_SCALE, yaw_rate_cmd / YAW_OBS_SCALE])


YAW_REF_MAX_ERR_DEG = 15.0


def yaw_ref_limit(yaw_ref, quat_world, max_err=np.radians(YAW_REF_MAX_ERR_DEG)):
    """Anti-wind-up (policy_core.h yawRefLimit): keep the heading reference within +-max_err of
    the measured heading of quat_world (w, x, y, z)."""
    w, x, y, z = quat_world
    psi_imu = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    psi_ref = 2.0 * np.arctan2(yaw_ref[3], yaw_ref[0])
    e = np.clip(np.arctan2(np.sin(psi_ref - psi_imu), np.cos(psi_ref - psi_imu)), -max_err, max_err)
    psi = psi_imu + e
    return np.array([np.cos(psi / 2), 0.0, 0.0, np.sin(psi / 2)])


def yaw_ref_step(yaw_ref, omega, dt):
    """Advance the heading-reference quaternion (w, 0, 0, z) by omega * dt about the vertical
    (policy_core.h quatYawStep; env psi_ref += omega * dt)."""
    psi = 2.0 * np.arctan2(yaw_ref[3], yaw_ref[0]) + omega * dt
    return np.array([np.cos(psi / 2), 0.0, 0.0, np.sin(psi / 2)])


def firmware_command(v, kappa=0.0):
    """The .ino's mapping of a requested speed / curvature: (run_policy, vx, omega) in the obs."""
    if abs(v) < CMD_DEADZONE:
        return False, 0.0, 0.0
    if v > 0:
        vx = float(np.clip(v, CMD_VX_MIN, CMD_VX_MAX))
    else:
        vx = float(np.clip(v, CMD_VX_BACK_MIN, CMD_VX_BACK_MAX))
    k = float(np.clip(kappa, -CMD_CURV_MAX, CMD_CURV_MAX))
    if vx < 0 and not CMD_CURV_BACK:
        k = 0.0
    return True, vx, k * vx


# --------------------------------------------------------------------------- policy MLP
def mlp_forward(layers, obs, leaky=0.01):
    """layers: [(W[in,out], b[out]), ...]. Leaky ReLU on hidden layers, tanh on the first
    act_size outputs of the last layer (brax NormalTanhDistribution mode)."""
    x = np.asarray(obs, dtype=np.float64)
    for k, (w, b) in enumerate(layers):
        x = x @ np.asarray(w, dtype=np.float64) + b
        if k < len(layers) - 1:
            x = np.where(x > 0, x, leaky * x)
    act_size = x.shape[-1] // 2
    return np.tanh(x[..., :act_size])


# --------------------------------------------------------------------------- joint obs
def joint_targets_deg(action, cfg):
    """env.step: clip(default + action * range, +-bound), then per-joint mechanical limits."""
    deg = cfg["default_angles_deg"] + np.asarray(action) * cfg["joint_range_deg"]
    deg = np.clip(deg, -cfg["bound_ang_deg"], cfg["bound_ang_deg"])
    return np.clip(deg, cfg["joint_min_deg"], cfg["joint_max_deg"])


def joint_angle_obs(action, cfg):
    """obs[6:14] = normalised *commanded* joint angle (after bound + joint-limit clip)."""
    return (joint_targets_deg(action, cfg) - cfg["default_angles_deg"]) / cfg["joint_range_deg"]


# --------------------------------------------------------------------------- SimActuator
class SimActuator:
    """Load-free model of the MuJoCo position actuator, one joint each.

    MuJoCo (Euler integrator, implicit joint damping):
        force = clip(kp * (target - q), +-forcerange)
        frictionloss: opposes motion, cannot reverse it within one step
        v' = (v + dt*force/I  -/+ friction) / (1 + dt*b/I);   q' = q + dt*v'
    """

    def __init__(self, cfg):
        self.cfg = cfg
        self.inertia = np.asarray(cfg["sim_inertia"], dtype=float)
        self.reset()

    def reset(self):
        self.pos = np.deg2rad(self.cfg["default_angles_deg"]).astype(float)
        self.vel = np.zeros(8)

    def step(self, target_deg):
        c, inertia = self.cfg, self.inertia
        target = np.deg2rad(target_deg)
        dt = c["sim_dt"]
        for _ in range(int(c["sim_nframes"])):
            force = np.clip(c["sim_kp"] * (target - self.pos), -c["sim_forcerange"], c["sim_forcerange"])
            v = self.vel + dt * force / inertia
            dv_fric = dt * c["sim_frictionloss"] / inertia
            v = np.where(v > dv_fric, v - dv_fric, np.where(v < -dv_fric, v + dv_fric, 0.0))
            v = v / (1.0 + dt * c["sim_damping"] / inertia)
            self.vel = v
            self.pos = self.pos + dt * v
        return self.vel

    def vel_obs(self):
        return np.clip(self.vel / self.cfg["joint_vel_max"], -1.0, 1.0)


# --------------------------------------------------------------------------- IMU obs
def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                     w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def quat_yaw_only(q):
    w, x, y, z = q
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])


def quat_rotate(q, v):
    """Rotate v by unit quaternion q (w,x,y,z)."""
    qv = np.array(q[1:])
    t = 2.0 * np.cross(qv, v)
    return v + q[0] * t + np.cross(qv, t)


def imu_obs(quat_world, gyro_body, yaw_ref, cfg):
    """obs[0:6] from the IMU quaternion (MuJoCo axes) and the body-frame gyro [rad/s].

    obs[0:4]: orientation relative to the yaw captured at policy start, sign-normalised (w>0).
    obs[4:6]: roll/pitch rate in that yaw-referenced *world* frame, as env.py's cvel[:3]:
              w_world = R(q_rel) * w_body.
    """
    yaw_inv = np.array([yaw_ref[0], 0.0, 0.0, -yaw_ref[3]])
    q_rel = quat_mul(yaw_inv, quat_world)
    if q_rel[0] < 0:
        q_rel = -q_rel
    w_world = quat_rotate(q_rel, np.asarray(gyro_body, dtype=float))
    ang = np.clip(w_world[:2] * cfg["ang_factor"], -1.0, 1.0)
    return np.concatenate([q_rel, ang])


# --------------------------------------------------------------------------- DualShock 4
# Left stick -> (vx, kappa), DualShock firmware pad_map.h padToCommand (tests pin both).
# PAD_VX_FWD_MAX / PAD_VX_BACK_MAX are the pad_map.h defaults; with an exported policy header
# they follow POLICY_CMD_VX_MAX / POLICY_CMD_VX_BACK_MAX.
PAD_AXIS_FULL = 512.0
PAD_DEADZONE = 0.12
PAD_CURV_DEADZONE = 0.08
PAD_VX_MIN = 0.03
PAD_VX_FWD_MAX = 0.08
PAD_VX_BACK_MAX = 0.05
PAD_CURV_MAX = 2.5


PAD_TRIGGER_FULL = 1000.0       # L2 / R2 (Bluepad32 brake() / throttle(), 0..1023)
PAD_TRIGGER_DEADZONE = 0.05


def _pad_rescale(a, dz):
    m = abs(a)
    if m < dz:
        return 0.0
    return float(np.sign(a)) * min((m - dz) / (1.0 - dz), 1.0)


def gamepad_trigger(raw):
    """Raw Bluepad32 trigger -> 0 released .. 1 fully pulled (pad_map.h padTrigger). L2: body height
    (1 = lowest), R2: higher steps (1 = highest)."""
    return _pad_rescale(max(raw, 0) / PAD_TRIGGER_FULL, PAD_TRIGGER_DEADZONE)


def gamepad_command(ax, ay):
    """Raw Bluepad32 axes (axisY < 0 = stick up) -> (vx [m/s], kappa [1/m], + = left)."""
    x, y = ax / PAD_AXIS_FULL, -ay / PAD_AXIS_FULL
    ry = _pad_rescale(y, PAD_DEADZONE)
    if ry > 0:
        vx = PAD_VX_MIN + ry * (PAD_VX_FWD_MAX - PAD_VX_MIN)
    elif ry < 0:
        vx = -(PAD_VX_MIN - ry * (PAD_VX_BACK_MAX - PAD_VX_MIN))
    else:
        vx = 0.0
    return vx, -_pad_rescale(x, PAD_CURV_DEADZONE) * PAD_CURV_MAX
