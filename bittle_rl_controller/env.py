"""Brax / MuJoCo-MJX environment: Bittle walking with the IK gait layer, driven by a speed and
curvature command.

Control step 20 ms (50 Hz). Per step:
    policy action (13) -> feed-forward gait for the command + correction (ik_gait_gen)
    -> rate limits -> phase oscillator -> foot path -> 2-link IK -> 8 joint targets
    -> dead time (act_delay_steps) -> MuJoCo position servos (measured model)

Policy observation (39), the same vector the firmware builds on the robot (policy_core.h):
    body quaternion relative to the heading reference (4) | roll/pitch rate (2)
    commanded joint angles, normalised (8) | joint velocities, firmware actuator model (8)
    applied gait parameters, normalised (9) | gait phase sin/cos (2) | applied phase shifts (4)
    [body height: applied drop / drop_max (1), only with command.drop_max_cm > 0 -> 40 values]
    [higher steps: applied lift / lift_max (1), only with command.lift_max_cm > 0 -> 41 values]
    command [vx / obs_scale, yaw rate / yaw_obs_scale] (2)
The critic additionally sees privileged state (82 in all): body velocity, paw contacts and
velocities, swing timing and joint-motion statistics.
"""
import math
import os
from typing import Any, Dict

import jax
import jax.numpy as jp
import mujoco
import numpy as np
from brax.envs.base import Env, State
from brax.io import mjcf
from brax.mjx import pipeline

from . import ik_gait_gen
from .config import DEFAULTS
from .physics import JOINT_NAMES, whole_robot_shift
from .terrain import PAW_R, Terrain

MODEL_XML = os.path.join(os.path.dirname(__file__), "model", "bittle.xml")

PERIOD = 0.02                 # control step [s] unless model.control_hz says otherwise
SIZE_CMD_OBS = 2

# Limits
BOUND_ANG_DEG = 110
# Mechanical joint limits [deg] on the commanded target, env joint order. Front shoulders: swinging
# back towards the body, the lower-leg servo hits the plastic body at ~80-85 deg; the firmware
# clamps them at 80 deg as well.
JOINT_MIN_DEG = [-BOUND_ANG_DEG] * 8
JOINT_MAX_DEG = [80, BOUND_ANG_DEG, 80, BOUND_ANG_DEG, BOUND_ANG_DEG, BOUND_ANG_DEG, BOUND_ANG_DEG, BOUND_ANG_DEG]

# Observation scaling
ANG_FACTOR = 0.1              # roll/pitch rate scale
JOINT_VEL_MAX = 10.0          # rad/s, joint-velocity normalisation
BODY_LINVEL_MAX = 0.3         # m/s (critic)
PAW_VEL_MAX = 0.5             # m/s (critic)
AIR_TIME_MAX = 0.4            # s (critic)
T_SINCE_NORM = 2.0            # s (critic)
CRITIC_TAU_S = 2.0            # EMA time constant of the critic's swing-share / joint statistics [s]

_UP_VEC = jp.array([0.0, 0.0, 1.0])
# Paw site (= paw centre, radius 6 mm) height below which a paw counts as in contact.
_CONTACT_HEIGHT_THRESHOLD = 0.008


def check_pose_range(default_pose_deg, joint_range_deg):
    """Validated (default pose, joint range) in degrees as float lists. Left and right must be
    equal (the mirror-symmetry loss maps the action L <-> R)."""
    pose = [float(v) for v in default_pose_deg]
    rng = [float(v) for v in joint_range_deg]
    for name, v in (("default_pose_deg", pose), ("joint_range_deg", rng)):
        if len(v) != 8:
            raise ValueError(f"{name} needs 8 values, got {len(v)}")
        if v[0:2] != v[2:4] or v[4:6] != v[6:8]:
            raise ValueError(f"{name} must be left/right symmetric (mirror loss): {v}")
    if min(rng) <= 0:
        raise ValueError(f"joint_range_deg must be > 0: {rng}")
    if any(p > mx for p, mx in zip(pose, JOINT_MAX_DEG)):
        raise ValueError(f"default_pose_deg beyond the mechanical limit JOINT_MAX_DEG: {pose}")
    return pose, rng


def model_pose_range(cfg):
    """(default pose, joint range) [deg] of a run config."""
    mdl = cfg["model"]
    return check_pose_range(mdl["default_pose_deg"], mdl["joint_range_deg"])


def paw_contact_hysteresis(paw_z, in_air_prev, down_h, lift_h):
    """Per-foot contact with hysteresis: a foot leaves the ground only when the paw rises above
    lift_h, and is down again below down_h. Returns (contact, in_air)."""
    in_air = jp.where(paw_z > lift_h, 1.0, jp.where(paw_z < down_h, 0.0, in_air_prev))
    return 1.0 - in_air, in_air


def yaw_track_reward(yaw_ema_prev, yaw_rate, cmd_yaw, alpha, sigma, fac, rel=0.0):
    """Yaw-rate tracking: fac * exp(-(yaw_ema - cmd_yaw)^2 / sigma^2). yaw_ema is an EMA of the body
    yaw rate (alpha = dt / tau), so the gait's per-step yaw wobble is not punished, only the mean
    turning. rel: fast turns may miss by this fraction more (sigma^2 + (rel * cmd)^2). Returns (reward, new_yaw_ema)."""
    yaw_ema = yaw_ema_prev + alpha * (yaw_rate - yaw_ema_prev)
    var = sigma * sigma if rel == 0.0 else sigma * sigma + jp.square(rel * cmd_yaw)
    return fac * jp.exp(-jp.square(yaw_ema - cmd_yaw) / var), yaw_ema


def slew_penalty(targets, prev_targets, dt, limit, fac):
    """Commanded joint speed above the servo limit [rad/s], squared."""
    rate = jp.abs(targets - prev_targets) / dt
    return fac * jp.sum(jp.square(jp.maximum(0.0, rate - limit)))


def heading_penalty(quat, lateral_vel, fac_heading, fac_lateral, yaw_clip=None):
    """fac_heading * yaw^2 + fac_lateral * v_y^2 with yaw relative to the heading reference (pass
    the reference-relative quaternion). Returns (penalty, yaw)."""
    w, x, y, z = quat
    yaw = jp.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    err = yaw if yaw_clip is None else jp.clip(yaw, -yaw_clip, yaw_clip)
    return fac_heading * jp.square(err) + fac_lateral * jp.square(lateral_vel), yaw


def vel_tracking_reward(speed, target, fac):
    """Tent around the target speed: fac at speed == target, 0 at standing and at 2x target.
    Width |target|, so a backward (negative) command works the same way; on the spot (target 0) 0.05 m/s."""
    return fac * jp.maximum(0.0, 1.0 - jp.abs(speed - target) / jp.where(target == 0.0, 0.05, jp.abs(target)))


def terminal_reward(fallen, reward_raw, dt, fall_cost):
    """Per-step reward: reward_raw * dt, or -fall_cost (not scaled by dt) on the falling step."""
    return jp.where(fallen, -fall_cost, reward_raw * dt)


def yaw_quat(psi):
    """Unit quaternion (w, x, y, z) of a rotation by psi about the vertical axis."""
    return jp.array([jp.cos(psi / 2.0), 0.0, 0.0, jp.sin(psi / 2.0)])


def rotate_xy(v, psi):
    """Rotate the first two components of v by -psi about z (world -> reference frame)."""
    c, s = jp.cos(psi), jp.sin(psi)
    return jp.array([c * v[0] + s * v[1], -s * v[0] + c * v[1]])


def _quat_rotate(q, v):
    """Rotate vector v by quaternion q=(w,x,y,z)."""
    w, x, y, z = q
    qvec = jp.array([x, y, z])
    t = 2.0 * jp.cross(qvec, v)
    return v + w * t + jp.cross(qvec, t)


def _quat_inv(q):
    return jp.array([q[0], -q[1], -q[2], -q[3]])


def _quat_multiply(q1, q2):
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return jp.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ])


def _pitch(q):
    """Body pitch [rad], + = nose down."""
    w, x, y, z = q
    return jp.arcsin(jp.clip(2.0 * (w * y - z * x), -1.0, 1.0))


class BittleEnv(Env):
    """Asymmetric actor-critic env: policy obs 39, critic obs 82, action 13 (40 / 83 with the body
    height command, 41 / 84 with the higher steps too)."""

    def __init__(self, xml_path: str = None, cmd_vx_range=(0.03, 0.20), cmd_resample_s=(2.0, 5.0),
                 cmd_obs_scale: float = 0.1, cmd_schedule=None, cmd_curv_max: float = 2.5,
                 cmd_p_straight: float = 0.25, cmd_yaw_obs_scale: float = 0.25,
                 cmd_vx_back_range=(-0.20, -0.03), cmd_p_back: float = 0.3, cmd_curv_back: bool = True,
                 act_delay_steps: int = 2, joint_vel_obs: str = "firmware",
                 default_pose_deg=None, joint_range_deg=None, ik_param_rate_s: float = 0.3,
                 ik_phase_shift: float = 0.1, ik_phase_shift_rate_s: float = 0.3, ik_swing_min: float = 0.2,
                 ik_lean: int = 0,
                 cmd_drop_max_cm: float = 0.0, cmd_p_drop_zero: float = 0.35, cmd_p_drop_full: float = 0.2,
                 cmd_drop_resample_s=(1.0, 4.0), cmd_lift_max_cm: float = 0.0, cmd_p_lift_zero: float = 0.45,
                 cmd_p_lift_full: float = 0.2, cmd_lift_resample_s=(1.0, 4.0), cmd_lift_vx_range=(),
                 cmd_lift_backward: bool = True, cmd_lift_slow_power: float = 1.0, cmd_p_lift_edges: float = 0.0, cmd_lift_from_cm: float = 0.0,
                 cmd_yaw_max: float = 0.0, cmd_yaw_max_per_v: float = 3.5, cmd_yaw_lift_factor: float = 0.45,
                 cmd_p_spin: float = 0.0, cmd_spin_min: float = 0.2, fac_yaw_track_rel: float = 0.0, servo_error_deg: float = 0.0,
                 cog_rand_mm=(0.0, 0.0), control_hz: float = 50, act_delay_ms: float = None, ik_mode: str = "params", ik_rhythm: bool = False, ik_lag=0.25, ik_lag_gain=1.0, ik_average: bool = False,
                 ik_paw_range_cm: float = 2.0, ik_paw_rate_s: float = 0.15, ik_march: bool = False, ik_step_range_cm: float = 0.0,
                 ik_loop: bool = False, ik_loop_rate_s: float = 0.5, ik_leg_clocks: float = 0.0, ik_air_time: bool = False,
                 ik_swing_h_cm=(1.5, 2.0), ik_level: bool = False,
                 servo_strength_rand: float = 0.0, tilt_bias_deg: float = 0.0, tilt_noise_deg: float = 0.0,
                 gyro_noise: float = 0.0, terrain=None, ground=None, **reward):
        """cmd_schedule: [(t_s, vx[, curvature[, drop_cm[, lift_cm]]]), ...] piecewise-constant command
        over episode time instead of random sampling (evaluation, video, export).
        Random commands: vx ~ U(cmd_vx_range), curvature ~ U(+-cmd_curv_max) (0 with cmd_p_straight),
        with probability cmd_p_back vx ~ U(cmd_vx_back_range) (curvature kept if cmd_curv_back);
        yaw-rate command omega = kappa * vx; the heading reference turns with omega.
        cmd_drop_max_cm > 0: body height command, 0 .. max cm below the default stance, drawn with
        its own timer; the applied drop is rate-limited (ik_gait_gen.drop_step) and observed.
        cmd_lift_max_cm > 0: higher steps, same scheme; the lift is 0 while the body is lowered
        (ik_gait_gen.lift_step). cmd_lift_vx_range = (min, max) forward speed at full lift: random forward
        commands are mapped into a range that narrows linearly with the applied lift, as the firmware
        does with the stick (ik_gait_gen.lift_speed); () = off. cmd_lift_backward False: the lift goes to 0
        while the random command is backward (firmware POLICY_LIFT_BACKWARD 0). Schedules are used as
        given (they set speed and lift directly).
        servo_error_deg: every servo holds an angle that is off by U(+- this), drawn per episode;
        the policy sees the commanded angles, not the error (as on the robot).
        cog_rand_mm: centre of gravity of the whole robot off by U(+- this) [front-back, sideways], drawn
        per episode; the policy does not see it, the critic does (scaled to -1 .. 1).
        act_delay_ms: dead time counted in physics steps instead of act_delay_steps control steps.
        ik_mode "paws": 12 outputs, see config.py. terrain: the config's terrain section (needs a model built with
        terrain=True); ground: the same ground for every env (Terrain.make(...)) instead of random ones."""
        _cfg = {**DEFAULTS["reward"], **reward}
        self._dt = PERIOD if float(control_hz) == 50 else 1.0 / float(control_hz)
        self._cmd_vx_range = tuple(float(v) for v in cmd_vx_range)
        self._cmd_resample_s = tuple(float(v) for v in cmd_resample_s)
        self._cmd_obs_scale = float(cmd_obs_scale)
        self._curv_max = float(cmd_curv_max)
        self._p_straight = float(cmd_p_straight)
        self._yaw_obs_scale = float(cmd_yaw_obs_scale)
        self._vx_back = tuple(float(v) for v in cmd_vx_back_range) if cmd_vx_back_range else None
        self._p_back = float(cmd_p_back)
        self._curv_back = bool(cmd_curv_back)
        if cmd_schedule is not None:
            sched5 = sorted(tuple(float(v) for v in (*e, 0.0, 0.0, 0.0)[:5]) for e in cmd_schedule)
            sched = [e[:3] for e in sched5]
            self._sched_d = jp.array([e[3] for e in sched5])
            self._sched_l = jp.array([e[4] for e in sched5])
            if not all(0.0 <= e[3] <= float(cmd_drop_max_cm) + 1e-6 for e in sched5):
                raise ValueError(f"cmd_schedule: drop outside 0 .. command.drop_max_cm = {cmd_drop_max_cm}")
            if not all(0.0 <= e[4] <= float(cmd_lift_max_cm) + 1e-6 for e in sched5):
                raise ValueError(f"cmd_schedule: lift outside 0 .. command.lift_max_cm = {cmd_lift_max_cm}")
            if sched[0][0] > 0.0:
                raise ValueError("cmd_schedule must start at t = 0")
            self._sched_t = jp.array([t for t, _, _ in sched])
            self._sched_v = jp.array([v for _, v, _ in sched])
            self._sched_k = jp.array([k for _, _, k in sched])
            if any(k != 0.0 for _, v, k in sched if v != 0.0):
                self._curv_max = max(self._curv_max, max(abs(k) for _, v, k in sched if v != 0.0))
        else:
            self._sched_t = None
        self._curv_on = self._curv_max > 0.0
        # turning command: yaw rate instead of curvature, also on the spot (random commands)
        self._yaw_max, self._yaw_per_v, self._yaw_lift = float(cmd_yaw_max), float(cmd_yaw_max_per_v), float(cmd_yaw_lift_factor)
        self._p_spin, self._spin_min, self._yaw_track_rel = float(cmd_p_spin), float(cmd_spin_min), float(fac_yaw_track_rel)
        if self._p_spin > 0.0 and not (self._curv_on and self._spin_min < self._yaw_max):
            raise ValueError("command.p_spin needs command.curv_max > 0 and command.yaw_max > spin_min")
        self._drop_max = float(cmd_drop_max_cm)
        self._drop_on = self._drop_max > 0.0
        self._p_drop_zero, self._p_drop_full = float(cmd_p_drop_zero), float(cmd_p_drop_full)
        self._drop_resample_s = tuple(float(v) for v in cmd_drop_resample_s)
        self._lift_max = float(cmd_lift_max_cm)
        self._lift_on = self._lift_max > 0.0
        self._p_lift_zero, self._p_lift_full = float(cmd_p_lift_zero), float(cmd_p_lift_full)
        self._lift_resample_s = tuple(float(v) for v in cmd_lift_resample_s)
        if self._lift_on and not self._drop_on:
            raise ValueError("command.lift_max_cm needs command.drop_max_cm > 0 (obs / firmware layout)")
        self._lift_vx = tuple(float(v) for v in cmd_lift_vx_range) if cmd_lift_vx_range else None
        if self._lift_vx is not None and (not self._lift_on or len(self._lift_vx) != 2
                                          or not 0.0 < self._lift_vx[0] <= self._lift_vx[1]):
            raise ValueError("command.lift_vx_range: [min, max] > 0, and needs command.lift_max_cm > 0")
        # the lift rules for random commands (schedules set speed and lift directly)
        self._lift_vx_on = self._lift_vx is not None and self._sched_t is None
        self._lift_back_off = not bool(cmd_lift_backward) and self._sched_t is None
        self._lift_slow_power = float(cmd_lift_slow_power) if self._sched_t is None else 1.0   # random commands only
        if self._lift_slow_power < 1.0:
            raise ValueError("command.lift_slow_power must be >= 1")
        # a virtual driver holds R2 on ground with edges (random commands only)
        self._p_lift_edges = float(cmd_p_lift_edges) if self._sched_t is None else 0.0
        self._lift_from_cm = float(cmd_lift_from_cm)
        if float(cmd_p_lift_edges) > 0.0 and not (self._lift_on and terrain and terrain.get("enabled")):
            raise ValueError("command.p_lift_edges needs command.lift_max_cm > 0 and terrain.enabled")
        if xml_path is None:
            xml_path = MODEL_XML
        self.sys = mjcf.load(xml_path)
        self._bound_ang = jp.deg2rad(BOUND_ANG_DEG)
        pose_deg, range_deg = check_pose_range(default_pose_deg or DEFAULTS["model"]["default_pose_deg"],
                                               joint_range_deg or DEFAULTS["model"]["joint_range_deg"])
        self._joint_range = jp.deg2rad(jp.array(range_deg))
        self._joint_min = jp.deg2rad(jp.array(JOINT_MIN_DEG, dtype=jp.float32))
        self._joint_max = jp.deg2rad(jp.array(JOINT_MAX_DEG, dtype=jp.float32))

        self._fac_vel_tracking = _cfg["fac_vel_tracking"]
        self._fac_yaw_track = _cfg["fac_yaw_track"]
        self._yaw_track_sigma = _cfg["yaw_track_sigma"]
        self._yaw_track_alpha = self._dt / _cfg["yaw_track_tau_s"]
        self._fac_heading = _cfg["fac_heading"]
        self._fac_lateral = _cfg["fac_lateral"]
        self._fac_orient_roll = _cfg["fac_orient_roll"]
        self._fac_slew = _cfg["fac_slew"]
        self._slew_limit = jp.deg2rad(_cfg["slew_limit_deg_s"])
        self._fac_ik_smooth = _cfg["fac_ik_smooth"]
        self._fallen_up_threshold = _cfg["fallen_up_threshold"]
        self._fall_cost = _cfg["fall_cost"]
        self._lift_height = max(_cfg["lift_height"], _CONTACT_HEIGHT_THRESHOLD)
        self._critic_alpha = self._dt / CRITIC_TAU_S

        # Default stance (action centre and reset pose)
        self._joint_angs_init = jp.deg2rad(jp.array(pose_deg)) / self._bound_ang
        ts = float(self.sys.opt.timestep)
        self._hold_steps = max(1, int(round(self._dt / ts)))
        if abs(self._hold_steps * ts - self._dt) > 1e-6:
            raise ValueError(f"control step {self._dt} s is not a whole number of physics steps of {ts} s")
        self._act_delay = int(act_delay_steps)
        self._sub_delay = None if act_delay_ms is None else int(round(float(act_delay_ms) * 0.001 / ts))   # physics steps
        if self._sub_delay is not None:    # the buffer holds the targets of the last control steps
            self._act_delay = -(-self._sub_delay // self._hold_steps)
        if joint_vel_obs not in ("sim", "firmware"):
            raise ValueError(f"joint_vel_obs must be 'sim' or 'firmware', not {joint_vel_obs!r}")
        self._fw_vel_obs = joint_vel_obs == "firmware"
        if self._fw_vel_obs:
            from .export import firmware_constants
            fc = firmware_constants(xml_path, pose_deg, range_deg, self._dt)
            self._fw_kp, self._fw_force = fc["sim_kp"], fc["sim_forcerange"]
            self._fw_damping, self._fw_fric = fc["sim_damping"], fc["sim_frictionloss"]
            self._fw_dt, self._fw_nframes = fc["sim_dt"], fc["sim_nframes"]
            self._fw_inertia = jp.array(fc["sim_inertia"], dtype=jp.float32)
        self._ik_rate_s = float(ik_param_rate_s)
        self._ik_dphi = float(ik_phase_shift)
        self._ik_dphi_rate_s = float(ik_phase_shift_rate_s)
        self._ik_s_min = float(ik_swing_min)
        self._ik_npar = ik_gait_gen.n_params(int(ik_lean))     # 9 gait parameters (+ lean_fwd, + lean_side)
        if ik_mode not in ("params", "paws"):
            raise ValueError(f"model.ik_mode must be 'params' or 'paws', not {ik_mode!r}")
        self._paw_mode = ik_mode == "paws"
        if self._paw_mode and self._ik_npar != ik_gait_gen.N_PARAMS:
            raise ValueError("model.ik_mode 'paws' has no lean outputs: set model.ik_lean 0")
        self._lag, self._lag_gain = float(ik_lag), float(ik_lag_gain)       # "paws": the basic gait without R2
        if not ik_gait_gen.LAM_MIN <= self._lag <= ik_gait_gen.LAM_MAX or (not self._paw_mode and (self._lag, self._lag_gain) != (0.25, 1.0)):
            raise ValueError("model.ik_lag: 0.25 .. 0.5, and only with model.ik_mode 'paws'")
        self._average = bool(ik_average)   # "paws": every output averaged with the one before
        if self._average and not self._paw_mode:
            raise ValueError("model.ik_average needs model.ik_mode 'paws'")
        self._rhythm = bool(ik_rhythm)     # "paws": one more output, the rhythm
        if self._rhythm and not self._paw_mode:
            raise ValueError("model.ik_rhythm needs model.ik_mode 'paws'")
        self._paw_range, self._paw_rate_s = float(ik_paw_range_cm), float(ik_paw_rate_s)
        self._step_range, self._stride = float(ik_step_range_cm) or self._paw_range, 0.0 if ik_march else 1.0
        self._loop, self._loop_rate_s = bool(ik_loop), float(ik_loop_rate_s)     # "paws": paw_x = the step lengths, paw_pos = where the loops lie
        if self._loop and (not self._paw_mode or ik_march):
            raise ValueError("model.ik_loop needs model.ik_mode 'paws' and no model.ik_march")
        self._air = bool(ik_air_time)      # "paws": one more output, the time in the air
        if self._air and (not self._paw_mode or self._rhythm):
            raise ValueError("model.ik_air_time needs model.ik_mode 'paws' and no model.ik_rhythm")
        self._clocks = float(ik_leg_clocks)
        if self._clocks and (not self._paw_mode or not 0.0 < self._clocks < 1.0):
            raise ValueError("model.ik_leg_clocks: 0 .. 1, and only with model.ik_mode 'paws'")
        self._swing_h = tuple(float(v) for v in ik_swing_h_cm)
        self._fac_paw_smooth, self._fac_height = _cfg["fac_paw_smooth"], _cfg["fac_body_height"]
        self._fac_jitter, self._fac_wobble = float(_cfg["fac_jitter"]), float(_cfg["fac_wobble"])
        self._ik_level = bool(ik_level) and self._paw_mode
        self._per_step = (PERIOD / self._dt) ** 2     # squared changes per step mean the same at every control rate
        if not 0.05 <= self._ik_s_min <= ik_gait_gen.S_FF:
            raise ValueError("model.ik_swing_min must be within 0.05 .. 0.25")
        if self._ik_dphi <= 0:
            raise ValueError("ik_phase_shift must be > 0 (obs / firmware layout)")
        cx, ch = ik_gait_gen.stance_centres(pose_deg)
        self._ik_cx, self._ik_ch = jp.asarray(cx), jp.asarray(ch)
        self._n_joints = 8
        self._body_id = _find_body_id(self.sys, "body")
        # servo joints by name: the soft upper legs (physics.build_model_xml) add passive joints in between
        m = self.sys.mj_model
        servo = [m.joint(n).id for n in JOINT_NAMES]
        self._joint_qpos_ids = jp.array(m.jnt_qposadr[servo])
        self._joint_qvel_ids = jp.array(m.jnt_dofadr[servo])
        self._servo_error = float(np.radians(servo_error_deg))
        self._strength_rand = float(servo_strength_rand)
        self._sensor_err = np.array([np.radians(tilt_bias_deg), np.radians(tilt_noise_deg), gyro_noise], float)
        self._real_on = self._strength_rand > 0.0 or bool((self._sensor_err > 0).any())
        if not 0.0 <= self._strength_rand < 1.0 or (self._sensor_err < 0).any():
            raise ValueError("model.servo_strength_rand must be within 0 .. 1, tilt_bias_deg / tilt_noise_deg / gyro_noise >= 0")
        self._cog_rand = np.array(cog_rand_mm, float)
        if self._cog_rand.shape != (2,) or (self._cog_rand < 0).any():
            raise ValueError("model.cog_rand_mm: two values >= 0, [front-back, sideways]")
        self._cog_on = bool((self._cog_rand > 0).any())
        self._cog_gain = whole_robot_shift(m, self._body_id, 0.001)      # shift of the body's mass [m] per mm
        self._actuator_from_joint = jp.array([0, 2, 6, 4, 1, 3, 7, 5])
        self._paw_site_ids = jp.array([0, 1, 2, 3])
        self._default_angles = self._joint_angs_init * self._bound_ang
        planes = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in ("ground_LF", "ground_RF", "ground_LB", "ground_RB", "floor")]
        walls = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in ("wall_LF", "wall_RF", "wall_LB", "wall_RB")]
        self._terrain = Terrain(terrain) if terrain and terrain.get("enabled") else None
        self._fac_clear = float(_cfg["fac_clearance"]) if self._paw_mode and self._terrain is not None else 0.0
        if (self._terrain is None) != (planes[0] < 0):
            raise ValueError("terrain.enabled and the robot model (physics.build_model_xml(terrain=...)) do not match")
        if (self._terrain is not None and self._terrain.walls) != (walls[0] >= 0):
            raise ValueError("terrain.walls and the robot model (physics.build_model_xml(walls=...)) do not match")
        if walls[0] >= 0:
            planes += walls
        self._ground = ground
        self._ahead = 0.01 * np.asarray((terrain or {}).get("critic_ahead_cm") or (), np.float32) if self._terrain is not None else np.zeros(0)
        if self._terrain is not None:
            self._plane_ids = jp.array(planes)
            self._geom_pos, self._geom_quat = jp.asarray(m.geom_pos, jp.float32), jp.asarray(m.geom_quat, jp.float32)
            d = mujoco.MjData(m)
            d.qpos[m.jnt_qposadr[servo]] = np.radians(pose_deg)
            mujoco.mj_kinematics(m, d)
            self._start_paws = jp.asarray(d.site_xpos[:4, :2], jp.float32)

    # ------------------------------------------------------------------ sizes
    @property
    def observation_size(self) -> Dict[str, int]:
        n_corr = 8 + 4 * self._loop + 4 * (self._clocks > 0.0) if self._paw_mode else self._ik_npar
        n_pol = 22 + n_corr + 2 + 4 + int(self._rhythm) + int(self._air) + int(self._drop_on) + int(self._lift_on) + SIZE_CMD_OBS   # 39 / 40 / 41 (+ lean)
        # 82 (+ 2: centre of gravity, + 7: paw heights over the ground, slope, roughness, + 1: grip, + 1: servo strength,
        # + 4 per point of terrain.critic_ahead_cm)
        grip = int(self._terrain is not None and bool(self._terrain.grip))
        return {"state": n_pol, "privileged_state": n_pol + 43 + 2 * int(self._cog_on) + 7 * int(self._terrain is not None)
                + 4 * len(self._ahead) + grip + int(self._strength_rand > 0.0)}

    @property
    def action_size(self) -> int:
        return ik_gait_gen.N_PAW_ACTIONS + self._rhythm + self._air + 4 * self._loop if self._paw_mode else self._ik_npar + 4      # 12 | 13 (+ lean)

    @property
    def backend(self) -> str:
        return "mjx"

    @property
    def dt(self) -> float:
        return self._dt

    # ------------------------------------------------------------------ command
    def _schedule_cmd(self, t):
        """[vx, omega = kappa * vx] of the schedule at episode time t; vx = 0: the third value is omega (on the spot)."""
        idx = jp.clip(jp.searchsorted(self._sched_t, t, side="right") - 1, 0, self._sched_t.shape[0] - 1)
        vx = self._sched_v[idx]
        return jp.array([vx, self._sched_k[idx] * jp.where(vx == 0.0, 1.0, vx)])

    def _sample_cmd(self, key):
        lo, hi = self._cmd_vx_range
        if not self._curv_on and self._vx_back is None:
            return jp.array([jax.random.uniform(key, (), minval=lo, maxval=hi), 0.0])
        k_v, k_s, k_k = jax.random.split(key, 3)
        vx = jax.random.uniform(k_v, (), minval=lo, maxval=hi)
        if self._curv_on:
            kappa = jax.random.uniform(k_k, (), minval=-self._curv_max, maxval=self._curv_max)
            kappa = jp.where(jax.random.uniform(k_s, ()) < self._p_straight, 0.0, kappa)
        else:
            kappa = jp.array(0.0)
        if self._vx_back is not None:
            k_b, k_bv = jax.random.split(jax.random.fold_in(key, 7))
            back = jax.random.uniform(k_b, ()) < self._p_back
            vx_b = jax.random.uniform(k_bv, (), minval=min(self._vx_back), maxval=max(self._vx_back))
            vx = jp.where(back, vx_b, vx)
            if not self._curv_back:
                kappa = jp.where(back, 0.0, kappa)
        if self._yaw_max > 0.0:            # u in +-1 = kappa / curv_max; more gentle than tight turns
            u = kappa / self._curv_max
            omega = jp.sign(u) * jp.abs(u) ** 1.5 * ik_gait_gen.yaw_limit(vx, self._yaw_max, self._yaw_per_v)
            k_p, k_w = jax.random.split(jax.random.fold_in(key, 9))
            spin = jax.random.uniform(k_p, ()) < self._p_spin
            w = jax.random.uniform(k_w, (), minval=-1.0, maxval=1.0)
            w = jp.where(w < 0.0, -1.0, 1.0) * (self._spin_min + jp.abs(w) * (self._yaw_max - self._spin_min))
            return jp.array([jp.where(spin, 0.0, vx), jp.where(spin, w, omega)])
        return jp.array([vx, kappa * vx])

    def _sample_timer(self, key):
        lo, hi = self._cmd_resample_s
        return jax.random.uniform(key, (), minval=lo, maxval=hi)

    def _command_step(self, info, first, step_counter):
        """Returns (cmd the policy acted on this step, cmd for the next obs, info updates).
        Each env has its own command timer; when it runs out a new command is drawn (also
        mid-episode). brax's AutoResetWrapper restores the env's very first obs after a reset,
        so every episode starts with that obs's command `cmd_first`."""
        if self._sched_t is not None:
            cmd_cur = jp.where(first, self._schedule_cmd(0.0), info["cmd"])
            cmd_next = self._schedule_cmd(step_counter * self.dt)
            return cmd_cur, cmd_next, {"cmd": cmd_next}
        rng, k_t0, k_t1, k_v = jax.random.split(info["cmd_rng"], 4)
        cmd_cur = jp.where(first, info["cmd_first"], info["cmd"])
        timer = jp.where(first, self._sample_timer(k_t0), info["cmd_timer"]) - self.dt
        expired = timer <= 0.0
        cmd_next = jp.where(expired, self._sample_cmd(k_v), cmd_cur)
        timer = jp.where(expired, self._sample_timer(k_t1), timer)
        return cmd_cur, cmd_next, {"cmd": cmd_next, "cmd_timer": timer, "cmd_rng": rng}

    # ------------------------------------------------------------------ body height
    def _sample_drop(self, key):
        k_u, k_d = jax.random.split(key)
        u = jax.random.uniform(k_u, ())
        d = jax.random.uniform(k_d, (), minval=0.0, maxval=self._drop_max)
        return jp.where(u < self._p_drop_zero, 0.0, jp.where(u > 1.0 - self._p_drop_full, self._drop_max, d))

    def _sample_drop_timer(self, key):
        lo, hi = self._drop_resample_s
        return jax.random.uniform(key, (), minval=lo, maxval=hi)

    def _start_angles(self, drop):
        """Joint angles [rad] of standing with the body `drop` cm lower (episode start)."""
        return jp.deg2rad(ik_gait_gen.stance_deg(self._ik_cx, self._ik_ch, drop))

    def _drop_info_reset(self, key):
        """Episodes also start lowered: the robot can duck, stop, and walk on from the low stance."""
        k_d, k_t, k_r = jax.random.split(key, 3)
        if self._sched_t is not None:
            drop = self._sched_d[0]
        else:
            drop = self._sample_drop(k_d)
        return {"drop": drop, "drop_first": drop, "drop_target": drop, "start_angles": self._start_angles(drop),
                "drop_timer": self._sample_drop_timer(k_t), "drop_rng": k_r}

    def _drop_command_step(self, info, first, step_counter):
        """(drop of this step = in the current obs, drop of the next obs, info updates)."""
        cur = jp.where(first, info["drop_first"], info["drop"])
        if self._sched_t is not None:
            idx = jp.clip(jp.searchsorted(self._sched_t, step_counter * self.dt, side="right") - 1,
                          0, self._sched_t.shape[0] - 1)
            nxt = ik_gait_gen.drop_step(cur, self._sched_d[idx], self._drop_max, self.dt)
            return cur, nxt, {"drop": nxt}
        rng, k_t0, k_t1, k_d = jax.random.split(info["drop_rng"], 4)
        target = jp.where(first, info["drop_first"], info["drop_target"])
        timer = jp.where(first, self._sample_drop_timer(k_t0), info["drop_timer"]) - self.dt
        expired = timer <= 0.0
        target = jp.where(expired, self._sample_drop(k_d), target)
        timer = jp.where(expired, self._sample_drop_timer(k_t1), timer)
        applied = target
        if self._p_lift_edges > 0.0:       # nobody ducks while pulling R2 at an edge
            applied = jp.where(self._on_edges(info, first) & info["lift_pull"], 0.0, target)
        nxt = ik_gait_gen.drop_step(cur, applied, self._drop_max, self.dt)
        return cur, nxt, {"drop": nxt, "drop_target": target, "drop_timer": timer, "drop_rng": rng}

    # ------------------------------------------------------------------ higher steps
    def _on_edges(self, info, first):
        """Ground of this episode where the driver pulls R2: paving, cables, stairs, or everything rough from
        command.lift_from_cm on. (Not known in the first step: the ground comes after the command.)"""
        g = info["ground"]
        high = self._terrain.height_cm(g["patch"]) >= self._lift_from_cm if self._lift_from_cm > 0.0 else self._terrain.has_edges(g["patch"])
        return (g["rough"] > 0.0) & high & ~first

    def _sample_lift(self, key):
        k_u, k_d = jax.random.split(key)
        u = jax.random.uniform(k_u, ())
        d = jax.random.uniform(k_d, (), minval=0.0, maxval=self._lift_max)
        return jp.where(u < self._p_lift_zero, 0.0, jp.where(u > 1.0 - self._p_lift_full, self._lift_max, d))

    def _sample_lift_timer(self, key):
        lo, hi = self._lift_resample_s
        return jax.random.uniform(key, (), minval=lo, maxval=hi)

    def _lift_info_reset(self, key, drop, cmd):
        """Episodes also start lifted (trigger held when the stick moves), never while lowered
        (nor walking backward, if the lift is off there)."""
        k_d, k_t, k_r = jax.random.split(key, 3)
        target = self._sched_l[0] if self._sched_t is not None else self._sample_lift(k_d)
        lift = jp.where(drop > 0.0, 0.0, target)
        if self._lift_back_off:
            lift = jp.where(cmd[0] < 0.0, 0.0, lift)
        out = {"lift": lift, "lift_first": lift, "lift_target": target, "lift_target_first": target,
               "lift_timer": self._sample_lift_timer(k_t), "lift_rng": k_r}
        if self._p_lift_edges > 0.0:
            out["lift_pull"] = jp.array(True)
        return out

    def _lift_command_step(self, info, first, step_counter, drop_next, cmd_next):
        """(lift of this step = in the current obs, lift of the next obs, info updates)."""
        cur = jp.where(first, info["lift_first"], info["lift"])
        if self._sched_t is not None:
            idx = jp.clip(jp.searchsorted(self._sched_t, step_counter * self.dt, side="right") - 1,
                          0, self._sched_t.shape[0] - 1)
            nxt = ik_gait_gen.lift_step(cur, self._sched_l[idx], self._lift_max, drop_next, self.dt)
            return cur, nxt, {"lift": nxt}
        rng, k_t0, k_t1, k_d = jax.random.split(info["lift_rng"], 4)
        target = jp.where(first, info["lift_target_first"], info["lift_target"])
        timer = jp.where(first, self._sample_lift_timer(k_t0), info["lift_timer"]) - self.dt
        expired = timer <= 0.0
        target = jp.where(expired, self._sample_lift(k_d), target)
        timer = jp.where(expired, self._sample_lift_timer(k_t1), timer)
        held, driver = target, {}
        if self._p_lift_edges > 0.0:       # the driver sees edges: R2 fully pulled or not at all, decided anew with the timer
            pull = jax.random.uniform(jax.random.fold_in(k_d, 1), ()) < self._p_lift_edges
            pull = jp.where(first | expired, pull, info["lift_pull"])
            held, driver = jp.where(self._on_edges(info, first), jp.where(pull, self._lift_max, 0.0), target), {"lift_pull": pull}
        applied = jp.where(cmd_next[0] < 0.0, 0.0, held) if self._lift_back_off else held   # trigger held
        nxt = ik_gait_gen.lift_step(cur, applied, self._lift_max, drop_next, self.dt)
        return cur, nxt, {"lift": nxt, "lift_target": target, "lift_timer": timer, "lift_rng": rng, **driver}

    def _lift_cmd(self, cmd, lift):
        """The command as the policy gets it: with command.lift_vx_range the lift narrows the forward
        speed range (firmware stick mapping); otherwise unchanged."""
        if not self._lift_vx_on:
            return cmd
        cmd = ik_gait_gen.lift_speed(cmd, lift, self._lift_max, self._cmd_vx_range, self._lift_vx, self._lift_slow_power)
        if self._yaw_max > 0.0:            # turns slower with higher steps too
            lim = ik_gait_gen.yaw_limit(cmd[0], self._yaw_max, self._yaw_per_v, lift / self._lift_max, self._yaw_lift)
            cmd = cmd.at[1].set(jp.clip(cmd[1], -lim, lim))
        return cmd

    # ------------------------------------------------------------------ reset / step
    def reset(self, rng: jp.ndarray) -> State:
        rng, rng1, rng2, rng3 = jax.random.split(rng, 4)
        q = jp.array(self.sys.qpos0)
        qd = jp.zeros(self.sys.qd_size())
        # default pose + uniform noise +-0.05 rad, base velocity and roll/pitch noise
        init_joint_angles = self._joint_angs_init * self._bound_ang
        drop_info = {}
        if self._drop_on:                  # own random key: the draws above / below stay the same
            drop_info = self._drop_info_reset(jax.random.fold_in(rng, 11))
            init_joint_angles = drop_info["start_angles"]
            q = q.at[2].add(-0.01 * drop_info["drop"])
        cmd_rng, k_v, k_t = jax.random.split(rng, 3)
        cmd = self._schedule_cmd(0.0) if self._sched_t is not None else self._sample_cmd(k_v)
        lift_info = self._lift_info_reset(jax.random.fold_in(rng, 13), drop_info["drop"], cmd) if self._lift_on else {}
        init_joint_angles = init_joint_angles + jax.random.uniform(rng1, (self._n_joints,), minval=-0.05, maxval=0.05)
        q = q.at[self._joint_qpos_ids].set(init_joint_angles)
        base_vel_noise = jax.random.uniform(rng2, (6,), minval=jp.array([-0.1, -0.1, -0.05, -0.2, -0.2, -0.2]),
                                            maxval=jp.array([0.1, 0.1, 0.05, 0.2, 0.2, 0.2]))
        qd = qd.at[:6].set(base_vel_noise)
        roll_pitch_noise = jax.random.uniform(rng3, (2,), minval=-0.05, maxval=0.05)
        dq = jp.array([1.0, roll_pitch_noise[0] / 2.0, roll_pitch_noise[1] / 2.0, 0.0])
        dq = dq / jp.linalg.norm(dq)
        q = q.at[3:7].set(_quat_multiply(q[3:7], dq))
        ground, start_q = None, q[2:7]
        if self._terrain is not None:      # own random key; stand on the ground, tilted like it
            k_g, k_l, g_rng = jax.random.split(jax.random.fold_in(rng, 23), 3)
            level = self._terrain.first_level(k_l)
            ground = self._terrain.sample(k_g, level) if self._ground is None else self._ground
            q = self._place(q, start_q, ground)
        sim_state = pipeline.init(self.sys, q, qd)

        init_joint_angs_norm = (init_joint_angles - self._default_angles) / self._joint_range
        ik_info = {"ik_params": ik_gait_gen.initial_params(self._ik_npar), "ik_phase": jp.array(0.0),
                   "ik_dphi": jp.zeros(4), "ik_dir": jp.array(1.0)}
        if self._paw_mode:
            ik_info.update(paw_x=jp.zeros(4), paw_up=jp.zeros(4), **({"paw_pos": jp.zeros(4)} if self._loop else {}))
        if self._average:
            ik_info["ik_output"] = jp.zeros(self.action_size)
        cmd_obs = self._lift_cmd(cmd, lift_info.get("lift"))
        obs = self._get_obs(sim_state, init_joint_angs_norm, self._ik_last(ik_info),
                            swing_ema=jp.full(4, 0.25), t_since=jp.zeros(4), joint_amp=jp.zeros(8),
                            joint_mean=jp.zeros(8), cmd=cmd_obs,
                            joint_vel=jp.zeros(8) if self._fw_vel_obs else None, drop=drop_info.get("drop"),
                            lift=lift_info.get("lift"), cog=jp.zeros(2) if self._cog_on else None, ground=ground,
                            real={"strength": jp.array(1.0), "tilt": jp.zeros(2), "key": rng} if self._real_on else None)
        info = {
            "step_counter": jp.array(0, dtype=jp.int32),
            # read by brax PPO (bootstrap_on_timeout); kept 0 as in the baseline training, so
            # episode ends by the time limit are not bootstrapped
            "time_out": jp.array(0.0, dtype=jp.float32),
            "joint_norm": init_joint_angs_norm,     # commanded joint targets, (deg - default) / range
            "air_time": jp.zeros(4),
            "prev_paw_pos": sim_state.site_xpos[self._paw_site_ids],
            "prev_targets": init_joint_angles,      # commanded joint targets of the last step [rad]
            **({"target_change": jp.zeros(self._n_joints)} if self._fac_jitter > 0.0 else {}),
            "swing_ema": jp.full(4, 0.25),          # per-foot EMA of 'in the air' (critic)
            "t_since": jp.zeros(4),                 # time since each foot's last landing [s] (critic)
            "joint_mean_ema": jp.zeros(8),          # sliding mean / variance of the joint targets (critic)
            "joint_var_ema": jp.zeros(8),
            "in_air": jp.zeros(4),                  # hysteresis foot state
            "yaw_ema": jp.array(0.0),               # EMA of the body yaw rate [rad/s]
            "cmd": cmd,                             # command in the current obs [vx m/s, yaw rate rad/s]
                                                    # (before the lift narrows the speed range, _lift_cmd)
            "cmd_first": cmd,                       # command in the reset obs (see _command_step)
            "psi_ref": jp.array(0.0),               # heading reference [rad]
            "cmd_timer": self._sample_timer(k_t),
            "cmd_rng": cmd_rng,
        }
        if ground is not None:             # start_q: height and orientation at the start on the flat floor
            info.update(ground=ground, start_q=start_q, ground_level=level, ground_rng=g_rng, way=jp.zeros(2), fell=jp.array(False))
        info.update(drop_info)
        info.update(lift_info)
        info.update(self._model_info_reset(drop_info.get("start_angles", self._default_angles)))
        info.update(ik_info)
        if self._servo_error > 0.0:        # own random key; drawn anew at the first step of an episode
            info["servo_rng"], info["servo_error"] = jax.random.fold_in(rng, 17), jp.zeros(self._n_joints)
        if self._real_on:
            info["real_rng"], info["real"] = jax.random.fold_in(rng, 29), {"strength": jp.array(1.0), "tilt": jp.zeros(2)}
        if self._cog_on:
            info["cog_rng"], info["cog_mm"] = jax.random.fold_in(rng, 19), jp.zeros(2)
        zero = jp.array(0.0)
        metrics = {k: zero for k in ("vel_tracking", "yaw_track", "heading", "orientation", "slew", "ik_smooth",
                                     "forward_vel", "fallen", "cmd_vx", "vel_err", "yaw_rate_cmd", "yaw_err")}
        metrics["reward"] = zero
        metrics["up_z"] = jp.array(1.0)
        return State(sim_state, obs, jp.array(0.0), jp.array(0.0), metrics, info)

    def _place(self, q, start_q, ground):
        """qpos of standing on the ground, tilted like it, from the start pose on the flat floor (z, quaternion)."""
        z, tilt = self._terrain.start(ground, self._start_paws, start_q[0])
        return q.at[2].set(z).at[3:7].set(_quat_multiply(tilt, start_q[1:]))

    def _ground_step(self, info, first, sim_state):
        """(ground of this step, paw positions, state, info updates). At the first step of an episode: the difficulty from
        the last episode, new ground, and the robot is put onto it."""
        paws = sim_state.site_xpos[self._paw_site_ids]
        rng, k_l, k_g = jax.random.split(info["ground_rng"], 3)
        started = info["step_counter"] > 0             # not at the env's very first step
        level = jp.where(first & started, self._terrain.next_level(k_l, info["ground_level"], info["fell"], info["way"][0], info["way"][1]),
                         info["ground_level"])
        ground = info["ground"]
        if self._ground is None:
            new = self._terrain.sample(k_g, level)
            ground = jax.tree_util.tree_map(lambda a, b: jp.where(first & started, a, b), new, ground)
        q = self._place(sim_state.qpos, info["start_q"], ground)
        sim_state = sim_state.replace(qpos=jp.where(first, q, sim_state.qpos))
        paws = jp.where(first, paws.at[:, :2].set(self._start_paws), paws)
        way = jp.where(first, jp.zeros(2), info["way"])
        return ground, paws, sim_state, way, {"ground": ground, "ground_level": level, "ground_rng": rng}

    def _shift_cog(self, mm):
        """System with the whole robot's centre of gravity moved by mm = [forward, left]."""
        ipos = jp.asarray(self.sys.body_ipos)
        return self.sys.tree_replace({"body_ipos": ipos.at[self._body_id, :2].add(mm * self._cog_gain)})

    def _model_info_reset(self, start_angles):
        """Episode-start state of the dead-time buffer / firmware actuator model."""
        out = {}
        if self._act_delay > 0:
            out["act_buf"] = jp.tile(start_angles, (self._act_delay, 1))
        if self._fw_vel_obs:
            out["fw_pos"] = start_angles
            out["fw_vel"] = jp.zeros(self._n_joints)
        return out

    def _episode_info(self, state: State) -> Dict[str, Any]:
        """Per-episode info, cleared at the first step of every episode. brax's AutoResetWrapper
        restores only pipeline_state and obs after `done`, never the env's own info; its
        EpisodeWrapper keeps info['steps'], which is 0 at the first step of an episode."""
        first = state.info.get("steps", jp.array(-1.0)) == 0
        fresh_paw_pos = state.pipeline_state.site_xpos[self._paw_site_ids]
        start = state.info["start_angles"] if self._drop_on else self._default_angles
        return {
            "air_time": jp.where(first, jp.zeros(4), state.info["air_time"]),
            "prev_paw_pos": jp.where(first, fresh_paw_pos, state.info["prev_paw_pos"]),
            "swing_ema": jp.where(first, jp.full(4, 0.25), state.info["swing_ema"]),
            "t_since": jp.where(first, jp.zeros(4), state.info["t_since"]),
            "joint_mean_ema": jp.where(first, jp.zeros(8), state.info["joint_mean_ema"]),
            "joint_var_ema": jp.where(first, jp.zeros(8), state.info["joint_var_ema"]),
            "in_air": jp.where(first, jp.zeros(4), state.info["in_air"]),
            "yaw_ema": jp.where(first, 0.0, state.info["yaw_ema"]),
            **{k: jp.where(first, v, state.info[k]) for k, v in self._model_info_reset(start).items()},
        }

    def step(self, state: State, action: jp.ndarray) -> State:
        sim_state = state.pipeline_state
        ep = self._episode_info(state)
        first_step = state.info.get("steps", jp.array(-1.0)) == 0
        output = action
        if self._average:                  # back and forth from step to step cancels out, 10 ms later on average
            action = 0.5 * (action + jp.where(first_step, 0.0, state.info["ik_output"]))
        step_counter = jp.where(first_step, 0, state.info["step_counter"]) + 1
        cmd_cur, cmd_next, cmd_info = self._command_step(state.info, first_step, step_counter)
        drop_cur = drop_next = lift_cur = lift_next = None
        centre_x, centre_h = self._ik_cx, self._ik_ch
        if self._drop_on:
            drop_cur, drop_next, drop_info = self._drop_command_step(state.info, first_step, step_counter)
            cmd_info = {**cmd_info, **drop_info}
            centre_x, centre_h = ik_gait_gen.lowered_stance(centre_x, centre_h, drop_cur)
        if self._lift_on:
            lift_cur, lift_next, lift_info = self._lift_command_step(state.info, first_step, step_counter, drop_next,
                                                                     cmd_next)
            cmd_info = {**cmd_info, **lift_info}
        cmd_cur, cmd_next = self._lift_cmd(cmd_cur, lift_cur), self._lift_cmd(cmd_next, lift_next)
        target_vx = cmd_cur[0]

        # IK gait: action -> gait parameters (rate-limited) -> phase -> foot path -> 2-link IK
        npar = self._ik_npar
        params_prev = jp.where(first_step, ik_gait_gen.initial_params(npar), state.info["ik_params"])
        phase_prev = jp.where(first_step, 0.0, state.info["ik_phase"])
        dir_prev = jp.where(first_step, 1.0, state.info["ik_dir"])
        if self._paw_mode:                 # the gait comes from the command alone
            lag = {}
            if (self._lag, self._lag_gain) != (0.25, 1.0):      # with R2: the old lag
                calm = 1.0 - lift_cur / self._lift_max if self._lift_on else 1.0
                lag = {"lag": ik_gait_gen.LAM_FF + (self._lag - ik_gait_gen.LAM_FF) * calm, "gain": 1.0 + (self._lag_gain - 1.0) * calm}
            target = ik_gait_gen.feedforward_params(target_vx, cmd_cur[1], drop_cur, **lag)
            if self._rhythm:
                target = ik_gait_gen.rhythm(target, action[12])
            if self._air:
                target = ik_gait_gen.air_time(target, action[12], params_prev[7], self.dt)
        else:
            target = ik_gait_gen.params_ff_residual(target_vx, cmd_cur[1], action[:npar], drop_cur, self._ik_s_min)
        params = ik_gait_gen.rate_limit(params_prev, target, self.dt, self._ik_rate_s)
        phase = jp.mod(phase_prev + self.dt / params[6], 1.0)
        direction = ik_gait_gen.direction_step(dir_prev, params, self.dt)   # footfall order
        dphi_prev = jp.where(first_step, jp.zeros(4), state.info["ik_dphi"])
        shift_act = action[8:12] if self._paw_mode else action[npar:]
        if self._clocks:                   # a clock per leg: faster or slower than the gait
            dphi = jp.mod(dphi_prev + self._clocks * jp.clip(shift_act, -1.0, 1.0) * self.dt / params[6] + 0.5, 1.0) - 0.5
        else:
            dphi = ik_gait_gen.phase_shift_step(dphi_prev, shift_act, self._ik_dphi, self.dt, self._ik_dphi_rate_s)
        offsets = ik_gait_gen.gait_offsets(direction, params[8]) + dphi
        ik_info = {"ik_params": params, "ik_phase": phase, "ik_dir": direction, "ik_dphi": dphi}
        if self._paw_mode:
            prev = {k: jp.where(first_step, 0.0, state.info[k]) for k in ("paw_x", "paw_up")}
            corr = {"paw_x": ik_gait_gen.correction_step(prev["paw_x"], action[0:4], self._step_range, self.dt,
                                                         self._loop_rate_s if self._loop else self._paw_rate_s),
                    "paw_up": ik_gait_gen.correction_step(prev["paw_up"], action[4:8], self._paw_range, self.dt, self._paw_rate_s)}
            ik_info.update(corr)
            loop, paw_x = params, corr["paw_x"]
            if self._loop:
                old = jp.where(first_step, 0.0, state.info["paw_pos"])
                paw_x = ik_gait_gen.correction_step(old, action[-4:], self._paw_range, self.dt, self._loop_rate_s)
                loop, ik_info["paw_pos"] = params.at[0:4].set(corr["paw_x"]), paw_x
            joint_angs = jp.deg2rad(ik_gait_gen.joint_deg(
                phase, loop, centre_x, centre_h, offsets, paw_x=paw_x, paw_up=corr["paw_up"],
                heights=ik_gait_gen.paw_mode_heights(params, self._swing_h, lift_cur, self._lift_max), stride=self._stride,
                pitch=_pitch(state.pipeline_state.xquat[self._body_id]) if self._ik_level else None))
        else:
            joint_angs = jp.deg2rad(ik_gait_gen.joint_deg(phase, params, centre_x, centre_h, offsets, lift_cur))
        # smoothness of the applied parameters and shifts (normalised to their ranges)
        penalty_ik_smooth = self._fac_ik_smooth * jp.sum(jp.square(
            ik_gait_gen.params_to_norm(params) - ik_gait_gen.params_to_norm(params_prev)))
        d_shift = dphi - dphi_prev
        if self._clocks:                   # the short way round
            d_shift = jp.mod(d_shift + 0.5, 1.0) - 0.5
        penalty_ik_smooth += self._fac_ik_smooth * jp.sum(jp.square(d_shift / self._ik_dphi))
        if self._paw_mode:
            penalty_ik_smooth += self._fac_paw_smooth * sum(
                jp.sum(jp.square((corr[k] - prev[k]) / r)) for k, r in (("paw_x", self._step_range), ("paw_up", self._paw_range)))
        penalty_ik_smooth = penalty_ik_smooth * self._per_step

        joint_angs = jp.clip(joint_angs, -self._bound_ang, self._bound_ang)
        joint_angs = jp.clip(joint_angs, self._joint_min, self._joint_max)   # mechanical limits
        model_info = {}
        if self._act_delay > 0:            # dead time: the physics gets the target of D steps ago
            buf = ep["act_buf"]
            phys_angs = buf[0]
            model_info["act_buf"] = jp.concatenate([buf[1:], joint_angs[None]], axis=0)
        else:
            phys_angs = joint_angs
        sub_angs = None
        if self._sub_delay is not None:    # dead time in physics steps: the target each of them gets
            past = joint_angs[None] if self._act_delay == 0 else jp.concatenate([ep["act_buf"], joint_angs[None]], axis=0)
            sub_angs = past[self._act_delay + (np.arange(self._hold_steps) - self._sub_delay) // self._hold_steps]
        fw_vel = None
        if self._fw_vel_obs:               # firmware actuator model, fed with the current command
            fw_pos, fw_vel = self._fw_actuator_step(ep["fw_pos"], ep["fw_vel"], joint_angs)
            model_info["fw_pos"], model_info["fw_vel"] = fw_pos, fw_vel
        if self._servo_error > 0.0:
            s_rng, s_key = jax.random.split(state.info["servo_rng"])
            drawn = jax.random.uniform(s_key, (self._n_joints,), minval=-self._servo_error, maxval=self._servo_error)
            error = jp.where(first_step, drawn, state.info["servo_error"])
            model_info["servo_rng"], model_info["servo_error"] = s_rng, error
            phys_angs = phys_angs + error
            sub_angs = None if sub_angs is None else sub_angs + error
        actuator_targets = phys_angs[self._actuator_from_joint]
        sys = self.sys
        cog = None
        if self._cog_on:
            c_rng, c_key = jax.random.split(state.info["cog_rng"])
            cog = jp.where(first_step, self._cog_rand * jax.random.uniform(c_key, (2,), minval=-1.0, maxval=1.0), state.info["cog_mm"])
            model_info["cog_rng"], model_info["cog_mm"] = c_rng, cog
            sys = self._shift_cog(cog)
        real = None
        if self._real_on:                  # servo strength and tilt error of this episode, noise of this step
            r_rng, r_s, r_t, r_n = jax.random.split(state.info["real_rng"], 4)
            old = state.info["real"]
            real = {"strength": jp.where(first_step, 1.0 + self._strength_rand * jax.random.uniform(r_s, (), minval=-1.0, maxval=1.0), old["strength"]),
                    "tilt": jp.where(first_step, self._sensor_err[0] * jax.random.uniform(r_t, (2,), minval=-1.0, maxval=1.0), old["tilt"])}
            model_info["real_rng"], model_info["real"] = r_rng, real
            if self._strength_rand > 0.0:  # torque limit and gain together: top speed = torque limit / damping
                sys = sys.tree_replace({"actuator_forcerange": jp.asarray(sys.actuator_forcerange) * real["strength"],
                                        "actuator_gainprm": jp.asarray(sys.actuator_gainprm) * real["strength"],
                                        "actuator_biasprm": jp.asarray(sys.actuator_biasprm) * real["strength"]})
            real = dict(real, key=r_n)

        ground, ground_info = None, {}
        if self._terrain is not None:
            ground, paws, sim_state, way, ground_info = self._ground_step(state.info, first_step, sim_state)
            sim_state = sim_state.replace(site_xpos=sim_state.site_xpos.at[self._paw_site_ids].set(paws))
            ep["prev_paw_pos"] = jp.where(first_step, paws, ep["prev_paw_pos"])
            if self._terrain.grip:         # the higher friction of two touching geoms counts: set all of them
                fr = jp.asarray(sys.geom_friction)
                sys = sys.tree_replace({"geom_friction": fr.at[:, 0].set(ground["grip"])})

        def body(s, sub_target):
            s_sys = sys
            if ground is not None:         # the planes follow the paws and the body
                pos, quat = self._terrain.planes(ground, s.site_xpos[self._paw_site_ids], s.xpos[self._body_id])
                s_sys = sys.tree_replace({"geom_pos": self._geom_pos.at[self._plane_ids].set(pos),
                                          "geom_quat": self._geom_quat.at[self._plane_ids].set(quat)})
            return pipeline.step(s_sys, s, actuator_targets if sub_target is None else sub_target), None
        sub_targets = None if sub_angs is None else sub_angs[:, self._actuator_from_joint]
        sim_state, _ = jax.lax.scan(body, sim_state, sub_targets, length=self._hold_steps)

        joint_angs_norm = (joint_angs - self._default_angles) / self._joint_range

        # ---------------------------------------------------------------- reward
        body_quat = sim_state.xquat[self._body_id]
        up_vec = _quat_rotate(body_quat, _UP_VEC)

        # Speed along the heading reference, which turns with the commanded yaw rate
        forward_displacement = sim_state.xpos[self._body_id, 0] - state.pipeline_state.xpos[self._body_id, 0]
        speed_x = forward_displacement / self.dt
        psi_cur = jp.where(first_step, 0.0, state.info["psi_ref"])
        psi_next = psi_cur + cmd_cur[1] * self.dt
        if self._curv_on:
            dy = sim_state.xpos[self._body_id, 1] - state.pipeline_state.xpos[self._body_id, 1]
            speed_x = (forward_displacement * jp.cos(psi_cur) + dy * jp.sin(psi_cur)) / self.dt
        reward_vel = vel_tracking_reward(speed_x, target_vx, self._fac_vel_tracking)

        global_linvel = sim_state.qd[:3]
        local_linvel = _quat_rotate(_quat_inv(body_quat), global_linvel)

        body_angvel = sim_state.cvel[self._body_id, :3]
        reward_yaw_track, yaw_ema = yaw_track_reward(ep["yaw_ema"], body_angvel[2], cmd_cur[1],
                                                     self._yaw_track_alpha, self._yaw_track_sigma,
                                                     self._fac_yaw_track, self._yaw_track_rel)
        roll = up_vec[1]
        if ground is not None:             # on a side slope anything between level and parallel to the ground is fine
            side = self._terrain.normal(ground, sim_state.xpos[self._body_id, :2])[1]
            roll = roll - jp.clip(roll, jp.minimum(0.0, side), jp.maximum(0.0, side))
        penalty_orientation = self._fac_orient_roll * roll**2

        prev_targets = jp.where(first_step, joint_angs, state.info["prev_targets"])
        penalty_slew = slew_penalty(joint_angs, prev_targets, self.dt, self._slew_limit, self._fac_slew)
        penalty_wobble = 0.0
        if self._fac_wobble > 0.0:         # rocking about the roll and pitch axes; free with full R2: climbing needs it
            easy = 1.0 - lift_cur / self._lift_max if self._lift_on else 1.0
            penalty_wobble = self._fac_wobble * easy * jp.sum(jp.square(sim_state.qd[3:5]))
        penalty_jitter, jitter_info = 0.0, {}
        if self._fac_jitter > 0.0:         # back and forth of the servo targets (second difference); a steady movement is free
            change = joint_angs - prev_targets
            last = jp.where(first_step, 0.0, state.info["target_change"])
            penalty_jitter = self._fac_jitter * jp.sum(jp.square(change - last))
            jitter_info["target_change"] = change

        if self._curv_on:
            quat_rel = _quat_multiply(yaw_quat(-psi_next), body_quat)
            penalty_heading, yaw_err = heading_penalty(quat_rel, local_linvel[1], self._fac_heading,
                                                       self._fac_lateral, yaw_clip=0.5)
        else:
            penalty_heading, yaw_err = heading_penalty(body_quat, local_linvel[1], self._fac_heading,
                                                       self._fac_lateral)

        penalty_height = self._fac_height * jp.square(jp.mean(corr["paw_up"])) if self._paw_mode else 0.0

        penalty_clear = 0.0
        if self._fac_clear > 0.0:
            swing = (jp.mod(phase + offsets, 1.0) <= params[7]).astype(jp.float32)
            low = self._too_low(sim_state, ground, jp.sign(target_vx))
            penalty_clear = self._fac_clear * jp.sum(swing * low) / jp.maximum(jp.sum(swing), 1.0)

        reward_raw = (reward_vel
                      + reward_yaw_track
                      - penalty_ik_smooth
                      - penalty_slew
                      - penalty_jitter
                      - penalty_wobble
                      - penalty_heading
                      - penalty_height
                      - penalty_clear
                      - penalty_orientation)
        fallen = up_vec[2] < self._fallen_up_threshold
        if ground is not None:             # for the next episode's difficulty: way along the command, commanded way
            sign = jp.where(target_vx < 0.0, -1.0, 1.0)
            ground_info.update(way=way + jp.array([speed_x * sign, jp.abs(target_vx)]) * self.dt, fell=fallen)
        done = fallen.astype(jp.float32)    # episode length: brax's EpisodeWrapper (ppo.episode_length)
        reward = terminal_reward(fallen, reward_raw, self.dt, self._fall_cost)

        # ---------------------------------------------------------------- critic features
        paw_z = self.paw_z(sim_state, ground_info)
        contact, in_air = paw_contact_hysteresis(paw_z, ep["in_air"], _CONTACT_HEIGHT_THRESHOLD, self._lift_height)
        landing = contact * (ep["air_time"] > 0)
        air_time = (ep["air_time"] + self.dt) * (1.0 - contact)
        t_since = (ep["t_since"] + self.dt) * (1.0 - landing)
        alpha = self._critic_alpha
        swing_ema = ep["swing_ema"] + alpha * ((1.0 - contact) - ep["swing_ema"])
        joint_mean_ema = ep["joint_mean_ema"] + alpha * (joint_angs_norm - ep["joint_mean_ema"])
        joint_var_ema = ep["joint_var_ema"] + alpha * (jp.square(joint_angs_norm - joint_mean_ema) - ep["joint_var_ema"])
        curr_paw_pos = sim_state.site_xpos[self._paw_site_ids]

        obs = self._get_obs(sim_state, joint_angs_norm, self._ik_last(ik_info), air_time=air_time,
                            prev_paw_pos=ep["prev_paw_pos"], swing_ema=swing_ema, t_since=t_since,
                            joint_amp=jp.sqrt(joint_var_ema + 1e-8), contact=contact,
                            joint_mean=joint_mean_ema, cmd=cmd_next, psi_ref=psi_next, joint_vel=fw_vel,
                            drop=drop_next, lift=lift_next, cog=cog, ground=ground, real=real)

        new_info = dict(state.info)
        new_info.update({
            "step_counter": step_counter,
            "time_out": jp.array(0.0, dtype=jp.float32),
            "joint_norm": joint_angs_norm,
            "air_time": air_time,
            "prev_paw_pos": curr_paw_pos,
            "prev_targets": joint_angs,
            "swing_ema": swing_ema,
            "t_since": t_since,
            "in_air": in_air,
            "yaw_ema": yaw_ema,
            "joint_mean_ema": joint_mean_ema,
            "joint_var_ema": joint_var_ema,
            **model_info,
            **ik_info,
            **jitter_info,
            **({"ik_output": output} if self._average else {}),
        })
        new_info.update(cmd_info)
        new_info.update(ground_info)
        new_info["psi_ref"] = psi_next

        new_metrics = dict(state.metrics)
        new_metrics.update({
            "reward": reward,
            "vel_tracking": reward_vel * self.dt,
            "yaw_track": reward_yaw_track * self.dt,
            "heading": -penalty_heading * self.dt,
            "orientation": -penalty_orientation * self.dt,
            "slew": -penalty_slew * self.dt,
            "ik_smooth": -penalty_ik_smooth * self.dt,
            "forward_vel": local_linvel[0],
            "up_z": up_vec[2],
            "fallen": fallen.astype(jp.float32),
            "cmd_vx": target_vx * self.dt,               # episode sum / duration = mean command
            "vel_err": jp.abs(speed_x - target_vx) * self.dt,
            "yaw_rate_cmd": jp.abs(cmd_cur[1]) * self.dt,
            "yaw_err": jp.abs(yaw_err) * self.dt,
        })
        return state.replace(pipeline_state=sim_state, obs=obs, reward=reward, done=done,
                             info=new_info, metrics=new_metrics)

    def _fw_actuator_step(self, pos, vel, target):
        """One control step of the firmware's load-free actuator model (policy_core.h SimActuator,
        firmware_model.SimActuator): Euler, damping implicit, friction cannot reverse motion."""
        inertia = self._fw_inertia

        def frame(carry, _):
            q, v = carry
            force = jp.clip(self._fw_kp * (target - q), -self._fw_force, self._fw_force)
            v = v + self._fw_dt * force / inertia
            dv_fric = self._fw_dt * self._fw_fric / inertia
            v = jp.where(v > dv_fric, v - dv_fric, jp.where(v < -dv_fric, v + dv_fric, 0.0))
            v = v / (1.0 + self._fw_dt * self._fw_damping / inertia)
            return (q + self._fw_dt * v, v), None
        (pos, vel), _ = jax.lax.scan(frame, (pos, vel), None, length=self._fw_nframes)
        return pos, vel

    @staticmethod
    def _leg_phases(ik_info):
        """sin (4), cos (4) of every leg's own phase."""
        q = 2.0 * jp.pi * (ik_info["ik_phase"] + ik_gait_gen.gait_offsets(ik_info["ik_dir"], ik_info["ik_params"][8]) + ik_info["ik_dphi"])
        return jp.concatenate([jp.sin(q), jp.cos(q)])

    def _ik_last(self, ik_info):
        """Obs slot after the joint velocities: applied gait parameters (normalised, 9), gait
        phase (sin, cos), applied phase shifts / ik_phase_shift (4)."""
        ph = 2.0 * jp.pi * ik_info["ik_phase"]
        if self._paw_mode:                 # the applied corrections instead of the gait parameters
            corr = [ik_info["paw_x"] / self._step_range, ik_info["paw_up"] / self._paw_range]
        else:
            corr = [ik_gait_gen.params_to_norm(ik_info["ik_params"])]
        return jp.concatenate([*corr, jp.array([jp.sin(ph), jp.cos(ph)]),
                               self._leg_phases(ik_info) if self._clocks else ik_info["ik_dphi"] / self._ik_dphi,
                               *([ik_gait_gen.rhythm_obs(ik_info["ik_params"])] if self._rhythm else []),
                               *([ik_gait_gen.air_obs(ik_info["ik_params"])] if self._air else []),
                               *([ik_info["paw_pos"] / self._paw_range] if self._loop else [])])

    def _get_obs(self, sim_state, joint_angs_norm, last_action, air_time=None, prev_paw_pos=None,
                 swing_ema=None, t_since=None, joint_amp=None, contact=None, joint_mean=None, cmd=None,
                 psi_ref=None, joint_vel=None, drop=None, lift=None, cog=None, ground=None, real=None) -> Dict[str, jp.ndarray]:
        """Policy observation (39; 40 with the body height, 41 with the higher steps too) and privileged critic
        observation (+ 43; + 2 more with a random centre of gravity: offset / range)."""
        if air_time is None:
            air_time = jp.zeros(4)
        if prev_paw_pos is None:
            prev_paw_pos = sim_state.site_xpos[self._paw_site_ids]

        body_quat = sim_state.xquat[self._body_id]
        body_angvel = sim_state.cvel[self._body_id, :3]
        body_angvel_scaled = jp.clip(body_angvel[:2] * ANG_FACTOR, -1.0, 1.0)
        if self._curv_on:
            # orientation and roll/pitch rates relative to the heading reference (firmware: yawRef
            # advanced by omega * dt every control step)
            psi = jp.array(0.0) if psi_ref is None else psi_ref
            body_quat = _quat_multiply(yaw_quat(-psi), body_quat)
            body_angvel_scaled = jp.clip(rotate_xy(body_angvel, psi) * ANG_FACTOR, -1.0, 1.0)
        if joint_vel is None:
            joint_vel = sim_state.qd[self._joint_qvel_ids]
        joint_vel_norm = jp.clip(joint_vel / JOINT_VEL_MAX, -1.0, 1.0)

        yaw_obs = cmd[1] / self._yaw_obs_scale if self._curv_on else cmd[1]
        policy_obs = jp.concatenate([body_quat, body_angvel_scaled, joint_angs_norm, joint_vel_norm, last_action,
                                     *([drop[None] / self._drop_max] if self._drop_on else []),
                                     *([lift[None] / self._lift_max] if self._lift_on else []),
                                     jp.array([cmd[0] / self._cmd_obs_scale, yaw_obs])])

        true_obs = policy_obs                                         # the critic gets the exact values
        if real is not None:
            k_t, k_g = jax.random.split(real["key"])
            err = real["tilt"] + self._sensor_err[1] * jax.random.normal(k_t, (2,))
            measured = _quat_multiply(body_quat, jp.array([1.0, err[0] / 2.0, err[1] / 2.0, 0.0]))
            rates = jp.clip(body_angvel_scaled + ANG_FACTOR * self._sensor_err[2] * jax.random.normal(k_g, (2,)), -1.0, 1.0)
            policy_obs = policy_obs.at[:6].set(jp.concatenate([measured / jp.linalg.norm(measured), rates]))

        body_linvel = sim_state.cvel[self._body_id, 3:6]
        paw_z = sim_state.site_xpos[self._paw_site_ids, 2]
        if ground is not None:
            paw_z = self._terrain.paw_height(ground, sim_state.site_xpos[self._paw_site_ids])
        paw_contacts = (paw_z < _CONTACT_HEIGHT_THRESHOLD).astype(jp.float32) if contact is None else contact
        curr_paw_pos = sim_state.site_xpos[self._paw_site_ids]
        paw_vel = (curr_paw_pos - prev_paw_pos) / self._dt
        paw_vel_xz = jp.concatenate([paw_vel[:, 0:1], paw_vel[:, 2:3]], axis=-1).flatten()
        privileged_obs = jp.concatenate([
            true_obs,
            jp.clip(body_linvel / BODY_LINVEL_MAX, -1.0, 1.0),       # 3
            paw_contacts,                                             # 4
            jp.clip(paw_vel_xz / PAW_VEL_MAX, -1.0, 1.0),             # 8
            jp.clip(air_time / AIR_TIME_MAX, -1.0, 1.0),              # 4
            swing_ema,                                                # 4
            jp.clip(t_since / T_SINCE_NORM, 0.0, 1.0),                # 4
            jp.clip(joint_amp, 0.0, 1.0),                             # 8
            jp.clip(joint_mean, -1.0, 1.0),                           # 8
            *([cog / jp.asarray(np.where(self._cog_rand > 0, self._cog_rand, 1.0), jp.float32)]
              if self._cog_on else []),                               # 2 (critic knows the centre of gravity)
            *([jp.clip(paw_z / 0.02, -1.0, 1.0), self._terrain.normal(ground, sim_state.xpos[self._body_id, :2])[:2] * 5.0,
               ground["rough"][None]] if ground is not None else []),  # 7 (critic knows the ground)
            *([self._ground_ahead(sim_state, ground)] if ground is not None and len(self._ahead) else []),   # 4 per point
            *([ground["grip"][None]] if ground is not None and self._terrain.grip else []),   # 1
            *([(real["strength"][None] - 1.0) / self._strength_rand] if self._strength_rand > 0.0 else []),   # 1
        ])
        return {"state": policy_obs, "privileged_state": privileged_obs}

    def _too_low(self, sim_state, ground, direction):
        """Per paw: how far it is below the highest ground up to 3 cm ahead of it in the walking direction (0 on the spot: below
        it only), 0 .. 1 = 1 cm or more. Measured from the smooth ground, so that a slope does not count."""
        paws = sim_state.site_xpos[self._paw_site_ids]
        x = sim_state.xmat[self._body_id].reshape(3, 3)[:2, 0]
        x = x / jp.maximum(jp.linalg.norm(x), 1e-6)
        points = paws[:, None, :2] + direction * jp.array([0.0, 0.015, 0.03])[None, :, None] * x
        rough = jax.vmap(jax.vmap(lambda p: self._terrain.paw(ground, p) - self._terrain.smooth(ground, p)))(points)
        above = jp.maximum(self._terrain.paw_height(ground, paws) - PAW_R, 0.0)        # of the ground right below; not for a paw pressed into it
        return jp.clip((jp.max(rough, axis=1) - rough[:, 0] - above) / 0.01, 0.0, 1.0)

    def _ground_ahead(self, sim_state, ground):
        """How much higher the ground is at the points terrain.critic_ahead_cm in front of (< 0: behind) each paw than
        under the paw itself, along the body's heading, / 3 cm (4 paws x points)."""
        x = _quat_rotate(sim_state.xquat[self._body_id], jp.array([1.0, 0.0, 0.0]))[:2]
        x = x / jp.maximum(jp.linalg.norm(x), 1e-6)
        paws = sim_state.site_xpos[self._paw_site_ids][:, :2]
        points = paws[:, None] + jp.asarray(self._ahead, jp.float32)[None, :, None] * x
        height = jax.vmap(lambda p: self._terrain.paw(ground, p))
        return jp.clip((height(points.reshape(-1, 2)).reshape(4, -1) - height(paws)[:, None]) / 0.03, -1.0, 1.0).ravel()

    def paw_z(self, sim_state, info):
        """Height of the paw centres above the ground (4) [m]."""
        pos = sim_state.site_xpos[self._paw_site_ids]
        return pos[:, 2] if self._terrain is None else self._terrain.paw_height(info["ground"], pos)


def _find_body_id(sys, name: str) -> int:
    if hasattr(sys, "link_names"):
        return list(sys.link_names).index(name) + 1
    if hasattr(sys, "body_names"):
        return list(sys.body_names).index(name) + 1
    if hasattr(sys, "body"):
        return [b.name for b in sys.body].index(name) + 1
    raise ValueError(f"Unable to find body '{name}' in system")


def make_env(cfg, xml_path=None, **overrides):
    """The env of a run config (reward, command and model sections). overrides: env kwargs,
    e.g. cmd_schedule=[(0, 0.10, 0.0)] for a fixed command."""
    c, mdl = cfg["command"], cfg["model"]
    pose, rng = model_pose_range(cfg)
    kw = dict(cmd_vx_range=c["vx_range"], cmd_resample_s=c["resample_s"], cmd_obs_scale=c["obs_scale"],
              cmd_curv_max=c["curv_max"], cmd_p_straight=c["p_straight"], cmd_yaw_obs_scale=c["yaw_obs_scale"],
              cmd_vx_back_range=tuple(c["vx_back_range"] or ()), cmd_p_back=c["p_back"], cmd_curv_back=c["curv_back"],
              act_delay_steps=int(mdl["act_delay_steps"]), joint_vel_obs=mdl["joint_vel_obs"],
              default_pose_deg=pose, joint_range_deg=rng, ik_param_rate_s=mdl["ik_param_rate_s"],
              ik_phase_shift=float(mdl["ik_phase_shift"]), ik_phase_shift_rate_s=float(mdl["ik_phase_shift_rate_s"]),
              ik_swing_min=float(mdl.get("ik_swing_min", 0.2)), ik_lean=int(mdl.get("ik_lean", 0)),
              cmd_drop_max_cm=c.get("drop_max_cm", 0.0), cmd_p_drop_zero=c.get("p_drop_zero", 0.35),
              cmd_p_drop_full=c.get("p_drop_full", 0.2), cmd_drop_resample_s=c.get("drop_resample_s", (1.0, 4.0)),
              cmd_lift_max_cm=c.get("lift_max_cm", 0.0), cmd_p_lift_zero=c.get("p_lift_zero", 0.45),
              cmd_p_lift_full=c.get("p_lift_full", 0.2), cmd_lift_resample_s=c.get("lift_resample_s", (1.0, 4.0)),
              cmd_lift_vx_range=tuple(c.get("lift_vx_range") or ()), cmd_lift_backward=c.get("lift_backward", True),
              cmd_lift_slow_power=c.get("lift_slow_power", 1.0), cmd_p_lift_edges=c.get("p_lift_edges", 0.0),
              cmd_lift_from_cm=c.get("lift_from_cm", 0.0),
              cmd_yaw_max=c.get("yaw_max", 0.0), cmd_yaw_max_per_v=c.get("yaw_max_per_v", 3.5),
              cmd_yaw_lift_factor=c.get("yaw_lift_factor", 0.45), cmd_p_spin=c.get("p_spin", 0.0),
              cmd_spin_min=c.get("spin_min", 0.2), fac_yaw_track_rel=c.get("yaw_track_rel", 0.0),
              servo_error_deg=mdl.get("servo_error_deg", 0.0), cog_rand_mm=mdl.get("cog_rand_mm", (0.0, 0.0)),
              control_hz=mdl.get("control_hz", 50), act_delay_ms=mdl.get("act_delay_ms"), ik_mode=mdl.get("ik_mode", "params"),
              ik_rhythm=mdl.get("ik_rhythm", False),
              ik_average=mdl.get("ik_average", False), ik_lag=mdl.get("ik_lag", 0.25), ik_lag_gain=mdl.get("ik_lag_gain", 1.0),
              ik_paw_range_cm=mdl.get("ik_paw_range_cm", 2.0), ik_paw_rate_s=mdl.get("ik_paw_rate_s", 0.15),
              ik_march=mdl.get("ik_march", False), ik_loop=mdl.get("ik_loop", False), ik_leg_clocks=mdl.get("ik_leg_clocks", 0.0), ik_air_time=mdl.get("ik_air_time", False), ik_loop_rate_s=mdl.get("ik_loop_rate_s", 0.5), ik_step_range_cm=mdl.get("ik_step_range_cm", 0.0),
              ik_swing_h_cm=mdl.get("ik_swing_h_cm", (1.5, 2.0)),
              ik_level=mdl.get("ik_level", False), servo_strength_rand=mdl.get("servo_strength_rand", 0.0),
              tilt_bias_deg=mdl.get("tilt_bias_deg", 0.0), tilt_noise_deg=mdl.get("tilt_noise_deg", 0.0),
              gyro_noise=mdl.get("gyro_noise", 0.0),
              terrain=cfg.get("terrain"))
    kw.update(overrides)
    return BittleEnv(xml_path=xml_path, **kw, **cfg["reward"])
