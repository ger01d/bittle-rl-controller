"""Plain-MuJoCo helpers for the robot model (no JAX): build the run's MJCF from the config,
masses, stance, contacts, servo step response, joint inertia (export and tests)."""
import math
import os

import mujoco
import numpy as np

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model")
MODEL_XML = os.path.join(MODEL_DIR, "bittle.xml")

# Joint qpos order of the model == env joint order:
# [LF_shoulder, LF_elbow, RF_shoulder, RF_elbow, LB_hip, LB_knee, RB_hip, RB_knee]
JOINT_NAMES = [
    "joint_left_upper_arm", "joint_left_lower_arm",
    "joint_right_upper_arm", "joint_right_lower_arm",
    "joint_left_upper_leg", "joint_left_lower_leg",
    "joint_right_upper_leg", "joint_right_lower_leg",
]
# env.py default stance (degrees), same order
STAND_POSE_DEG = [51.0, -5.0, 51.0, -5.0, 72.0, 3.0, 72.0, 3.0]
STAND_POSE = dict(zip(JOINT_NAMES, np.deg2rad(STAND_POSE_DEG)))
# Passive sideways hinges of the soft upper legs (build_model_xml), axis front-to-back through the
# shoulder / hip, before the servo joint; same leg order as JOINT_NAMES
LEGS = ("LF", "RF", "LB", "RB")
FLEX_NAMES = [f"flex_{leg}" for leg in LEGS]
PLAY_NAMES = [f"play_{leg}" for leg in LEGS]
KNEE_NAMES = [f"knee_{leg}" for leg in LEGS]      # the same at the knee, axis across the shin, after the servo joint
PAW_GEOMS = ["paw_LF", "paw_RF", "paw_LB", "paw_RB"]
# Left/right body pairs that must mirror each other through the x-z plane
MIRROR_PAIRS = [("left_upper_arm", "right_upper_arm"), ("lowleg1", "lowleg2"),
                ("left_upper_leg", "right_upper_leg"), ("lowleg3", "lowleg4")]


SERVO_G = 14.0                                   # one P1S servo [g] (4 shoulder servos sit in the main body)
LEGS_G = 4 * (5.0 + 17.5)                        # the four legs [g] as in bittle.xml
# Values written in model/bittle.xml (= config.DEFAULTS["model"])
_MODEL_DEFAULTS = {"kp": 0.661, "forcerange": 0.3, "damping": 0.01719, "armature": 0.00005, "frictionloss": 0.02,
                   "battery_pos": [0.0056, -0.0056, -0.015], "paw_friction": 0.58, "floor_friction": 0.58,
                   "body_mass_g": 101.0, "battery_mass_g": 58.0, "cog_offset_mm": [0.0, 0.0], "timestep": 0.004}
_SOLVER_DEFAULTS = {"friction_cone": "pyramidal", "solver_steps": 4, "solver_ls_steps": 8, "impratio": 1.0, "contacts": "all"}


def build_model_xml(model_cfg=None, xml_path=MODEL_XML, terrain=False, walls=False):
    """MJCF text of the robot model for a config's `model` section.

    Defaults (config.DEFAULTS["model"]) return the file unchanged. Otherwise the joint default
    (damping / armature / frictionloss), the position-actuator default (kp / forcerange), the paw
    friction and the battery body position are rewritten; every pattern must match exactly once.
    leg_flex_stiffness / leg_play_deg > 0 add the passive sideways hinges of the soft upper legs.
    floor_friction is written to the floor and to every robot geom except the paws (MuJoCo takes the
    higher value of two touching geoms). body_mass_g sets the main body's box (body_mass_g - 4 shoulder servos),
    battery_mass_g the battery; cog_offset_mm [front-back, sideways (+ = left)] moves the battery so that the
    whole robot's centre of gravity moves by that much. No explicit inertial: brax merges the battery body into
    the main body (brax.io.mjcf._fuse_bodies), and an explicit inertial would make MuJoCo drop its mass.
    terrain: one plane per paw (ground_LF ..), touched by that paw only; "floor" carries the rest. The env moves them
    (terrain.py); without the env they are one flat floor. walls: a second plane per paw (wall_LF ..) for edges and walls.
    """
    import re
    with open(xml_path) as f:
        text = f.read()
    mc = dict(_MODEL_DEFAULTS)
    mc.update({k: v for k, v in (model_cfg or {}).items() if k in _MODEL_DEFAULTS})
    sv = {k: (model_cfg or {}).get(k, v) for k, v in _SOLVER_DEFAULTS.items()}
    if sv["friction_cone"] not in ("pyramidal", "elliptic") or sv["contacts"] not in ("all", "legs"):
        raise ValueError(f"model.friction_cone / model.contacts: {sv['friction_cone']!r}, {sv['contacts']!r}")
    flex, knee = _flex_joints(model_cfg or {}), _knee_joint(model_cfg or {})
    if all(np.allclose(mc[k], _MODEL_DEFAULTS[k]) for k in _MODEL_DEFAULTS) and not flex and not knee and not terrain \
            and sv == _SOLVER_DEFAULTS:
        return text

    def sub(pattern, repl):
        nonlocal text
        new, n = re.subn(pattern, repl, text)
        if n != 1:
            raise ValueError(f"model pattern matched {n} times: {pattern}")
        text = new
    g = lambda v: repr(float(v))  # noqa: E731
    sub(r'<joint damping="[^"]*" armature="[^"]*" frictionloss="[^"]*"',
        f'<joint damping="{g(mc["damping"])}" armature="{g(mc["armature"])}" frictionloss="{g(mc["frictionloss"])}"')
    sub(r'<position kp="[^"]*" forcerange="[^"]*"/>',
        f'<position kp="{g(mc["kp"])}" forcerange="{g(-mc["forcerange"])} {g(mc["forcerange"])}"/>')
    sub(r'mass="0.0005" material="black" friction="[^" ]* ', f'mass="0.0005" material="black" friction="{g(mc["paw_friction"])} ')
    fl = f'friction="{g(mc["floor_friction"])} 0.005 0.0001"'      # MuJoCo's default torsional / rolling values
    sub(r'<geom contype="2" conaffinity="1" friction="[^"]*" ', f'<geom contype="2" conaffinity="1" {fl} ')
    sub(r'<geom name="floor" friction="[^"]*" ', f'<geom name="floor" {fl} ')
    if float(mc["timestep"]) != _MODEL_DEFAULTS["timestep"]:
        sub(r'<option timestep="[^"]*"', f'<option timestep="{g(mc["timestep"])}"')
    if sv != _SOLVER_DEFAULTS:
        sub(r'(<option timestep="[^"]*") iterations="4" ls_iterations="8"/>',
            lambda m: f'{m[1]} iterations="{int(sv["solver_steps"])}" ls_iterations="{int(sv["solver_ls_steps"])}" '
                      f'cone="{sv["friction_cone"]}" impratio="{g(sv["impratio"])}"/>')
    if terrain:
        planes = ""
        for k, leg in enumerate(LEGS):
            planes += (f'    <geom name="ground_{leg}" {fl} size="0 0 0.05" type="plane" rgba="0 0 0 0" '
                       f'contype="{4 << k}" conaffinity="0"/>\n')
            if walls:      # out of reach (5 m below) until the env moves it
                planes += (f'    <geom name="wall_{leg}" {fl} pos="0 0 -5" size="0 0 0.05" type="plane" rgba="0 0 0 0" '
                           f'contype="{4 << k}" conaffinity="0"/>\n')
            sub(f'<geom class="paw" name="paw_{leg}"/>', f'<geom class="paw" name="paw_{leg}" contype="0" conaffinity="{4 << k}"/>')
        sub(r'(    <geom name="floor" [^>]*/>\n)', lambda m: m[1] + planes)
    sub(r'name="battery_box" type="box" size="0.045 0.02 0.0075" mass="[^"]*"',
        f'name="battery_box" type="box" size="0.045 0.02 0.0075" mass="{g(mc["battery_mass_g"] * 0.001)}"')
    box_g = float(mc["body_mass_g"]) - 4 * SERVO_G
    if box_g <= 0 or len(mc["cog_offset_mm"]) != 2:
        raise ValueError("body_mass_g must be more than the 4 shoulder servos and cog_offset_mm two values")
    sub(r'name="body_box" type="box" size="0.0525 0.04 0.01" mass="[^"]*"',
        f'name="body_box" type="box" size="0.0525 0.04 0.01" mass="{g(box_g * 0.001)}"')
    total_g = float(mc["body_mass_g"]) + float(mc["battery_mass_g"]) + LEGS_G
    bpos = np.array(mc["battery_pos"], float)
    bpos[:2] += np.array(mc["cog_offset_mm"], float) * 0.001 * total_g / float(mc["battery_mass_g"])
    x, y, z = (g(v) for v in bpos)
    sub(r'<body name="battery" pos="[^"]*">', f'<body name="battery" pos="{x} {y} {z}">')
    for leg, servo in zip(LEGS, JOINT_NAMES[::2]):
        servo_joint = f'<joint class="servo_upper_joint" name="{servo}"/>'
        if flex:      # sideways hinge before the servo (fixed to the body)
            sub(re.escape(servo_joint), flex.replace("LEG", leg) + servo_joint)
    for leg, servo in zip(LEGS, JOINT_NAMES[1::2]):
        if knee:
            servo_joint = f'<joint class="servo_lower_joint" name="{servo}"/>'
            sub(re.escape(servo_joint), servo_joint + knee.replace("LEG", leg))
    if sv["contacts"] == "legs":
        off = 'contype="0" conaffinity="0"'
        sub(r'<geom name="body_box" ', f'<geom name="body_box" {off} ')
        sub(r'<geom name="battery_box" ', f'<geom name="battery_box" {off} ')
        sub(r'(<default class="upper_leg">\s*<geom )', lambda m: m[1] + off + " ")
    if "<inertial" in text:
        raise ValueError("bittle.xml must not hold an explicit inertial (brax would drop the battery's mass)")
    return text


def _flex_joints(model_cfg):
    """MJCF of the passive hinges of one leg (name suffix LEG), '' = rigid legs."""
    k, c = float(model_cfg.get("leg_flex_stiffness", 0.0)), float(model_cfg.get("leg_flex_damping", 0.003))
    play = float(model_cfg.get("leg_play_deg", 0.0))
    if k < 0 or play < 0:
        raise ValueError("leg_flex_stiffness and leg_play_deg must be >= 0")
    common = 'type="hinge" axis="1 0 0" pos="0 0 0.0225" armature="0.00002" frictionloss="0"'
    out = ""
    if k > 0:
        out += f'<joint name="flex_LEG" {common} stiffness="{k!r}" damping="{c!r}"/>'
    if play > 0:       # free between the stops
        out += (f'<joint name="play_LEG" {common} stiffness="0" damping="0.0005" range="{-play!r} {play!r}" '
                f'solreflimit="0.008 1"/>')
    return out


def _knee_joint(model_cfg):
    """MJCF of the passive sideways hinge at the knee (name suffix LEG), '' = rigid."""
    k, c = float(model_cfg.get("knee_flex_stiffness", 0.0)), float(model_cfg.get("knee_flex_damping", 0.001))
    if k < 0:
        raise ValueError("knee_flex_stiffness must be >= 0")
    return (f'<joint name="knee_LEG" type="hinge" axis="0 0 1" pos="-0.025 0 0" armature="0.00002" frictionloss="0" '
            f'stiffness="{k!r}" damping="{c!r}"/>') if k > 0 else ""


def whole_robot_shift(m, body_id, offset):
    """Shift [m] of the main body's centre of mass that moves the whole robot's by `offset` [m]."""
    return offset * float(m.body_subtreemass[body_id] / m.body_mass[body_id])


def load(xml_path=MODEL_XML):
    m = mujoco.MjModel.from_xml_path(xml_path)
    return m, mujoco.MjData(m)


def set_pose(m, d, pose=STAND_POSE):
    """Write joint angles into qpos and the same targets into ctrl (via actuator->joint map)."""
    for name, val in pose.items():
        d.qpos[m.jnt_qposadr[m.joint(name).id]] = val
    for a in range(m.nu):
        d.ctrl[a] = pose[m.joint(m.actuator_trnid[a, 0]).name]


def body_masses(m):
    return {m.body(b).name: float(m.body_mass[b]) for b in range(1, m.nbody)}


def robot_inertia(m, d):
    """Total mass, CoM and inertia tensor about the CoM (world frame) at the current pose."""
    mujoco.mj_forward(m, d)
    mass = m.body_mass[1:].sum()
    com = (m.body_mass[1:, None] * d.xipos[1:]).sum(0) / mass
    inertia = np.zeros((3, 3))
    for b in range(1, m.nbody):
        rot = d.ximat[b].reshape(3, 3)
        r = d.xipos[b] - com
        inertia += rot @ np.diag(m.body_inertia[b]) @ rot.T
        inertia += m.body_mass[b] * (r @ r * np.eye(3) - np.outer(r, r))
    return float(mass), com, inertia


def stance(m, d, seconds=3.0, pose=STAND_POSE):
    """Start at the stand pose on the floor (model's initial height) and let it settle."""
    mujoco.mj_resetData(m, d)
    set_pose(m, d, pose)
    for _ in range(int(seconds / m.opt.timestep)):
        mujoco.mj_step(m, d)
    floor = m.geom("floor").id
    touching = {}
    for c in d.contact[: d.ncon]:
        other = c.geom2 if c.geom1 == floor else c.geom1 if c.geom2 == floor else None
        name = None
        if other is None:  # self-collision
            name = f"self:{m.geom(c.geom1).name or c.geom1}/{m.geom(c.geom2).name or c.geom2}"
            touching[name] = min(touching.get(name, 1.0), c.dist)
            continue
        name = m.geom(other).name or f"geom{other}({m.body(m.geom_bodyid[other]).name})"
        touching[name] = min(touching.get(name, 1.0), c.dist)
    quat = d.qpos[3:7]
    up_z = 1.0 - 2.0 * (quat[1] ** 2 + quat[2] ** 2)
    paw_bottom = {}
    for name in PAW_GEOMS:
        g = m.geom(name).id
        # lowest point of the paw surface: centre z minus the geom's extent along world z
        r, half = m.geom_size[g][0], m.geom_size[g][1]
        axis_z = d.geom_xmat[g].reshape(3, 3)[2, 2]
        paw_bottom[name] = float(d.geom_xpos[g][2] - r - abs(axis_z) * half)
    return {
        "base_z": float(d.qpos[2]),
        "up_z": float(up_z),
        "base_xy_drift": float(np.linalg.norm(d.qpos[:2])),
        "contacts": touching,           # geom name -> min contact distance [m]
        "paw_bottom_z": paw_bottom,     # >0 means the paw floats above the floor
    }


def step_response(m, d, joint, amplitude_deg, pose=STAND_POSE, duration=0.6, control_dt=0.02):
    """Step one joint with the body held fixed in the air; returns t63, t90 and peak speed."""
    jid = m.joint(joint).id
    qa, va = m.jnt_qposadr[jid], m.jnt_dofadr[jid]
    act = [a for a in range(m.nu) if m.actuator_trnid[a, 0] == jid][0]
    mujoco.mj_resetData(m, d)
    set_pose(m, d, pose)
    d.qpos[2] = 0.3
    hold = d.qpos[:7].copy()

    def advance():
        mujoco.mj_step(m, d)
        d.qpos[:7] = hold
        d.qvel[:6] = 0.0

    for _ in range(int(0.5 / m.opt.timestep)):
        advance()
    start = d.qpos[qa]
    target = start - math.radians(amplitude_deg)
    d.ctrl[act] = target
    t, traj, vmax = 0.0, [], 0.0
    while t < duration:
        advance()
        t += m.opt.timestep
        traj.append((t, d.qpos[qa]))
        vmax = max(vmax, abs(d.qvel[va]))
    traj = np.array(traj)
    frac = (start - traj[:, 1]) / (start - target)

    def first(level):
        hit = np.nonzero(frac >= level)[0]
        return float(traj[hit[0], 0]) if len(hit) else float("nan")

    return {"t63_ms": first(0.63) * 1000, "t90_ms": first(0.9) * 1000,
            "peak_deg_s": math.degrees(vmax), "overshoot_pct": float((frac.max() - 1) * 100)}


def joint_inertia(m, d, pose=STAND_POSE):
    """Diagonal of the mass matrix per joint: link inertia seen by the joint and armature."""
    mujoco.mj_resetData(m, d)
    set_pose(m, d, pose)
    mujoco.mj_forward(m, d)
    full = np.zeros((m.nv, m.nv))
    mujoco.mj_fullM(m, full, d.qM) if hasattr(d, "qM") else mujoco.mj_fullM(m, d, full)
    out = {}
    for name in JOINT_NAMES:
        v = m.jnt_dofadr[m.joint(name).id]
        arm = float(m.dof_armature[v])
        out[name] = {"link": float(full[v, v] - arm), "armature": arm}
    return out
