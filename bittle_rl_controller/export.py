"""Export a trained run for the on-robot firmware.

    python -m bittle_rl_controller.export --run runs/my_walk [--ckpt N]
        [--header firmware/bittle_rl_dualshock/policy_weights.h] [--cmd-vx-back-max 0.10]
        [--cmd-vx-low FWD BACK] [--cmd-vx-lift FWD BACK]
        [--cmd-vx-min-lift FWD] [--no-lift-backward] [--shoulder-max DEG]

Writes
    <run>/export/policy.bin   binary for the upload to the developer firmware (`U` command, LittleFS)
    <run>/export/policy.npz   the network weights
    <run>/export/export.json  constants + checks report
    --header                  compiled-in policy (default: the DualShock firmware's policy_weights.h)

Header and bin are produced from the same `PolicyPack`, so they cannot drift apart. Every
constant the firmware needs comes from the trained run (env.py constants + snapshot MJCF);
nothing policy-specific is hardcoded in the firmware any more.

policy.bin layout (little endian), version 2 (v2 added joint_min/max_deg). Version 3 (model.ik_mode "paws"): the same, but
W[j*in+i] (the weights of one neuron next to each other, faster) and a last layer with only the act outputs:
    char[4] magic "BRLP" | u16 version | u16 obs | u16 act | u16 n_layers
    u32 layer_in[n_layers] | u32 layer_out[n_layers]
    f32 default_angles_deg[8] | f32 joint_range_deg[8]
    f32 joint_min_deg[8] | f32 joint_max_deg[8] | f32 bound_ang_deg | f32 ang_factor
    f32 joint_vel_max | f32 sim_kp | f32 sim_forcerange | f32 sim_damping
    f32 sim_frictionloss | f32 sim_dt | u32 sim_nframes | f32 sim_inertia[8]
    char[32] policy_name (NUL padded) | u32 n_test
    per layer: f32 W[in*out] (W[i*out+j]) | f32 b[out]
    f32 test_obs[n_test*obs] | f32 test_act[n_test*act]
    u32 crc32 of everything before it (zlib.crc32)
"""
import argparse
import dataclasses
import json
import os
import struct
import zlib
from typing import List, Tuple

import numpy as np

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(PKG_DIR)
DEFAULT_HEADER = os.path.join(ROOT, "firmware", "bittle_rl_dualshock", "policy_weights.h")
MAGIC, VERSION, VERSION_PAWS = b"BRLP", 2, 3
NAME_LEN = 32
FIRMWARE_BLOB_MAX = 0x20000    # POLICY_SLOT_BYTES in firmware/*/policy_store.h
TEST_STEPS = (0, 50, 125, 249)
FIRMWARE_OBS_SIZES = (39, 40, 41, 44)  # 44: model.ik_leg_clocks, 40: with the body height (command.drop_max_cm > 0), 41: + higher steps (lift_max_cm); + model.ik_lean


@dataclasses.dataclass
class PolicyPack:
    name: str
    layers: List[Tuple[np.ndarray, np.ndarray]]   # (W[in, out], b[out]) float32
    cfg: dict                                      # firmware constants, see firmware_model
    test_obs: np.ndarray                           # (n, obs)
    test_act: np.ndarray                           # (n, act)
    ik: dict = None                                # IK gait layer settings (rate limits, command ranges)

    @property
    def obs_size(self):
        return self.layers[0][0].shape[0]

    @property
    def act_size(self):
        return self.layers[-1][0].shape[1] // 2

    @property
    def version(self):
        return VERSION_PAWS if (self.ik or {}).get("paws") else VERSION

    def stored_layers(self):
        """[(in, out, weights in the order of the firmware, bias)]; version 3 without the unused half of the last layer."""
        out = []
        for k, (w, b) in enumerate(self.layers):
            if self.version == VERSION_PAWS:
                n = self.act_size if k == len(self.layers) - 1 else w.shape[1]
                w, b = w[:, :n], b[:n]
            out.append((*w.shape, w.T if self.version == VERSION_PAWS else w, b))
        return out


# --------------------------------------------------------------------------- gather
def firmware_constants(xml_path, default_pose_deg, joint_range_deg, period=0.02):
    """Constants of the firmware observation/actuator model, from env.py, the run's MJCF and the
    run's default pose / joint range."""
    from . import physics
    from .env import ANG_FACTOR, BOUND_ANG_DEG, JOINT_MAX_DEG, JOINT_MIN_DEG, JOINT_VEL_MAX, check_pose_range

    pose_deg, range_deg = check_pose_range(default_pose_deg, joint_range_deg)

    m, d = physics.load(xml_path)
    kp = {float(m.actuator_gainprm[a, 0]) for a in range(m.nu)}
    force = {float(m.actuator_forcerange[a, 1]) for a in range(m.nu)}
    hinge = [m.jnt_dofadr[m.joint(n).id] for n in physics.JOINT_NAMES]
    damping = {float(m.dof_damping[v]) for v in hinge}
    fric = {float(m.dof_frictionloss[v]) for v in hinge}
    kv = {float(-m.actuator_biasprm[a, 2]) for a in range(m.nu)}
    for label, vals in (("kp", kp), ("forcerange", force), ("damping", damping), ("frictionloss", fric)):
        if len(vals) != 1:
            raise ValueError(f"firmware assumes one {label} for all joints, MJCF has {sorted(vals)}")
    if kv != {0.0}:
        raise ValueError(f"firmware SimActuator has no actuator kv, MJCF has {sorted(kv)}")
    inertia = physics.joint_inertia(m, d, pose=dict(zip(physics.JOINT_NAMES, np.deg2rad(pose_deg))))
    return {
        "default_angles_deg": np.array(pose_deg, dtype=float),
        "joint_range_deg": np.array(range_deg, dtype=float),
        "joint_min_deg": np.array(JOINT_MIN_DEG, dtype=float),
        "joint_max_deg": np.array(JOINT_MAX_DEG, dtype=float),
        "bound_ang_deg": float(BOUND_ANG_DEG),
        "ang_factor": float(ANG_FACTOR),
        "joint_vel_max": float(JOINT_VEL_MAX),
        "sim_kp": kp.pop(),
        "sim_forcerange": force.pop(),
        "sim_damping": damping.pop(),
        "sim_frictionloss": fric.pop(),
        "sim_dt": float(m.opt.timestep),
        "sim_nframes": int(round(period / m.opt.timestep)),
        "sim_inertia": np.array([inertia[n]["link"] + inertia[n]["armature"] for n in physics.JOINT_NAMES]),
    }


def build_pack(run_dir, ckpt=None):
    from brax.io import model as brax_model

    from . import evaluate
    from . import firmware_model as fm
    from .env import model_pose_range

    cfg, params_path, xml = evaluate.load_run(run_dir, ckpt)
    if cfg["ppo"].get("normalize_observations"):
        raise ValueError("run used observation normalisation; the firmware does not implement it")
    if cfg["network"]["activation"] != "leaky_relu":
        raise ValueError(f"firmware implements leaky_relu only, run used {cfg['network']['activation']}")
    c, mdl = cfg["command"], cfg["model"]
    paws = mdl.get("ik_mode", "params") == "paws"
    if float(mdl.get("control_hz", 50)) != 50 or mdl.get("ik_level"):
        raise ValueError(f"the firmware can't run control_hz {mdl.get('control_hz')} / ik_level {mdl.get('ik_level')} yet")
    if mdl.get("ik_march") or mdl.get("ik_loop") or mdl.get("ik_air_time") or (mdl.get("ik_leg_clocks") and mdl.get("ik_rhythm")) or float(mdl.get("ik_step_range_cm", 0.0)) not in (0.0, float(mdl.get("ik_paw_range_cm", 2.0))):
        raise ValueError("the firmware can't run model.ik_march / ik_loop / ik_air_time / ik_step_range_cm yet, nor ik_leg_clocks with ik_rhythm")
    if paws and not (float(c.get("drop_max_cm", 0.0)) > 0 and float(c.get("lift_max_cm", 0.0)) > 0):
        raise ValueError("model.ik_mode paws: the firmware needs command.drop_max_cm and command.lift_max_cm > 0")
    if abs(float(c["obs_scale"]) - fm.CMD_OBS_SCALE) > 1e-9:
        raise ValueError(f"command.obs_scale {c['obs_scale']} != firmware CMD_OBS_SCALE {fm.CMD_OBS_SCALE}")
    if abs(float(c["yaw_obs_scale"]) - fm.YAW_OBS_SCALE) > 1e-9:
        raise ValueError(f"command.yaw_obs_scale {c['yaw_obs_scale']} != firmware YAW_OBS_SCALE {fm.YAW_OBS_SCALE}")
    if float(c["curv_max"]) > fm.CMD_CURV_MAX + 1e-9:
        print(f"WARNING: trained curvature {c['curv_max']} > firmware clamp {fm.CMD_CURV_MAX}")

    policy = brax_model.load_params(params_path)[1]["params"]
    names = sorted((n for n in policy if n.startswith("hidden_")), key=lambda k: int(k.split("_")[1]))
    layers = [(np.asarray(policy[n]["kernel"], np.float32), np.asarray(policy[n]["bias"], np.float32))
              for n in names]
    if not cfg["network"].get("state_dependent_std", True):
        # The policy has only the action outputs. The firmware expects brax's layout, twice as many with the second
        # half unused: fill it with zeros.
        w, b = layers[-1]
        layers[-1] = (np.concatenate([w, np.zeros_like(w)], axis=1), np.concatenate([b, np.zeros_like(b)]))
    for (w0, _), (w1, _) in zip(layers, layers[1:]):
        assert w0.shape[1] == w1.shape[0], "layer sizes do not chain"

    # Test vectors for the on-device self-test: the first steps plus the middle of every segment
    prog = evaluate.PROGRAM_DEFAULT
    drop_max = float(c.get("drop_max_cm", 0.0))
    n_seg = len(prog[1:]) // 2
    drops = [(0.0, 1.0, 0.5)[i % 3] * drop_max for i in range(n_seg)] if drop_max > 0 else None
    lift_max = float(c.get("lift_max_cm", 0.0))     # in the segments at normal height (0, 3, 6): 0, full, half
    lifts = [(0.0, 1.0, 0.5)[(i // 3) % 3] * (i % 3 == 0) * lift_max for i in range(n_seg)] if lift_max > 0 else None
    sched = evaluate.program_schedule(prog[0], *prog[1:], drops=drops, lifts=lifts)
    r = evaluate.rollout(cfg, params_path, xml, cmd_schedule=sched)
    mids = [int((e[0] + prog[0] / 2) / 0.02) for e in sched]
    idx = sorted({t for t in (*TEST_STEPS, *mids) if t < len(r["obs"])})
    ik = {"rate_s": float(mdl["ik_param_rate_s"]), "phase_shift": float(mdl["ik_phase_shift"]),
          "phase_shift_rate_s": float(mdl["ik_phase_shift_rate_s"]), "s_min": float(mdl.get("ik_swing_min", 0.2)),
          "lean": int(mdl.get("ik_lean", 0)),
          "cmd_vx_max": float(c["vx_range"][1]),
          # backward top speed [m/s, > 0]: -min(vx_back_range); 0.05 (the firmware default) if none
          "cmd_vx_back_max": float(-min(c["vx_back_range"] or [-0.05])), "drop_max_cm": drop_max, "lift_max_cm": lift_max}
    if c.get("yaw_max", 0.0) > 0:           # tight curves and turning on the spot
        ik["turn"] = {k: float(c[k]) for k in ("yaw_max", "yaw_max_per_v", "yaw_lift_factor", "spin_min")}
    if lift_max > 0:
        if c.get("lift_vx_range"):          # trained speed range at full lift = the stick range there
            ik["cmd_vx_min_lift"], ik["cmd_vx_lift"] = (float(v) for v in c["lift_vx_range"])
        ik["lift_backward"] = bool(c.get("lift_backward", True))
    if paws:
        ik["lag"] = [float(mdl.get("ik_lag", 0.25)), float(mdl.get("ik_lag_gain", 1.0))]
        ik["average"] = bool(mdl.get("ik_average", False))
        ik["rhythm"] = bool(mdl.get("ik_rhythm", False))
        ik["clocks"] = float(mdl.get("ik_leg_clocks", 0.0))
        ik["paws"] = {"range_cm": float(mdl["ik_paw_range_cm"]), "rate_s": float(mdl["ik_paw_rate_s"]),
                      "swing_h_cm": [float(v) for v in mdl["ik_swing_h_cm"]]}
    step = f"@{ckpt}" if ckpt else ""
    name = f"{cfg.get('run_name', os.path.basename(run_dir.rstrip('/')))}{step}"[:NAME_LEN - 1]
    pack = PolicyPack(name=name, layers=layers, cfg=firmware_constants(xml, *model_pose_range(cfg)),
                      test_obs=np.asarray(r["obs"][idx], np.float32),
                      test_act=np.asarray(r["act_raw"][idx], np.float32), ik=ik)
    return pack, r


# --------------------------------------------------------------------------- writers
def pack_bin(pack: PolicyPack) -> bytes:
    c = pack.cfg
    out = [MAGIC, struct.pack("<HHHH", pack.version, pack.obs_size, pack.act_size, len(pack.layers))]
    layers = pack.stored_layers()
    out.append(struct.pack(f"<{len(layers)}I", *[n for n, _, _, _ in layers]))
    out.append(struct.pack(f"<{len(layers)}I", *[n for _, n, _, _ in layers]))
    out.append(np.asarray(c["default_angles_deg"], "<f4").tobytes())
    out.append(np.asarray(c["joint_range_deg"], "<f4").tobytes())
    out.append(np.asarray(c["joint_min_deg"], "<f4").tobytes())
    out.append(np.asarray(c["joint_max_deg"], "<f4").tobytes())
    out.append(struct.pack("<8f", c["bound_ang_deg"], c["ang_factor"], c["joint_vel_max"], c["sim_kp"],
                           c["sim_forcerange"], c["sim_damping"], c["sim_frictionloss"], c["sim_dt"]))
    out.append(struct.pack("<I", c["sim_nframes"]))
    out.append(np.asarray(c["sim_inertia"], "<f4").tobytes())
    out.append(pack.name.encode()[:NAME_LEN - 1].ljust(NAME_LEN, b"\0"))
    out.append(struct.pack("<I", len(pack.test_obs)))
    for _, _, w, b in layers:
        out.append(np.ascontiguousarray(w, "<f4").tobytes())   # row-major [in][out] == W[i*out+j]; version 3 [out][in]
        out.append(np.asarray(b, "<f4").tobytes())
    out.append(np.asarray(pack.test_obs, "<f4").tobytes())
    out.append(np.asarray(pack.test_act, "<f4").tobytes())
    body = b"".join(out)
    return body + struct.pack("<I", zlib.crc32(body))


def _cf(v):
    """C float literal: 9 significant digits, always with '.' or exponent (51 -> 51.0f)."""
    t = f"{float(v):.9g}"
    if not any(ch in t for ch in ".en"):
        t += ".0"
    return t + "f"


def _c_array(ctype, name, values, per_line=8):
    vals = [_cf(v) if ctype == "float" else str(int(v)) for v in np.ravel(values)]
    lines = [", ".join(vals[i:i + per_line]) for i in range(0, len(vals), per_line)]
    return f"static const {ctype} {name}[{len(vals)}] = {{\n  " + ",\n  ".join(lines) + "\n};\n"


def write_header(pack: PolicyPack, path, source=""):
    c = pack.cfg
    layers = pack.stored_layers()
    n_params = sum(w.size + b.size for _, _, w, b in layers)
    arch = " -> ".join([str(pack.obs_size)] + [str(n) for _, n, _, _ in layers])
    parts = [
        "// AUTO-GENERATED by bittle_rl_controller/export.py -- do not edit.",
        f"// Policy: {pack.name}   ({source})",
        f"// Architecture: {arch} (leaky_relu 0.01; tanh on the first {pack.act_size} outputs)",
        f"// Params: {n_params:,} ({n_params * 4:,} bytes)",
        "#pragma once",
        "",
        f"#define POLICY_FORMAT_VERSION {pack.version}",
        f"#define POLICY_OBS_SIZE {pack.obs_size}",
        f"#define POLICY_ACT_SIZE {pack.act_size}",
        f"#define POLICY_NUM_LAYERS {len(pack.layers)}",
        f'#define POLICY_NAME "{pack.name}"',
        f"#define POLICY_N_TEST {len(pack.test_obs)}",
        "// IK gait layer (policy_core.h): " + ("12 outputs: every paw forward / up and its phase; the gait comes from the command"
                                                if pack.ik.get("paws") else
                                                "the 13 (+ lean) outputs steer the gait, which gives the joint targets"),
        "#define POLICY_IK 1",
        "#define IK_FEEDFORWARD 1",
        f"#define IK_PARAM_RATE_S {_cf(pack.ik['rate_s'])}",
        "#define IK_PHASE_SHIFT_ON 1",
        f"#define IK_PHASE_SHIFT {_cf(pack.ik['phase_shift'])}",
        f"#define IK_PHASE_SHIFT_RATE_S {_cf(pack.ik['phase_shift_rate_s'])}",
        "#define IK_GAIT_FAMILY 1   // swing fraction, rear lag (walk..trot), T 0.4..2.5 s",
        *([] if abs(pack.ik.get("s_min", 0.2) - 0.2) < 1e-9 else [
            f"#define IK_S_MIN {_cf(pack.ik['s_min'])}   // lowest swing fraction (trained model.ik_swing_min)"]),
        *([] if not pack.ik.get("paws") else [
            "#define IK_PAWS 1",
            *([] if pack.ik.get("lag", [0.25, 1.0]) == [0.25, 1.0] else [
                f"#define IK_LAG {_cf(pack.ik['lag'][0])}   // basic gait without R2: hind leg this much of a cycle behind the front leg of its side",
                f"#define IK_LAG_GAIN {_cf(pack.ik['lag'][1])}   // way per cycle it gives, against 0.25"]),
            *(["#define IK_AVERAGE 1   // every network output averaged with the one before (model.ik_average)"] if pack.ik.get("average") else []),
            *(["#define IK_RHYTHM 1   // one more output: the rhythm of all legs"] if pack.ik.get("rhythm") else []),
            *([] if not pack.ik.get("clocks") else [
                f"#define IK_LEG_CLOCKS {_cf(pack.ik['clocks'])}   // every leg has its own clock, up to this share faster or slower than the gait"]),
            f"#define IK_PAW_RANGE_CM {_cf(pack.ik['paws']['range_cm'])}   // paw corrections: +- this, full range in IK_PAW_RATE_S",
            f"#define IK_PAW_RATE_S {_cf(pack.ik['paws']['rate_s'])}",
            f"#define IK_SWING_H_FRONT {_cf(pack.ik['paws']['swing_h_cm'][0])}   // swing height without R2 [cm]",
            f"#define IK_SWING_H_REAR {_cf(pack.ik['paws']['swing_h_cm'][1])}"]),
        *([] if not pack.ik.get("lean") else [
            f"#define IK_LEAN {int(pack.ik['lean'])}   // balance parameters: 1 lean forward/backward, 2 + lean sideways"]),
        f"#define POLICY_CMD_VX_MAX {pack.ik['cmd_vx_max']:.3f}   // forward top speed: firmware clamp + pad full stick [m/s]",
        f"#define POLICY_CMD_VX_BACK_MAX {pack.ik['cmd_vx_back_max']:.3f}   // backward top speed: firmware clamp + pad full stick [m/s]",
        *([] if not pack.ik.get("drop_max_cm") else [
            f"#define IK_DROP_MAX_CM {_cf(pack.ik['drop_max_cm'])}   // body height command (L2): lowest position [cm]",
            f"#define POLICY_CMD_VX_MAX_LOW {pack.ik.get('cmd_vx_low', pack.ik['cmd_vx_max']):.3f}   // top speeds there [m/s]",
            f"#define POLICY_CMD_VX_BACK_MAX_LOW {pack.ik.get('cmd_vx_back_low', pack.ik['cmd_vx_back_max']):.3f}"]),
        *([] if not pack.ik.get("lift_max_cm") else [
            f"#define IK_LIFT_MAX_CM {_cf(pack.ik['lift_max_cm'])}   // higher steps (R2): highest lift [cm]",
            f"#define POLICY_CMD_VX_MAX_LIFT {pack.ik.get('cmd_vx_lift', pack.ik['cmd_vx_max']):.3f}   // top speeds there [m/s]",
            f"#define POLICY_CMD_VX_BACK_MAX_LIFT {pack.ik.get('cmd_vx_back_lift', pack.ik['cmd_vx_back_max']):.3f}",
            f"#define POLICY_CMD_VX_MIN_LIFT {pack.ik.get('cmd_vx_min_lift', 0.03):.3f}   // slowest forward walk there [m/s]",
            f"#define POLICY_LIFT_BACKWARD {int(pack.ik.get('lift_backward', True))}   // 0: normal steps when walking backward"]),
        *([] if not pack.ik.get("turn") else [
            f"#define POLICY_YAW_MAX {_cf(pack.ik['turn']['yaw_max'])}   // tight curves, turning on the spot: highest yaw rate [rad/s]",
            f"#define POLICY_YAW_MAX_PER_V {_cf(pack.ik['turn']['yaw_max_per_v'])}   // less by this much per m/s",
            f"#define POLICY_YAW_LIFT_FACTOR {_cf(pack.ik['turn']['yaw_lift_factor'])}   // with full R2",
            f"#define POLICY_SPIN_MIN {_cf(pack.ik['turn']['spin_min'])}   // slowest turn on the spot"]),
        "",
        "// ---- firmware observation / actuator model constants (from the trained run) ----",
        _c_array("float", "POL_DEFAULT_ANGLES_DEG", c["default_angles_deg"]),
        _c_array("float", "POL_JOINT_RANGE_DEG", c["joint_range_deg"]),
        _c_array("float", "POL_JOINT_MIN_DEG", c["joint_min_deg"]),
        _c_array("float", "POL_JOINT_MAX_DEG", c["joint_max_deg"]),
        f"static const float POL_BOUND_ANG_DEG = {_cf(c['bound_ang_deg'])};",
        f"static const float POL_ANG_FACTOR = {_cf(c['ang_factor'])};",
        f"static const float POL_JOINT_VEL_MAX = {_cf(c['joint_vel_max'])};",
        f"static const float POL_SIM_KP = {_cf(c['sim_kp'])};",
        f"static const float POL_SIM_FORCERANGE = {_cf(c['sim_forcerange'])};",
        f"static const float POL_SIM_DAMPING = {_cf(c['sim_damping'])};",
        f"static const float POL_SIM_FRICTIONLOSS = {_cf(c['sim_frictionloss'])};",
        f"static const float POL_SIM_DT = {_cf(c['sim_dt'])};",
        f"static const int POL_SIM_NFRAMES = {c['sim_nframes']};",
        _c_array("float", "POL_SIM_INERTIA", c["sim_inertia"]),
        "// ---- network ----",
        _c_array("int", "LAYER_IN", [n for n, _, _, _ in layers]),
        _c_array("int", "LAYER_OUT", [n for _, n, _, _ in layers]),
    ]
    for k, (_, _, w, b) in enumerate(layers):
        parts.append(_c_array("float", f"L{k}_W", w))
        parts.append(_c_array("float", f"L{k}_B", b))
    parts.append("// ---- golden vectors for the on-device self-test (`X` command) ----")
    parts.append(_c_array("float", "TEST_OBS", pack.test_obs))
    parts.append(_c_array("float", "TEST_ACT", pack.test_act))
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        f.write("\n".join(parts))


def joint_range_report(pack: PolicyPack, rollout):
    """Commanded joint angles of a sim rollout vs the firmware's servo clamps."""
    from . import firmware_model as fm

    cmd = fm.joint_targets_deg(rollout["act"], pack.cfg)
    lo, hi = cmd.min(0), cmd.max(0)
    names = ["LF_shoulder", "LF_elbow", "RF_shoulder", "RF_elbow", "LB_hip", "LB_knee", "RB_hip", "RB_knee"]
    rep = []
    for i, n in enumerate(names):
        cl, ch = fm.FIRMWARE_CLAMP_DEG[i]
        frac = float(np.mean((cmd[:, i] < cl) | (cmd[:, i] > ch)))
        rep.append({"joint": n, "sim_min_deg": float(lo[i]), "sim_max_deg": float(hi[i]),
                    "firmware_clamp_deg": [float(cl), float(ch)], "clamped_fraction": frac})
    return rep


def velocity_estimate_report(pack: PolicyPack, rollout):
    """Firmware joint-velocity obs (load-free SimActuator fed with the commands) vs the env's
    obs[14:22] (true MuJoCo joint velocity under load/contact), over a sim rollout."""
    from . import firmware_model as fm

    sim = fm.SimActuator(pack.cfg)
    est, true = [], []
    for t in range(len(rollout["act"]) - 1):
        sim.step(fm.joint_targets_deg(rollout["act"][t], pack.cfg))
        est.append(sim.vel_obs())
        true.append(rollout["obs"][t + 1][14:22])
    est, true = np.array(est), np.array(true)
    rep = []
    for i in range(est.shape[1]):
        corr = float(np.corrcoef(est[:, i], true[:, i])[0, 1]) if true[:, i].std() > 0 else float("nan")
        rep.append({"corr": corr, "rmse": float(np.sqrt(np.mean((est[:, i] - true[:, i]) ** 2))),
                    "true_std": float(true[:, i].std())})
    return rep


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True)
    p.add_argument("--ckpt", type=int)
    p.add_argument("--header", default=DEFAULT_HEADER, help="compiled-in policy header to write")
    p.add_argument("--no-header", action="store_true", help="only write <run>/export/")
    p.add_argument("--cmd-vx-max", type=float, metavar="V",
                   help="cap the firmware/pad forward top speed [m/s, > 0] below the trained range "
                        "(POLICY_CMD_VX_MAX; also the top speed with L2 unless --cmd-vx-low is given)")
    p.add_argument("--cmd-vx-back-max", type=float, metavar="V",
                   help="cap the firmware/pad backward top speed [m/s, > 0] below the trained range "
                        "(POLICY_CMD_VX_BACK_MAX; the pretrained policy uses 0.10)")
    p.add_argument("--cmd-vx-low", type=float, nargs=2, metavar=("FWD", "BACK"),
                   help="top speeds [m/s, > 0] with the body at its lowest (policies with a body height "
                        "command); in between the firmware interpolates")
    p.add_argument("--cmd-vx-lift", type=float, nargs=2, metavar=("FWD", "BACK"),
                   help="top speeds [m/s, > 0] with the highest steps (policies with a lift command)")
    p.add_argument("--cmd-vx-min-lift", type=float, metavar="FWD",
                   help="slowest forward walk [m/s] with the highest steps (the stick range narrows with R2)")
    p.add_argument("--no-lift-backward", action="store_true", help="R2 has no effect when walking backward")
    p.add_argument("--shoulder-max", type=float, metavar="DEG",
                   help="limit of the front shoulders on the robot (trained: 80): keeps the knee servos away from "
                        "the body in high steps")
    args = p.parse_args(argv)

    from . import firmware_model as fm

    pack, r = build_pack(args.run, args.ckpt)
    if args.cmd_vx_max is not None:
        trained = pack.ik["cmd_vx_max"]
        if not 0.03 <= args.cmd_vx_max <= trained + 1e-9:
            raise SystemExit(f"--cmd-vx-max {args.cmd_vx_max}: must be within 0.03 .. trained {trained}")
        pack.ik["cmd_vx_max"] = float(args.cmd_vx_max)
        print(f"forward top speed capped: {args.cmd_vx_max:.3f} m/s (trained {trained:.3f})")
    if args.cmd_vx_back_max is not None:
        trained = pack.ik["cmd_vx_back_max"]
        if not 0.03 <= args.cmd_vx_back_max <= trained + 1e-9:
            raise SystemExit(f"--cmd-vx-back-max {args.cmd_vx_back_max}: must be within 0.03 .. trained {trained}")
        pack.ik["cmd_vx_back_max"] = float(args.cmd_vx_back_max)
        print(f"backward top speed capped: {args.cmd_vx_back_max:.3f} m/s (trained {trained:.3f})")
    for key, what, vals in (("low", "drop_max_cm", args.cmd_vx_low), ("lift", "lift_max_cm", args.cmd_vx_lift)):
        if vals is None:
            continue
        if not pack.ik[what]:
            raise SystemExit(f"--cmd-vx-{key}: this policy was trained without command.{what}")
        for v, top in zip(vals, (pack.ik["cmd_vx_max"], pack.ik["cmd_vx_back_max"])):
            if not 0.03 <= v <= top + 1e-9:
                raise SystemExit(f"--cmd-vx-{key} {v}: must be within 0.03 .. {top}")
        pack.ik[f"cmd_vx_{key}"], pack.ik[f"cmd_vx_back_{key}"] = vals
    if args.cmd_vx_min_lift is not None:
        if not 0.03 <= args.cmd_vx_min_lift <= pack.ik.get("cmd_vx_lift", pack.ik["cmd_vx_max"]):
            raise SystemExit("--cmd-vx-min-lift: must be within 0.03 .. top speed at full lift")
        pack.ik["cmd_vx_min_lift"] = args.cmd_vx_min_lift
    if args.no_lift_backward:
        pack.ik["lift_backward"] = False
    if args.shoulder_max is not None:
        if not 60.0 <= args.shoulder_max <= 80.0:
            raise SystemExit("--shoulder-max: must be within 60 .. 80 deg")
        pack.cfg["joint_max_deg"][[0, 2]] = args.shoulder_max
    lean = int(pack.ik.get("lean", 0)) if pack.ik else 0
    if pack.obs_size - lean not in FIRMWARE_OBS_SIZES:
        raise SystemExit(f"policy obs size {pack.obs_size}: the firmware takes {FIRMWARE_OBS_SIZES} "
                         f"(+ {lean} lean values)")
    out_dir = os.path.join(args.run, "export")
    os.makedirs(out_dir, exist_ok=True)

    blob = pack_bin(pack)
    if len(blob) > FIRMWARE_BLOB_MAX:
        msg = (f"policy.bin is {len(blob):,} bytes; an upload slot of the firmware holds "
               f"{FIRMWARE_BLOB_MAX:,} (POLICY_SLOT_BYTES in policy_store.h)")
        if args.no_header:
            raise SystemExit(msg)
        print(f"WARNING: {msg}: only the compiled-in header works for this policy")
    with open(os.path.join(out_dir, "policy.bin"), "wb") as f:
        f.write(blob)
    npz = {f"hidden_{k}_kernel": w for k, (w, _) in enumerate(pack.layers)}
    npz.update({f"hidden_{k}_bias": b for k, (_, b) in enumerate(pack.layers)})
    npz["_config_policy_obs_size"] = np.array([pack.obs_size])
    npz["_config_action_size"] = np.array([pack.act_size])
    np.savez(os.path.join(out_dir, "policy.npz"), **npz)
    if not args.no_header:
        write_header(pack, args.header, source=os.path.relpath(args.run, ROOT))

    # Self-check: the firmware math (numpy reference) reproduces the JAX actions.
    err = float(np.abs(fm.mlp_forward(pack.layers, r["obs"]) - r["act_raw"]).max())
    clamps = joint_range_report(pack, r)
    vel = velocity_estimate_report(pack, r)
    report = {"policy_name": pack.name, "bin_bytes": len(blob), "bin_crc32": f"{zlib.crc32(blob[:-4]):08x}",
              "mlp_max_abs_err_vs_jax": err,
              "constants": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in pack.cfg.items()},
              "joint_ranges": clamps, "velocity_estimate": vel}
    with open(os.path.join(out_dir, "export.json"), "w") as f:
        json.dump(report, f, indent=2)

    print(f"Policy {pack.name}: {pack.obs_size}->{'->'.join(str(n) for _, n, _, _ in pack.stored_layers())}")
    print(f"  policy.bin  {len(blob):,} bytes, crc {report['bin_crc32']}   -> {out_dir}/")
    if not args.no_header:
        print(f"  header      {args.header}")
    print(f"  firmware-math vs JAX: max |err| = {err:.2e}")
    print("  constants: " + ", ".join(f"{k}={v}" for k, v in report["constants"].items()
                                      if not isinstance(v, list)))
    print("  joint         commanded range (sim)   firmware clamp   | vel-estimate corr / rmse (obs units)")
    for c, v in zip(clamps, vel):
        flag = f"!! {c['clamped_fraction'] * 100:4.1f}% clamped" if c["clamped_fraction"] > 0 else "ok"
        print(f"  {c['joint']:<12s} {c['sim_min_deg']:7.1f} .. {c['sim_max_deg']:6.1f} deg   {flag:<16s} "
              f"| {v['corr']:5.2f} / {v['rmse']:.3f}  (true std {v['true_std']:.3f})")


if __name__ == "__main__":
    main()
