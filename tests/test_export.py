"""Export + firmware-math parity with the pretrained policy (no robot needed): the generated C
header and policy.bin carry exactly the trained network, and the firmware math
(bittle_rl_controller/firmware_model.py, mirrored in policy_core.h) reproduces the gyro frame and
the MuJoCo actuator."""
import os
import re
import struct
import tempfile
import zlib

import mujoco
import numpy as np
import pytest

from bittle_rl_controller import firmware_model as fm
from bittle_rl_controller import physics

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RUN = os.path.join(ROOT, "pretrained", "bittle_walk")


@pytest.fixture(scope="module")
def exported():
    from bittle_rl_controller import export

    pack, r = export.build_pack(RUN)
    tmp = tempfile.mkdtemp()
    header = os.path.join(tmp, "policy_weights.h")
    export.write_header(pack, header)
    return pack, r, header, export.pack_bin(pack)


# --------------------------------------------------------------------------- readers
def parse_header(path):
    text = open(path).read()
    arrays = {}
    for name, body in re.findall(r"static const (?:float|int) (\w+)\[\d+\] = \{(.*?)\};", text, re.S):
        arrays[name] = np.array([float(v.rstrip("f")) for v in body.replace("\n", "").split(",")])
    scalars = {name: float(v.rstrip("f"))
               for name, v in re.findall(r"static const (?:float|int) (\w+) = ([-\d.e+f]+);", text)}
    defines = dict(re.findall(r"#define (\w+) (\S+)", text))
    return arrays, scalars, defines


def read_bin(blob):
    """Independent reader of the policy.bin layout documented in export.py."""
    assert zlib.crc32(blob[:-4]) == struct.unpack("<I", blob[-4:])[0], "CRC mismatch"
    off = 0

    def take(fmt):
        nonlocal off
        vals = struct.unpack_from("<" + fmt, blob, off)
        off += struct.calcsize("<" + fmt)
        return vals

    magic = blob[:4]
    off = 4
    version, n_obs, n_act, n_layers = take("4H")
    lin, lout = take(f"{n_layers}I"), take(f"{n_layers}I")
    cfg = {"default_angles_deg": np.array(take("8f")), "joint_range_deg": np.array(take("8f")),
           "joint_min_deg": np.array(take("8f")), "joint_max_deg": np.array(take("8f"))}
    (cfg["bound_ang_deg"], cfg["ang_factor"], cfg["joint_vel_max"], cfg["sim_kp"], cfg["sim_forcerange"],
     cfg["sim_damping"], cfg["sim_frictionloss"], cfg["sim_dt"]) = take("8f")
    (cfg["sim_nframes"],) = take("I")
    cfg["sim_inertia"] = np.array(take("8f"))
    name = blob[off:off + 32].rstrip(b"\0").decode()
    off += 32
    (n_test,) = take("I")
    layers = []
    for i, o in zip(lin, lout):
        w = np.array(take(f"{i * o}f")).reshape(i, o)
        b = np.array(take(f"{o}f"))
        layers.append((w, b))
    t_obs = np.array(take(f"{n_test * n_obs}f")).reshape(n_test, n_obs)
    t_act = np.array(take(f"{n_test * n_act}f")).reshape(n_test, n_act)
    assert off == len(blob) - 4, "trailing bytes"
    return dict(magic=magic, version=version, obs=n_obs, act=n_act, layers=layers, cfg=cfg,
                name=name, test_obs=t_obs, test_act=t_act)


# --------------------------------------------------------------------------- network
def test_header_network_matches_jax(exported):
    pack, r, header, _ = exported
    arrays, _, defines = parse_header(header)
    n = int(defines["POLICY_NUM_LAYERS"])
    layers = []
    for k in range(n):
        i, o = int(arrays["LAYER_IN"][k]), int(arrays["LAYER_OUT"][k])
        layers.append((arrays[f"L{k}_W"].reshape(i, o), arrays[f"L{k}_B"]))
    act = fm.mlp_forward(layers, r["obs"])
    assert np.abs(act - r["act_raw"]).max() < 1e-5
    t_obs = arrays["TEST_OBS"].reshape(-1, int(defines["POLICY_OBS_SIZE"]))
    t_act = arrays["TEST_ACT"].reshape(-1, int(defines["POLICY_ACT_SIZE"]))
    assert np.abs(fm.mlp_forward(layers, t_obs) - t_act).max() < 1e-5


def test_bin_equals_header(exported):
    pack, _, header, blob = exported
    b = read_bin(blob)
    arrays, scalars, defines = parse_header(header)
    assert b["magic"] == b"BRLP" and b["version"] == 2
    assert np.allclose(b["cfg"]["joint_max_deg"], arrays["POL_JOINT_MAX_DEG"])
    assert b["name"] == defines["POLICY_NAME"].strip('"')
    for k, (w, bias) in enumerate(b["layers"]):
        assert np.array_equal(w.ravel().astype(np.float32), arrays[f"L{k}_W"].astype(np.float32))
        assert np.array_equal(bias.astype(np.float32), arrays[f"L{k}_B"].astype(np.float32))
    assert np.allclose(b["cfg"]["sim_inertia"], arrays["POL_SIM_INERTIA"])
    assert b["cfg"]["sim_kp"] == pytest.approx(scalars["POL_SIM_KP"])
    assert np.allclose(b["test_obs"].ravel(), arrays["TEST_OBS"])


# --------------------------------------------------------------------------- observation
def test_gyro_rotation_matches_cvel(exported):
    """obs[4:6]: firmware rotates the body-frame gyro into the yaw-referenced world frame,
    which must equal MuJoCo's cvel[:3] (world frame) -- also with tilt and a heading change.
    The raw body-frame gyro must NOT match."""
    pack, _, _, _ = exported
    cfg = dict(pack.cfg, ang_factor=0.01)      # small scale: the +-1 clip never hides an error
    m, d = physics.load()
    m.opt.gravity[:] = 0                                      # tumble freely in the air
    rng = np.random.default_rng(0)
    worst_fw, worst_march = 0.0, 0.0
    for _ in range(20):
        mujoco.mj_resetData(m, d)
        physics.set_pose(m, d)
        yaw0 = rng.uniform(-np.pi, np.pi)
        d.qpos[2] = 1.0
        d.qpos[3:7] = [np.cos(yaw0 / 2), 0, 0, np.sin(yaw0 / 2)]
        mujoco.mj_forward(m, d)
        yaw_ref = fm.quat_yaw_only(d.xquat[1].copy())        # captured at policy start
        d.qvel[3:6] = rng.uniform(-3.0, 3.0, 3)               # tumble: tilt + yaw away
        for _ in range(100):
            mujoco.mj_step(m, d)
        mujoco.mj_forward(m, d)                               # fresh cvel
        # world frame of the sim == heading at start: rotate world cvel back by yaw0
        w_ref = fm.quat_rotate(np.array([yaw_ref[0], 0, 0, -yaw_ref[3]]), d.cvel[1, :3])
        fw = fm.imu_obs(d.xquat[1], d.qvel[3:6], yaw_ref, cfg)[4:6] / cfg["ang_factor"]
        march = d.qvel[3:5]
        worst_fw = max(worst_fw, np.abs(fw - w_ref[:2]).max())
        worst_march = max(worst_march, np.abs(march - w_ref[:2]).max())
    assert worst_fw < 1e-6
    assert worst_march > 0.1


# --------------------------------------------------------------------------- actuator
def _mujoco_joint_trace(xml, joint, targets_deg):
    """Drive one joint with per-control-step targets, body held in the air, gravity off."""
    m, d = physics.load(xml)
    m.opt.gravity[:] = 0
    physics.set_pose(m, d)
    d.qpos[2] = 0.3
    hold = d.qpos[:7].copy()
    jid = m.joint(joint).id
    act = [a for a in range(m.nu) if m.actuator_trnid[a, 0] == jid][0]
    va = m.jnt_dofadr[jid]
    nframes = int(round(0.02 / m.opt.timestep))
    vel = []
    for tgt in targets_deg:
        d.ctrl[act] = np.deg2rad(tgt)
        for _ in range(nframes):
            mujoco.mj_step(m, d)
            d.qpos[:7] = hold
            d.qvel[:6] = 0
        vel.append(d.qvel[va])
    return np.array(vel)


@pytest.mark.parametrize("joint_idx", [0, 1])   # LF shoulder, LF elbow
def test_sim_actuator_matches_mujoco(exported, joint_idx):
    pack, _, _, _ = exported
    cfg = pack.cfg
    xml = os.path.join(RUN, "snapshot", "bittle.xml")
    t = np.arange(150) * 0.02
    base = cfg["default_angles_deg"][joint_idx]
    for profile in (base + np.where(t > 0.5, -30.0, 0.0),             # step
                    base + 20.0 * np.sin(2 * np.pi * 2.0 * t)):        # 2 Hz sine
        ref = _mujoco_joint_trace(xml, physics.JOINT_NAMES[joint_idx], profile)
        sim = fm.SimActuator(cfg)
        est = []
        for tgt in profile:
            targets = cfg["default_angles_deg"].copy()
            targets[joint_idx] = tgt
            est.append(sim.step(targets)[joint_idx])
        rmse = np.sqrt(np.mean((np.array(est) - ref) ** 2))
        # load-free single-joint model vs full MuJoCo: ~6 % for the light elbow link of the measured
        # servo (small armature, so the link coupling shows). The policy's joint-velocity obs come
        # from this same model in the sim and on the robot, so it only has to be close.
        assert rmse < 0.08 * np.abs(ref).max(), f"rmse {rmse:.3f} vs peak {np.abs(ref).max():.3f}"
