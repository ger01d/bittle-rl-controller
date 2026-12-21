"""The firmware's own C++ code (policy_core.h, pad_map.h), compiled on the host with g++, against
the env and the Python reference (bittle_rl_controller/firmware_model.py), with the pretrained
policy. No robot needed; skipped without g++."""
import json
import os
import re
import shutil
import subprocess
import tempfile

import numpy as np
import pytest

from bittle_rl_controller import firmware_model as fm

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RUN = os.path.join(ROOT, "pretrained", "bittle_walk")
DS = os.path.join(ROOT, "firmware", "bittle_rl_dualshock")
DEV = os.path.join(ROOT, "firmware", "bittle_rl_dev")
pytestmark = pytest.mark.skipif(shutil.which("g++") is None, reason="g++ not installed")
# fast straight, fast curves, backward straight and curves
PROGRAM = (3.0, 0.15, 0.0, 0.11, 2.5, 0.20, -2.5, -0.04, 0.0, -0.10, 2.5, -0.15, -2.5, 0.03, 0.0)


@pytest.fixture(scope="module")
def setup():
    from bittle_rl_controller import evaluate, export

    pack, _ = export.build_pack(RUN)
    tmp = tempfile.mkdtemp()
    exe = os.path.join(tmp, "fw_harness")
    subprocess.run(["g++", "-O2", "-std=c++17", "-Wall", "-DPOLICY_IK", "-DIK_PHASE_SHIFT_ON", "-DIK_GAIT_FAMILY",
                    "-o", exe, os.path.join(ROOT, "tests", "fw_harness.cpp")], check=True)
    blob = export.pack_bin(pack)
    path = os.path.join(tmp, "policy.bin")
    with open(path, "wb") as f:
        f.write(blob)
    cfg, params_path, xml = evaluate.load_run(RUN)
    r = evaluate.rollout(cfg, params_path, xml, cmd_schedule=evaluate.program_schedule(*PROGRAM))
    return pack, r, exe, path, blob, tmp


def test_pack_and_selftest(setup):
    pack, _, exe, path, _, _ = setup
    assert pack.obs_size == 39 and pack.act_size == 13
    out = subprocess.run([exe, "selftest", path], capture_output=True, text=True, check=True).stdout.split()
    assert out[0] == "OK" and out[1] == pack.name and float(out[2]) < 1e-5, out


@pytest.mark.parametrize("corrupt", [lambda b: b[:100] + bytes([b[100] ^ 0x01]) + b[101:], lambda b: b[:-10]])
def test_corrupted_blob_rejected(setup, corrupt):
    _, _, exe, _, blob, tmp = setup
    bad = os.path.join(tmp, "bad.bin")
    with open(bad, "wb") as f:
        f.write(corrupt(blob))
    out = subprocess.run([exe, "selftest", bad], capture_output=True, text=True, check=True).stdout
    assert out.startswith("ERR") and "CRC mismatch" in out, out


def test_ik_layer_matches_env(setup):
    """Same raw actions and commands through the C++ IK layer: joint targets, the next observation
    and the policy output must match the env rollout."""
    pack, r, exe, path, _, _ = setup
    cfg = pack.cfg
    steps = len(r["act_raw"]) - 1
    yaw_ref = fm.quat_yaw_only(r["q"][0][3:7])
    no, na = pack.obs_size, pack.act_size
    lines = ["yawref " + " ".join(f"{v:.9g}" for v in yaw_ref) + f" {r['cmd_yaw'][0]:.9g} 1 0.3 "
             f"{pack.ik['phase_shift']} {pack.ik['phase_shift_rate_s']}"]
    for t in range(steps):
        vals = ([r["cmd"][t], r["cmd_yaw"][t]] + list(r["act_raw"][t]) + list(r["body_quat"][t])
                + list(r["qd"][t][3:6]) + [r["cmd"][t + 1], r["cmd_yaw"][t + 1]])
        lines.append(" ".join(f"{float(v):.9g}" for v in vals))
    out = subprocess.run([exe, "ikrollout", path], input="\n".join(lines) + "\n",
                         capture_output=True, text=True, check=True).stdout
    got = np.array([[float(v) for v in ln.split()] for ln in out.strip().split("\n")])
    assert got.shape == (steps, 8 + no + na)
    jact, obs, pol = got[:, :8], got[:, 8:8 + no], got[:, 8 + no:]
    tgt_c = np.array([fm.joint_targets_deg(a, cfg) for a in jact])
    tgt_e = np.array([fm.joint_targets_deg(a, cfg) for a in r["act"][:steps]])
    assert np.abs(tgt_c - tgt_e).max() < 0.02, np.abs(tgt_c - tgt_e).max()
    env_obs = np.asarray(r["obs"][1:steps + 1])
    assert np.abs(obs[:, 22:] - env_obs[:, 22:]).max() < 1e-4, np.abs(obs[:, 22:] - env_obs[:, 22:]).max()
    assert np.abs(obs[:, 6:14] - env_obs[:, 6:14]).max() < 1e-3
    assert np.abs(obs[:, 14:22] - env_obs[:, 14:22]).max() < 2e-3
    assert np.abs(obs[:, :4] - env_obs[:, :4]).max() < 2e-3
    # roll/pitch rate obs vs the Python reference from the same IMU inputs
    dt = cfg["sim_dt"] * cfg["sim_nframes"]
    for t in range(steps):
        yaw_ref = fm.yaw_ref_step(yaw_ref, r["cmd_yaw"][t], dt)
        ref = fm.imu_obs(r["body_quat"][t], r["qd"][t][3:6], yaw_ref, cfg)
        assert np.allclose(obs[t, :6], ref, atol=2e-4), (t, np.abs(obs[t, :6] - ref).max())
    assert np.abs(pol - fm.mlp_forward(pack.layers, obs)).max() < 1e-5


def _define(path, name):
    with open(path) as f:
        m = re.search(rf"#define\s+{name}\s+\(?\(?([-0-9.]+)f?", f.read())
    assert m, f"{name} not in {path}"
    return float(m.group(1))


def test_header_defines(setup, tmp_path):
    from bittle_rl_controller import export
    pack, _, _, _, _, _ = setup
    h = tmp_path / "policy_weights.h"
    export.write_header(pack, str(h))
    text = h.read_text()
    for d in ("POLICY_IK 1", "IK_FEEDFORWARD 1", "IK_PHASE_SHIFT_ON 1", "IK_GAIT_FAMILY 1",
              "POLICY_OBS_SIZE 39", "POLICY_ACT_SIZE 13", "POLICY_CMD_VX_MAX 0.200", "POLICY_CMD_VX_BACK_MAX 0.200"):
        assert f"#define {d}" in text, d


def test_shipped_headers_are_the_pretrained_policy():
    """Both sketches compile in the pretrained bittle_step policy (R2, L2, lean), backward capped at 0.10 m/s."""
    a = open(os.path.join(DS, "policy_weights.h")).read()
    b = open(os.path.join(DEV, "policy_weights.h")).read()
    assert a == b
    assert '#define POLICY_NAME "bittle_step"' in a and "#define IK_DROP_MAX_CM 1.4f" in a
    assert "#define IK_LIFT_MAX_CM 1.75f" in a and "#define IK_LEAN 2" in a
    assert _define(os.path.join(DS, "policy_weights.h"), "POLICY_CMD_VX_MAX") == pytest.approx(0.20)
    assert _define(os.path.join(DS, "policy_weights.h"), "POLICY_CMD_VX_BACK_MAX") == pytest.approx(0.10)


def test_both_firmwares_share_policy_core_and_constants():
    assert open(os.path.join(DS, "policy_core.h")).read() == open(os.path.join(DEV, "policy_core.h")).read()
    for ino in (os.path.join(DS, "bittle_rl_dualshock.ino"), os.path.join(DEV, "bittle_rl_dev.ino")):
        for name in ("CMD_DEADZONE", "CMD_VX_MIN", "CMD_VX_MAX", "CMD_CURV_MAX", "CMD_VX_BACK_MIN", "CMD_VX_BACK_MAX",
                     "YAW_REF_MAX_ERR_DEG"):
            assert _define(ino, name) == pytest.approx(getattr(fm, name)), (ino, name)   # defaults without a header
        assert bool(_define(ino, "CMD_CURV_BACK")) == fm.CMD_CURV_BACK
    core = os.path.join(DS, "policy_core.h")
    assert _define(core, "CMD_OBS_SCALE") == pytest.approx(fm.CMD_OBS_SCALE)
    assert _define(core, "YAW_OBS_SCALE") == pytest.approx(fm.YAW_OBS_SCALE)
    pm = os.path.join(DS, "pad_map.h")
    for name in ("PAD_AXIS_FULL", "PAD_DEADZONE", "PAD_CURV_DEADZONE", "PAD_VX_MIN", "PAD_VX_FWD_MAX",
                 "PAD_VX_BACK_MAX", "PAD_CURV_MAX"):
        assert _define(pm, name) == pytest.approx(getattr(fm, name)), name


def test_firmware_command_mapping():
    """Dead zone on |v|, forward/backward clamps (the .ino defaults), curves also backward."""
    assert fm.firmware_command(0.01)[0] is False and fm.firmware_command(-0.01)[0] is False
    assert fm.firmware_command(0.2, 9.0) == (True, 0.08, pytest.approx(2.5 * 0.08))
    assert fm.firmware_command(0.025)[1] == pytest.approx(0.03)
    ok, vx, om = fm.firmware_command(-0.2, 2.0)
    assert ok and vx == pytest.approx(-0.05) and om == pytest.approx(-0.1)      # back-left: tail swings left
    assert fm.firmware_command(-0.025)[1] == pytest.approx(-0.03)


def test_yaw_ref_limit_cpp_matches_python(setup):
    """Anti-wind-up of the heading reference: C++ yawRefLimit == firmware_model.yaw_ref_limit."""
    _, _, exe, path, _, _ = setup
    rng = np.random.default_rng(0)
    cases = [(0.0, 0.0), (0.5, 0.0), (-0.5, 0.0), (0.2, 0.1), (3.0, -3.0), (-3.1, 3.1), (1.0, 2.0)]
    cases += [tuple(v) for v in rng.uniform(-3.1, 3.1, (40, 2))]
    me = np.radians(fm.YAW_REF_MAX_ERR_DEG)
    inp = "\n".join(f"{a:.7f} {b:.7f} {me:.7f}" for a, b in cases) + "\n"
    out = subprocess.run([exe, "yawlimit", path], input=inp, capture_output=True, text=True, check=True).stdout
    for (pr, pi_), g in zip(cases, [float(v) for v in out.split()]):
        ref = fm.yaw_ref_limit(np.array([np.cos(pr / 2), 0, 0, np.sin(pr / 2)]),
                               np.array([np.cos(pi_ / 2), 0, 0, np.sin(pi_ / 2)]))
        assert np.isclose(np.cos(g - 2 * np.arctan2(ref[3], ref[0])), 1.0, atol=1e-6), (pr, pi_)
        assert abs(np.arctan2(np.sin(g - pi_), np.cos(g - pi_))) <= me + 1e-5


def test_gamepad_mapping_table():
    g = fm.gamepad_command
    assert g(0, 0) == (0.0, 0.0)                                     # centre: stand
    assert g(0, -40) == (0.0, 0.0)                                   # inside the dead zone
    assert g(512, 0)[0] == 0.0                                       # pure sideways: stand
    v, k = g(0, -512)
    assert v == pytest.approx(fm.PAD_VX_FWD_MAX) and k == 0.0        # full up
    v, k = g(0, 511)
    assert v == pytest.approx(-fm.PAD_VX_BACK_MAX, abs=2e-4)         # full down (backward)
    v, k = g(-512, -512)
    assert v > 0 and k == pytest.approx(fm.PAD_CURV_MAX)             # up-left: left curve (+)
    v, k = g(-512, 511)
    assert v < 0 and k > 0                                           # down-left: back, tail swings left
    v0, _ = g(0, -int(512 * fm.PAD_DEADZONE) - 2)
    assert v0 == pytest.approx(fm.PAD_VX_MIN, abs=1e-3)              # just outside: slowest walk


def test_gamepad_mapping_cpp_matches_python(setup):
    _, _, exe, path, _, _ = setup
    grid = [(x, y) for x in range(-511, 513, 37) for y in range(-511, 513, 41)] + [(0, 0), (512, 512), (-511, -511)]
    inp = "\n".join(f"{x} {y}" for x, y in grid) + "\n"
    out = subprocess.run([exe, "pad", path], input=inp, capture_output=True, text=True, check=True).stdout
    got = np.array([[float(v) for v in ln.split()] for ln in out.strip().split("\n")])
    assert np.allclose(got, np.array([fm.gamepad_command(x, y) for x, y in grid]), atol=1e-5)


def test_pretrained_config_matches_firmware_scales():
    cfg = json.load(open(os.path.join(RUN, "config.json")))
    assert cfg["command"]["obs_scale"] == pytest.approx(fm.CMD_OBS_SCALE)
    assert cfg["command"]["yaw_obs_scale"] == pytest.approx(fm.YAW_OBS_SCALE)
    assert cfg["command"]["curv_max"] <= fm.CMD_CURV_MAX
