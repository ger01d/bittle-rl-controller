"""Body height in the firmware (policy_core.h with IK_DROP_MAX_CM, pad_map.h padTrigger) against the
env, with the pretrained bittle_crawl policy."""
import os
import shutil
import subprocess

import numpy as np
import pytest

from bittle_rl_controller import firmware_model as fm

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RUN = os.path.join(ROOT, "pretrained", "bittle_crawl")
pytestmark = pytest.mark.skipif(shutil.which("g++") is None, reason="g++ not installed")
# starts lowered; then up, half, fully down, up -- while walking straight, in curves and backward
PROGRAM = (1.0, 0.10, 0.0, 0.15, 2.5, 0.20, -2.5, -0.10, 0.0, -0.10, 2.5, 0.05, 0.0)
DROPS = (2.0, 0.0, 1.0, 2.0, 0.5, 0.0)


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    from bittle_rl_controller import export

    tmp = tmp_path_factory.mktemp("crawl")
    pack, _ = export.build_pack(RUN)
    exe = str(tmp / "fw_harness")
    subprocess.run(["g++", "-O2", "-std=c++17", "-Wall", "-DPOLICY_IK", "-DIK_PHASE_SHIFT_ON", "-DIK_GAIT_FAMILY",
                    "-DIK_DROP_MAX_CM=2.0f", "-o", exe, os.path.join(ROOT, "tests", "fw_harness.cpp")], check=True)
    blob = str(tmp / "policy.bin")
    with open(blob, "wb") as f:
        f.write(export.pack_bin(pack))
    return RUN, pack, exe, blob


def test_pack_fits_and_selftest(setup):
    from bittle_rl_controller import export
    _, pack, exe, blob = setup
    assert pack.obs_size == 40 and pack.act_size == 13
    assert os.path.getsize(blob) <= export.FIRMWARE_BLOB_MAX
    assert {0.0, 0.5, 1.0} <= set(np.round(pack.test_obs[:, 37], 3))      # test vectors cover the heights
    out = subprocess.run([exe, "selftest", blob], capture_output=True, text=True, check=True).stdout.split()
    assert out[0] == "OK" and float(out[2]) < 1e-5, out


def test_ik_layer_matches_env(setup):
    from bittle_rl_controller import evaluate
    run, pack, exe, blob = setup
    cfg, params_path, xml = evaluate.load_run(str(run))
    r = evaluate.rollout(cfg, params_path, xml, cmd_schedule=evaluate.program_schedule(*PROGRAM, drops=DROPS))
    assert r["drop"].max() == 2.0 and r["drop"].min() == 0.0
    steps, no, na = len(r["act_raw"]) - 1, pack.obs_size, pack.act_size
    yaw_ref = fm.quat_yaw_only(r["q"][0][3:7])
    lines = ["yawref " + " ".join(f"{v:.9g}" for v in yaw_ref) + f" {r['cmd_yaw'][0]:.9g} 1 0.3 "
             f"{pack.ik['phase_shift']} {pack.ik['phase_shift_rate_s']}", f"{r['drop'][0]:.9g}"]
    for t in range(steps):
        vals = ([r["cmd"][t], r["cmd_yaw"][t]] + list(r["act_raw"][t]) + list(r["body_quat"][t])
                + list(r["qd"][t][3:6]) + [r["cmd"][t + 1], r["cmd_yaw"][t + 1], r["drop"][t + 1]])
        lines.append(" ".join(f"{float(v):.9g}" for v in vals))
    out = subprocess.run([exe, "ikrollout", blob], input="\n".join(lines) + "\n",
                         capture_output=True, text=True, check=True).stdout
    got = np.array([[float(v) for v in ln.split()] for ln in out.strip().split("\n")])
    assert got.shape == (steps, 8 + no + na)
    jact, obs = got[:, :8], got[:, 8:8 + no]
    tgt_c = np.array([fm.joint_targets_deg(a, pack.cfg) for a in jact])
    tgt_e = np.array([fm.joint_targets_deg(a, pack.cfg) for a in r["act"][:steps]])
    assert np.abs(tgt_c - tgt_e).max() < 0.02
    env_obs = np.asarray(r["obs"][1:steps + 1])
    assert np.abs(obs[:, 22:] - env_obs[:, 22:]).max() < 1e-4        # gait, height, command
    assert np.abs(obs[:, 6:14] - env_obs[:, 6:14]).max() < 1.5e-3
    assert np.abs(obs[:, 14:22] - env_obs[:, 14:22]).max() < 2e-3    # actuator model, from the low start on


def test_trigger_mapping(setup):
    _, _, exe, blob = setup
    assert fm.gamepad_trigger(0) == 0.0 and fm.gamepad_trigger(40) == 0.0 and fm.gamepad_trigger(1020) == 1.0
    vals = list(range(-5, 1024, 7)) + [1023]
    out = subprocess.run([exe, "trigger", blob], input="\n".join(map(str, vals)) + "\n",
                         capture_output=True, text=True, check=True).stdout
    got = np.array([float(v) for v in out.split()])
    np.testing.assert_allclose(got, [fm.gamepad_trigger(v) for v in vals], atol=1e-6)
    assert (np.diff(got) >= 0).all()


def test_header(setup, tmp_path):
    from bittle_rl_controller import export
    _, pack, _, _ = setup
    pack.ik.update(cmd_vx_low=0.15, cmd_vx_back_low=0.08)
    export.write_header(pack, str(tmp_path / "h.h"))
    text = (tmp_path / "h.h").read_text()
    for d in ("POLICY_OBS_SIZE 40", "IK_DROP_MAX_CM 2.0f", "POLICY_CMD_VX_MAX_LOW 0.150", "POLICY_CMD_VX_BACK_MAX_LOW 0.080"):
        assert f"#define {d}" in text, d
