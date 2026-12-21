"""Higher steps in the firmware (policy_core.h with IK_LIFT_MAX_CM) against the env: both triggers move,
also at the same time. The firmware gets the raw trigger targets and has to apply the rate limits and
the priority of the body height itself. Network: random weights (the gait layer is what is tested)."""
import json
import os
import shutil
import subprocess

import numpy as np
import pytest

from bittle_rl_controller import config, firmware_model as fm

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
pytestmark = pytest.mark.skipif(shutil.which("g++") is None, reason="g++ not installed")
PROGRAM = (1.0, 0.10, 0.0, 0.15, 2.5, 0.10, -2.5, -0.10, 0.0, -0.05, 2.5, 0.05, 0.0, 0.10, 0.0)
DROPS = (0.0, 1.4, 0.0, 0.0, 0.7, 0.0, 0.0)        # segment 1, 4: L2 pulled while R2 is held
LIFTS = (1.75, 1.75, 1.75, 0.9, 1.75, 0.0, 1.5)        # starts lifted


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    import jax
    from brax.io import model as brax_model
    from brax.training.acme import running_statistics, specs
    from brax.training.agents.ppo import networks as ppo_networks  # noqa: F401
    from bittle_rl_controller import export
    from bittle_rl_controller.env import MODEL_XML, make_env
    from bittle_rl_controller.train import make_network_factory

    run = tmp_path_factory.mktemp("step")
    cfg = config.build(os.path.join(ROOT, "configs", "bittle_step.yaml"), ["model.ik_lean=0"])   # the R2 layer
    env = make_env(cfg)
    nets = make_network_factory(cfg["network"])(env.observation_size, env.action_size)
    norm = running_statistics.init_state({k: specs.Array((n,), np.float32) for k, n in env.observation_size.items()})
    brax_model.save_params(str(run / "params.pkl"), (norm, nets.policy_network.init(jax.random.PRNGKey(3)),
                                                     nets.value_network.init(jax.random.PRNGKey(4))))
    (run / "config.json").write_text(json.dumps(cfg))
    (run / "snapshot").mkdir()
    shutil.copy(MODEL_XML, run / "snapshot" / "bittle.xml")
    pack, _ = export.build_pack(str(run))
    exe, blob = str(run / "fw_harness"), str(run / "policy.bin")
    subprocess.run(["g++", "-O2", "-std=c++17", "-Wall", "-DPOLICY_IK", "-DIK_PHASE_SHIFT_ON", "-DIK_GAIT_FAMILY",
                    "-DIK_DROP_MAX_CM=1.4f", "-DIK_LIFT_MAX_CM=1.75f", "-o", exe,
                    os.path.join(ROOT, "tests", "fw_harness.cpp")], check=True)
    with open(blob, "wb") as f:
        f.write(export.pack_bin(pack))
    return run, pack, exe, blob


def test_pack_fits_and_selftest(setup):
    from bittle_rl_controller import export
    _, pack, exe, blob = setup
    assert pack.obs_size == 41 and pack.act_size == 13
    assert os.path.getsize(blob) <= export.FIRMWARE_BLOB_MAX
    assert {0.0, 0.5, 1.0} <= set(np.round(pack.test_obs[:, 37], 3))      # test vectors cover the heights
    assert {0.0, 0.5, 1.0} <= set(np.round(pack.test_obs[:, 38], 3))      # and the lifts
    out = subprocess.run([exe, "selftest", blob], capture_output=True, text=True, check=True).stdout.split()
    assert out[0] == "OK" and float(out[2]) < 1e-5, out


def test_ik_layer_matches_env(setup):
    from bittle_rl_controller import evaluate
    run, pack, exe, blob = setup
    cfg, params_path, xml = evaluate.load_run(str(run))
    sched = evaluate.program_schedule(*PROGRAM, drops=DROPS, lifts=LIFTS)
    r = evaluate.rollout(cfg, params_path, xml, cmd_schedule=sched)
    assert r["lift"].max() == 1.75 and r["lift"].min() == 0.0 and r["drop"].max() == pytest.approx(1.4)
    steps, no, na = len(r["act_raw"]) - 1, pack.obs_size, pack.act_size
    seg = np.minimum(np.searchsorted([e[0] for e in sched], np.arange(1, steps + 1) * 0.02 + 1e-6, side="right") - 1,
                     len(sched) - 1)
    yaw_ref = fm.quat_yaw_only(r["q"][0][3:7])
    lines = ["yawref " + " ".join(f"{v:.9g}" for v in yaw_ref) + f" {r['cmd_yaw'][0]:.9g} 1 0.3 "
             f"{pack.ik['phase_shift']} {pack.ik['phase_shift_rate_s']}", f"{r['drop'][0]:.9g}", f"{r['lift'][0]:.9g}"]
    for t in range(steps):
        vals = ([r["cmd"][t], r["cmd_yaw"][t]] + list(r["act_raw"][t]) + list(r["body_quat"][t])
                + list(r["qd"][t][3:6]) + [r["cmd"][t + 1], r["cmd_yaw"][t + 1], DROPS[seg[t]], LIFTS[seg[t]]])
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
    assert np.abs(obs[:, 37:39] - env_obs[:, 37:39]).max() < 1e-4    # height and lift, from the raw targets
    assert np.abs(obs[:, 22:] - env_obs[:, 22:]).max() < 1e-4
    assert np.abs(obs[:, 6:14] - env_obs[:, 6:14]).max() < 1.5e-3
    assert np.abs(obs[:, 14:22] - env_obs[:, 14:22]).max() < 2e-3


def test_header_takes_the_r2_speeds_from_the_config(setup, tmp_path):
    """command.lift_vx_range / lift_backward of the training config become the firmware's stick range with R2."""
    import copy
    from bittle_rl_controller import export
    pack = copy.deepcopy(setup[1])
    export.write_header(pack, str(tmp_path / "h.h"))
    text = (tmp_path / "h.h").read_text()
    for d in ("POLICY_CMD_VX_MIN_LIFT 0.030", "POLICY_CMD_VX_MAX_LIFT 0.080", "POLICY_LIFT_BACKWARD 0"):
        assert f"#define {d}" in text, d


def test_export_caps_the_forward_top_speed(setup, tmp_path):
    """--cmd-vx-max lowers the pad full stick / firmware clamp; with L2 the top speed follows it."""
    from bittle_rl_controller import export
    h = tmp_path / "h.h"
    export.main(["--run", str(setup[0]), "--header", str(h), "--cmd-vx-max", "0.16"])
    text = h.read_text()
    for d in ("POLICY_CMD_VX_MAX 0.160", "POLICY_CMD_VX_MAX_LOW 0.160", "POLICY_CMD_VX_MAX_LIFT 0.080"):
        assert f"#define {d}" in text, d
    with pytest.raises(SystemExit):
        export.main(["--run", str(setup[0]), "--header", str(h), "--cmd-vx-max", "0.25"])


def test_header(setup, tmp_path):
    from bittle_rl_controller import export
    _, pack, _, _ = setup
    pack.ik.update(cmd_vx_lift=0.15, cmd_vx_back_lift=0.08, cmd_vx_min_lift=0.08, lift_backward=False)
    export.write_header(pack, str(tmp_path / "h.h"))
    text = (tmp_path / "h.h").read_text()
    for d in ("POLICY_OBS_SIZE 41", "IK_DROP_MAX_CM 1.4f", "IK_LIFT_MAX_CM 1.75f", "POLICY_CMD_VX_MAX_LIFT 0.150",
              "POLICY_CMD_VX_BACK_MAX_LIFT 0.080", "POLICY_CMD_VX_MIN_LIFT 0.080", "POLICY_LIFT_BACKWARD 0"):
        assert f"#define {d}" in text, d


def test_firmware_compiles_with_a_lower_swing_floor(tmp_path):
    """IK_S_MIN (export writes it when model.ik_swing_min != 0.2) compiles into the firmware core."""
    exe = str(tmp_path / "fw")
    subprocess.run(["g++", "-O2", "-std=c++17", "-Wall", "-DPOLICY_IK", "-DIK_PHASE_SHIFT_ON", "-DIK_GAIT_FAMILY",
                    "-DIK_DROP_MAX_CM=1.4f", "-DIK_LIFT_MAX_CM=1.75f", "-DIK_S_MIN=0.1f", "-o", exe,
                    os.path.join(ROOT, "tests", "fw_harness.cpp")], check=True)


@pytest.mark.parametrize("lean", [1, 2])
def test_firmware_compiles_with_lean(tmp_path, lean):
    """IK_LEAN (export writes it for model.ik_lean > 0) compiles into the firmware core."""
    exe = str(tmp_path / "fw")
    subprocess.run(["g++", "-O2", "-std=c++17", "-Wall", "-DPOLICY_IK", "-DIK_PHASE_SHIFT_ON", "-DIK_GAIT_FAMILY",
                    "-DIK_DROP_MAX_CM=1.4f", "-DIK_LIFT_MAX_CM=1.75f", f"-DIK_LEAN={lean}", "-o", exe,
                    os.path.join(ROOT, "tests", "fw_harness.cpp")], check=True)


@pytest.mark.parametrize("lean", [0, 1, 2])
def test_env_sizes_follow_the_lean(lean):
    from bittle_rl_controller.env import make_env
    cfg = config.build(os.path.join(ROOT, "configs", "bittle_step.yaml"), [f"model.ik_lean={lean}"])
    env = make_env(cfg)
    assert env.action_size == 13 + lean and env.observation_size["state"] == 41 + lean
