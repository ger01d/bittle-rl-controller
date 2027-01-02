"""Paw corrections in the firmware (policy_core.h with IK_PAWS, model.ik_mode "paws") against the env, with the pretrained
bittle_rough, bittle_stairs_64, bittle_turn_64, bittle_calm_64 and bittle_clocks_64 (the last three also on the spot) policies on their own rough training ground: curves, backward, L2 and R2, also at the same time."""
import os
import re
import shutil
import subprocess

import numpy as np
import pytest

from bittle_rl_controller import firmware_model as fm

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
LAYERS = {"bittle_rough": [40, 128, 64, 32, 128, 64, 32, 12], "bittle_stairs_64": [40, 64, 64, 12], "bittle_turn_64": [40, 64, 64, 12],
          "bittle_calm_64": [40, 64, 64, 12], "bittle_clocks_64": [44, 64, 64, 12]}      # in, then out
pytestmark = pytest.mark.skipif(shutil.which("g++") is None, reason="g++ not installed")
PROGRAM = (1.5, 0.10, 0.0, 0.20, 0.0, 0.15, 2.5, 0.10, -2.5, -0.10, 0.0, -0.05, 2.5, 0.05, 0.0, 0.08, 1.0, 0.10, 0.0)
SPOT = (1.5, 0.10, 0.0, 0.0, 1.0, 0.0, -1.2, 0.10, -8.0, -0.10, 6.0, 0.0, 0.3, 0.05, 15.0, 0.0, 0.5, 0.10, 0.0)      # v = 0: yaw rate on the spot
DROPS = (0.0, 0.0, 1.4, 0.0, 0.0, 0.7, 0.0, 0.0, 1.4)
LIFTS = (1.75, 0.0, 1.75, 0.9, 1.75, 0.0, 1.75, 1.5, 0.0)       # starts lifted; segment 2: L2 pulled while R2 is held
FLAGS = ["-DPOLICY_IK", "-DIK_PHASE_SHIFT_ON", "-DIK_GAIT_FAMILY", "-DIK_DROP_MAX_CM=1.4f", "-DIK_LIFT_MAX_CM=1.75f", "-DIK_PAWS",
         "-DIK_PAW_RANGE_CM=2.0f", "-DIK_PAW_RATE_S=0.15f"]
GAIT = {"bittle_calm_64": ["-DIK_SWING_H_FRONT=1.0f", "-DIK_SWING_H_REAR=1.3f", "-DIK_LAG=0.34f", "-DIK_LAG_GAIN=1.3f"]}
GAIT["bittle_clocks_64"] = GAIT["bittle_calm_64"] + ["-DIK_LEG_CLOCKS=0.5f"]
OLD_GAIT = ["-DIK_SWING_H_FRONT=1.5f", "-DIK_SWING_H_REAR=2.0f"]


def flags(name):
    return FLAGS + GAIT.get(name, OLD_GAIT)


@pytest.fixture(scope="module", params=list(LAYERS))
def setup(tmp_path_factory, request):
    from bittle_rl_controller import export
    tmp = tmp_path_factory.mktemp("paws")
    pack, _ = export.build_pack(os.path.join(ROOT, "pretrained", request.param))
    exe, blob = str(tmp / "fw_harness"), str(tmp / "policy.bin")
    subprocess.run(["g++", "-O2", "-std=c++17", "-Wall", *flags(request.param), "-o", exe, os.path.join(ROOT, "tests", "fw_harness.cpp")], check=True)
    with open(blob, "wb") as f:
        f.write(export.pack_bin(pack))
    return tmp, pack, exe, blob


def test_pack_fits_and_selftest(setup):
    from bittle_rl_controller import export
    _, pack, exe, blob = setup
    assert pack.obs_size == LAYERS[pack.name][0] and pack.act_size == 12
    assert os.path.getsize(blob) <= export.FIRMWARE_BLOB_MAX
    out = subprocess.run([exe, "selftest", blob], capture_output=True, text=True, check=True).stdout.split()
    assert out[0] == "OK" and out[1] == pack.name and float(out[2]) < 1e-5, out


@pytest.mark.parametrize("seed", [0, 1])
def test_paw_layer_matches_env(setup, seed):
    """Same raw actions and commands through the C++ code: joint targets, next observation and policy output as in the env."""
    from bittle_rl_controller import evaluate
    _, pack, exe, blob = setup
    cfg, params_path, xml = evaluate.load_run(os.path.join(ROOT, "pretrained", pack.name))
    sched = evaluate.program_schedule(*(SPOT if pack.ik.get("turn") else PROGRAM), drops=DROPS, lifts=LIFTS)
    r = evaluate.rollout(cfg, params_path, xml, seed=seed, cmd_schedule=sched)
    assert np.abs(r["obs"][:, 22:30]).max(0).min() > 0.2                 # every correction is used
    steps, no, na = len(r["act_raw"]) - 1, pack.obs_size, pack.act_size
    seg = np.minimum(np.searchsorted([e[0] for e in sched], np.arange(1, steps + 1) * 0.02 + 1e-6, side="right") - 1, len(sched) - 1)
    yaw_ref = fm.quat_yaw_only(r["q"][0][3:7])
    lines = ["yawref " + " ".join(f"{v:.9g}" for v in yaw_ref) + f" {r['cmd_yaw'][0]:.9g} 1 {pack.ik['rate_s']} "
             f"{pack.ik['phase_shift']} {pack.ik['phase_shift_rate_s']}", f"{r['drop'][0]:.9g}", f"{r['lift'][0]:.9g}"]
    for t in range(steps):
        vals = ([r["cmd"][t], r["cmd_yaw"][t]] + list(r["act_raw"][t]) + list(r["body_quat"][t])
                + list(r["qd"][t][3:6]) + [r["cmd"][t + 1], r["cmd_yaw"][t + 1], DROPS[seg[t]], LIFTS[seg[t]]])
        lines.append(" ".join(f"{float(v):.9g}" for v in vals))
    out = subprocess.run([exe, "ikrollout", blob], input="\n".join(lines) + "\n", capture_output=True, text=True, check=True).stdout
    got = np.array([[float(v) for v in ln.split()] for ln in out.strip().split("\n")])
    assert got.shape == (steps, 8 + no + na)
    jact, obs, act = got[:, :8], got[:, 8:8 + no], got[:, 8 + no:]
    tgt_c = np.array([fm.joint_targets_deg(a, pack.cfg) for a in jact])
    tgt_e = np.array([fm.joint_targets_deg(a, pack.cfg) for a in r["act"][:steps]])
    env_obs = np.asarray(r["obs"][1:steps + 1])
    worst = {"joint targets [deg]": np.abs(tgt_c - tgt_e).max(), "corrections, phase, L2, R2, command": np.abs(obs[:, 22:] - env_obs[:, 22:]).max(),
             "joint angles": np.abs(obs[:, 6:14] - env_obs[:, 6:14]).max(), "joint speeds": np.abs(obs[:, 14:22] - env_obs[:, 14:22]).max(),
             "tilt": np.abs(obs[:, :4] - env_obs[:, :4]).max(), "network": np.abs(act - fm.mlp_forward(pack.layers, obs)).max()}
    print(worst)
    assert worst["joint targets [deg]"] < 0.02 and worst["corrections, phase, L2, R2, command"] < 1e-4, worst
    assert worst["joint angles"] < 1.5e-3 and worst["joint speeds"] < 2e-3 and worst["tilt"] < 2e-3 and worst["network"] < 1e-5, worst


def test_header_matches_the_flags_and_the_other_policies_stay(setup, tmp_path):
    from bittle_rl_controller import export
    _, pack, _, _ = setup
    export.write_header(pack, str(tmp_path / "h.h"))
    text = (tmp_path / "h.h").read_text()
    for flag in flags(pack.name)[3:]:                                                # what the test compiled is what the sketch gets
        name, _, value = flag[2:].partition("=")
        assert re.search(rf"#define {name} {re.escape(value or '1')}\b", text), name
    for d in (f"POLICY_OBS_SIZE {LAYERS[pack.name][0]}", "POLICY_ACT_SIZE 12", "POLICY_CMD_VX_MAX_LIFT 0.080", "POLICY_LIFT_BACKWARD 0"):
        assert f"#define {d}" in text, d
    layers = [int(v) for name in ("LAYER_IN", "LAYER_OUT") for v in re.search(rf"int {name}\[\d\] = {{\s*([^}}]*)}}", text)[1].split(",")]
    assert layers == LAYERS[pack.name] and "POLICY_FORMAT_VERSION 3" in text      # only the 12 real outputs
    w = np.array([float(v.strip(" f\n")) for v in re.search(r"L0_W\[\d+\] = {([^}]*)}", text)[1].split(",")], np.float32)
    assert np.array_equal(w.reshape(-1, LAYERS[pack.name][0]), pack.layers[0][0].T)        # one neuron after the other
    assert "IK_PAWS" not in open(os.path.join(ROOT, "firmware", "bittle_rl_dualshock", "policy_weights.h")).read()


def test_blobs_of_the_two_kinds_are_not_mixed_up(setup):
    """An uploaded policy of the other kind is refused: the sizes differ."""
    _, pack, exe, _ = setup
    for name in ("bittle_step", "bittle_calm_64" if pack.name == "bittle_clocks_64" else "bittle_clocks_64"):
        other = os.path.join(ROOT, "pretrained", name, "export", "policy.bin")
        out = subprocess.run([exe, "selftest", other], capture_output=True, text=True, check=True).stdout
        assert out.startswith("ERR"), (name, out)


def test_make_sketch_swaps_only_the_policy(tmp_path):
    """scripts/make_sketch.py: the same firmware with the bittle_rough header, the normal sketch unchanged."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("make_sketch", os.path.join(ROOT, "scripts", "make_sketch.py"))
    ms = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ms)
    for part in ("firmware", os.path.join("pretrained", "bittle_rough")):
        shutil.copytree(os.path.join(ROOT, part), tmp_path / part, ignore=shutil.ignore_patterns("build*"))
    for sketch in ("bittle_rl_dualshock", "bittle_rl_dev"):
        out = ms.make("bittle_rough", sketch, root=str(tmp_path), need_drivers=False)
        new, old = (open(os.path.join(d, "policy_weights.h")).read() for d in (out, os.path.join(ROOT, "firmware", sketch)))
        assert '#define POLICY_NAME "bittle_rough"' in new and "#define IK_PAWS 1" in new and '#define POLICY_NAME "bittle_step"' in old
        assert "75.0f, 110.0f, 75.0f, 110.0f" in new                      # front shoulders as bittle_step: knee servos clear the body
        assert open(os.path.join(tmp_path, "firmware", sketch, "policy_weights.h")).read() == old
        for name in (sketch + ".ino", "policy_core.h", "policy_store.h", "partitions.csv"):
            assert open(os.path.join(out, name)).read() == open(os.path.join(ROOT, "firmware", sketch, name)).read(), name
    with pytest.raises(SystemExit):
        ms.make("nothing_there", "bittle_rl_dev", root=str(tmp_path), need_drivers=False)


@pytest.mark.parametrize("header", ["firmware/bittle_rl_dualshock/policy_weights.h", "pretrained/bittle_rough/export/policy_weights.h",
                                    "pretrained/bittle_stairs_64/export/policy_weights.h", "pretrained/bittle_turn_64/export/policy_weights.h", "pretrained/bittle_calm_64/export/policy_weights.h",
                                    "pretrained/bittle_clocks_64/export/policy_weights.h"])
def test_the_sketches_accept_the_header(tmp_path, header):
    """The checks at the top of both sketches (format, sizes) with the shipped header and those for rough ground."""
    checks = []
    for sketch in ("bittle_rl_dualshock", "bittle_rl_dev"):
        text = open(os.path.join(ROOT, "firmware", sketch, sketch + ".ino")).read()
        found = re.findall(r"^static_assert\(.*\);", text, re.M)
        assert len(found) >= 2, sketch
        checks += found
    src = tmp_path / "check.cpp"
    core = os.path.join(ROOT, "firmware", "bittle_rl_dualshock", "policy_core.h")
    src.write_text(f'#include "{os.path.join(ROOT, header)}"\n#include "{core}"\n' + "\n".join(checks) + "\nint main() {}\n")
    subprocess.run(["g++", "-std=c++17", "-fsyntax-only", str(src)], check=True)
