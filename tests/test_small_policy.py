"""Policy without the extra noise outputs (network.state_dependent_std false, configs/bittle_step_32_16.yaml):
the noise is one learned number per action, and the export still gives the layout the firmware reads."""
import json
import os
import shutil
import subprocess

import jax
import jax.numpy as jp
import numpy as np
import pytest

from bittle_rl_controller import config

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OBS, ACT = {"state": 43, "privileged_state": 88}, 15


@pytest.fixture(scope="module")
def nets():
    from bittle_rl_controller.train import make_network_factory
    cfg = config.build(os.path.join(ROOT, "configs", "bittle_step_32_16.yaml"))
    return cfg, make_network_factory(cfg["network"])(OBS, ACT)


def normalizer():
    from brax.training.acme import running_statistics, specs
    return running_statistics.init_state({k: specs.Array((n,), np.float32) for k, n in OBS.items()})


def firmware_selftest(blob, exe):
    subprocess.run(["g++", "-O2", "-std=c++17", "-DPOLICY_IK", "-DIK_PHASE_SHIFT_ON", "-DIK_GAIT_FAMILY", "-DIK_LEAN=2",
                    "-DIK_DROP_MAX_CM=1.4f", "-DIK_LIFT_MAX_CM=1.75f", "-o", exe,
                    os.path.join(ROOT, "tests", "fw_harness.cpp")], check=True)
    out = subprocess.run([exe, "selftest", str(blob)], capture_output=True, text=True, check=True).stdout.split()
    assert out[0] == "OK" and float(out[2]) < 1e-5, out


def test_noise_is_a_parameter_not_an_output(nets):
    _, net = nets
    params = net.policy_network.init(jax.random.PRNGKey(0))
    assert jax.tree.map(jp.shape, params)["params"] == {
        "hidden_0": {"kernel": (43, 32), "bias": (32,)}, "hidden_1": {"kernel": (32, 16), "bias": (16,)},
        "hidden_2": {"kernel": (16, 15), "bias": (15,)}, "std_param": (15,)}
    obs = {"state": jax.random.normal(jax.random.PRNGKey(1), (7, 43))}
    out = net.policy_network.apply(normalizer(), params, obs)
    assert out.shape == (7, 30)                                       # means + noise, as brax's distribution reads it
    np.testing.assert_array_equal(out[:, 15:], 0.0)                   # the same in every state; start as brax's default
    assert np.ptp(np.asarray(out[:, :15]), axis=0).min() > 0          # the means depend on the state
    dist = net.parametric_action_distribution

    def log_prob(p):
        return dist.log_prob(net.policy_network.apply(normalizer(), p, obs), jp.full((7, 15), 0.3)).sum()
    assert (np.asarray(jax.grad(log_prob)(params)["params"]["std_param"]) != 0).all()     # the noise is trained


def test_default_keeps_brax_network():
    from bittle_rl_controller.train import make_network_factory
    net_cfg = dict(config.build()["network"])
    old = {k: v for k, v in net_cfg.items() if k != "state_dependent_std"}     # config.json of the released runs
    for c in (net_cfg, old):
        params = make_network_factory(c)(OBS, ACT).policy_network.init(jax.random.PRNGKey(0))["params"]
        assert set(params) == {f"hidden_{k}" for k in range(4)} and params["hidden_3"]["kernel"].shape == (32, 30)


@pytest.mark.skipif(shutil.which("g++") is None, reason="g++ not installed")
def test_export_runs_in_the_firmware(nets, tmp_path):
    from brax.io import model as brax_model

    from bittle_rl_controller import export
    from bittle_rl_controller.env import MODEL_XML
    cfg, net = nets
    brax_model.save_params(str(tmp_path / "params.pkl"), (normalizer(), net.policy_network.init(jax.random.PRNGKey(3)),
                                                          net.value_network.init(jax.random.PRNGKey(4))))
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    (tmp_path / "snapshot").mkdir()
    shutil.copy(MODEL_XML, tmp_path / "snapshot" / "bittle.xml")
    pack, _ = export.build_pack(str(tmp_path))
    assert (pack.obs_size, pack.act_size, [w.shape for w, _ in pack.layers]) == (43, 15, [(43, 32), (32, 16), (16, 30)])
    blob, exe = tmp_path / "policy.bin", str(tmp_path / "fw_harness")
    blob.write_bytes(export.pack_bin(pack))
    assert blob.stat().st_size < export.FIRMWARE_BLOB_MAX / 4
    firmware_selftest(blob, exe)


@pytest.mark.skipif(shutil.which("g++") is None, reason="g++ not installed")
def test_pretrained_small_policy(tmp_path):
    """pretrained/bittle_step_64_48_32: policy.bin holds the trained weights, and the firmware computes the same."""
    from bittle_rl_controller import export
    run = os.path.join(ROOT, "pretrained", "bittle_step_64_48_32")
    pack, _ = export.build_pack(run)
    assert (pack.obs_size, pack.act_size) == (43, 15)
    assert [w.shape for w, _ in pack.layers] == [(43, 64), (64, 48), (48, 32), (32, 30)]     # four layers, as the firmware lists
    assert not pack.layers[-1][0][:, 15:].any() and not pack.layers[-1][1][15:].any()        # unused half: zeros
    npz = np.load(os.path.join(run, "export", "policy.npz"))
    for k, (w, b) in enumerate(pack.layers):
        np.testing.assert_array_equal(npz[f"hidden_{k}_kernel"], w)
        np.testing.assert_array_equal(npz[f"hidden_{k}_bias"], b)
    blob = os.path.join(run, "export", "policy.bin")
    assert os.path.getsize(blob) < export.FIRMWARE_BLOB_MAX                                  # fits the upload store
    firmware_selftest(blob, str(tmp_path / "fw_harness"))
