"""Configs: the shipped files build, typos are rejected, the pretrained runs match their configs."""
import glob
import json
import os

import pytest

from bittle_rl_controller import config

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


OLD_MODEL = {"kp": 5.0, "forcerange": 0.3, "damping": 0.0186, "armature": 0.00025, "paw_friction": 0.6,
             "floor_friction": 1.0, "body_mass_g": 111.0, "battery_mass_g": 68.0, "battery_pos": [-0.013, 0.0, -0.015]}


def test_baseline_config_equals_defaults_but_the_old_model():
    """bittle_walk (1.0) = the defaults, except the robot model of 1.0 / 1.1 (bittle.xml holds the measured one)."""
    walk, base = config.build(os.path.join(ROOT, "configs", "bittle_walk.yaml")), config.build()
    assert {k: v for k, v in walk.items() if k != "model"} == {k: v for k, v in base.items() if k != "model"}
    assert walk["model"] == {**base["model"], **OLD_MODEL}


@pytest.mark.parametrize("path", sorted(glob.glob(os.path.join(ROOT, "configs", "**", "*.yaml"), recursive=True)))
def test_all_configs_build_and_make_an_env(path):
    from bittle_rl_controller.env import make_env
    cfg = config.build(path)
    env = make_env(cfg)
    assert env.action_size == 13 + cfg["model"].get("ik_lean", 0)       # + lean outputs


def test_unknown_key_rejected():
    with pytest.raises(KeyError):
        config.build(None, ["reward.fac_typo=1"])


def test_overrides_parse_json():
    cfg = config.build(None, ["command.vx_back_range=[]", "ppo.seed=3"])
    assert cfg["command"]["vx_back_range"] == [] and cfg["ppo"]["seed"] == 3


def _rigid_model_keys(cfg, ref):
    """Soft legs, servo errors, grip, masses, centre of gravity, lean: added after these runs; in their config they
    must be off or give the old model (bittle_walk.yaml)."""
    same = {"leg_flex_damping": 0.003, "knee_flex_damping": 0.001, "paw_friction": 0.6, "cog_rand_mm": [0.0, 0.0],
            "ik_swing_min": 0.2, "ik_lean": 0, "cog_offset_mm": [0.0, 0.0], **OLD_MODEL}
    for key, val in ref["model"].items():
        if key.startswith(("leg_", "knee_", "paw_", "servo_", "cog_", "floor_", "body_", "battery_mass", "ik_swing", "ik_lean")):
            cfg["model"].setdefault(key, val)
            assert val == same.get(key, 0.0), key


def _brax_noise(cfg, ref):
    """network.state_dependent_std: added after the released runs, which used brax's network = True."""
    assert ref["network"]["state_dependent_std"] is True
    cfg["network"].setdefault("state_dependent_std", True)


def test_pretrained_config_is_the_baseline():
    cfg = json.load(open(os.path.join(ROOT, "pretrained", "bittle_walk", "config.json")))
    ref = config.build(os.path.join(ROOT, "configs", "bittle_walk.yaml"), ["ppo.seed=1"])
    for key, val in ref["command"].items():           # body height, higher steps: added later, off in the baseline
        if "drop" in key or "lift" in key:
            cfg["command"].setdefault(key, val)
    assert ref["command"]["drop_max_cm"] == ref["command"]["lift_max_cm"] == 0.0
    _rigid_model_keys(cfg, ref)
    _brax_noise(cfg, ref)
    for key in ("reward", "command", "model", "ppo", "network", "symmetry"):
        assert cfg[key] == ref[key], key


def test_pretrained_crawl_config_matches_the_yaml():
    cfg = json.load(open(os.path.join(ROOT, "pretrained", "bittle_crawl", "config.json")))
    ref = config.build(os.path.join(ROOT, "configs", "bittle_crawl.yaml"), ["ppo.seed=1"])
    for key, val in ref["command"].items():           # higher steps: added later, off here
        if "lift" in key:
            cfg["command"].setdefault(key, val)
    assert ref["command"]["lift_max_cm"] == 0.0
    _rigid_model_keys(cfg, ref)
    _brax_noise(cfg, ref)
    for key in ("reward", "command", "model", "ppo", "network", "symmetry"):
        assert cfg[key] == ref[key], key


def test_pretrained_step_config_matches_the_yaml():
    cfg = json.load(open(os.path.join(ROOT, "pretrained", "bittle_step", "config.json")))
    ref = config.build(os.path.join(ROOT, "configs", "bittle_step.yaml"))
    _brax_noise(cfg, ref)
    for key in ("reward", "command", "model", "ppo", "network", "symmetry", "early_stop"):
        assert cfg[key] == ref[key], key


def test_pretrained_small_step_config_matches_the_yaml():
    cfg = json.load(open(os.path.join(ROOT, "pretrained", "bittle_step_64_48_32", "config.json")))
    ref = config.build(os.path.join(ROOT, "configs", "bittle_step_64_48_32.yaml"))
    for key in ("reward", "command", "model", "ppo", "network", "symmetry", "early_stop"):
        assert cfg[key] == ref[key], key
    assert (cfg["network"]["policy_layers"], cfg["ppo"]["seed"]) == ([64, 48, 32], 4)
