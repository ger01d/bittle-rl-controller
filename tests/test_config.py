"""Configs: the shipped files build, typos are rejected, the pretrained run matches the defaults."""
import glob
import json
import os

import pytest

from bittle_rl_controller import config

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def test_baseline_config_equals_defaults():
    assert config.build(os.path.join(ROOT, "configs", "bittle_walk.yaml")) == config.build()


@pytest.mark.parametrize("path", sorted(glob.glob(os.path.join(ROOT, "configs", "**", "*.yaml"), recursive=True)))
def test_all_configs_build_and_make_an_env(path):
    from bittle_rl_controller.env import make_env
    cfg = config.build(path)
    env = make_env(cfg)
    assert env.action_size == 13


def test_unknown_key_rejected():
    with pytest.raises(KeyError):
        config.build(None, ["reward.fac_typo=1"])


def test_overrides_parse_json():
    cfg = config.build(None, ["command.vx_back_range=[]", "ppo.seed=3"])
    assert cfg["command"]["vx_back_range"] == [] and cfg["ppo"]["seed"] == 3


def _rigid_model_keys(cfg, ref):
    """Soft legs, grip, servo errors: added after these runs; the defaults must be off."""
    for key, val in ref["model"].items():
        if key.startswith(("leg_", "knee_", "paw_", "servo_", "cog_")):
            cfg["model"].setdefault(key, val)
            assert val == {"leg_flex_damping": 0.003, "knee_flex_damping": 0.001, "paw_friction": 0.6, "cog_rand_mm": [0.0, 0.0]}.get(key, 0.0)


def test_pretrained_config_is_the_baseline():
    cfg = json.load(open(os.path.join(ROOT, "pretrained", "bittle_walk", "config.json")))
    ref = config.build(None, ["ppo.seed=1"])
    for key, val in ref["command"].items():           # body height, higher steps: added later, off in the baseline
        if "drop" in key or "lift" in key:
            cfg["command"].setdefault(key, val)
    assert ref["command"]["drop_max_cm"] == ref["command"]["lift_max_cm"] == 0.0
    _rigid_model_keys(cfg, ref)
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
    for key in ("reward", "command", "model", "ppo", "network", "symmetry"):
        assert cfg[key] == ref[key], key
