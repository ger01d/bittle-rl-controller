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
def test_all_configs_build_and_make_an_env(path, tmp_path):
    from bittle_rl_controller import physics
    from bittle_rl_controller.env import make_env
    cfg = config.build(path)
    xml = tmp_path / "bittle.xml"                                       # the robot model of this config, as train.py
    xml.write_text(physics.build_model_xml(cfg["model"], terrain=cfg["terrain"]["enabled"], walls=cfg["terrain"]["walls"]))
    env = make_env(cfg, xml_path=str(xml))
    assert env.action_size == (12 + cfg["model"].get("ik_rhythm", False) + cfg["model"].get("ik_air_time", False) + 4 * cfg["model"].get("ik_loop", False) if cfg["model"]["ik_mode"] == "paws" else 13 + cfg["model"].get("ik_lean", 0))   # + lean outputs, rhythm


def test_unknown_key_rejected():
    with pytest.raises(KeyError):
        config.build(None, ["reward.fac_typo=1"])


def test_overrides_parse_json():
    cfg = config.build(None, ["command.vx_back_range=[]", "ppo.seed=3"])
    assert cfg["command"]["vx_back_range"] == [] and cfg["ppo"]["seed"] == 3


# Control rate, paw corrections, uneven ground: newer than every released run. In their configs the settings must have
# these values, which change nothing (or are not used).
NEWER = {"reward": {"fac_jitter": 0.0, "fac_wobble": 0.0, "fac_paw_smooth": 1.0, "fac_body_height": 0.0, "fac_clearance": 0.0}, "ppo": {"gae_lambda": 0.95},
         "command": {"p_lift_edges": 0.0, "lift_from_cm": 0.0, "yaw_max": 0.0, "yaw_max_per_v": 3.5, "yaw_lift_factor": 0.45, "p_spin": 0.0, "spin_min": 0.2,
                     "yaw_track_rel": 0.0},
         "model": {"control_hz": 50, "timestep": 0.004, "friction_cone": "pyramidal", "solver_steps": 4, "solver_ls_steps": 8,
                   "impratio": 1.0, "contacts": "all", "act_delay_ms": None, "ik_mode": "params", "ik_rhythm": False, "ik_lag": 0.25, "ik_lag_gain": 1.0, "ik_average": False, "ik_paw_range_cm": 2.0,
                   "ik_march": False, "ik_leg_clocks": 0.0, "ik_air_time": False, "ik_loop": False, "ik_loop_rate_s": 0.5, "ik_step_range_cm": 0.0, "ik_paw_rate_s": 0.15, "ik_swing_h_cm": [1.5, 2.0], "ik_level": False,
                   "servo_strength_rand": 0.0, "tilt_bias_deg": 0.0, "tilt_noise_deg": 0.0, "gyro_noise": 0.0}}


def _newer_keys(cfg, ref):
    assert ref["terrain"]["enabled"] is False
    for section, keys in NEWER.items():
        for key, val in keys.items():
            assert key not in cfg[section] and ref[section].pop(key) == val, key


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
    _newer_keys(cfg, ref)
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
    _newer_keys(cfg, ref)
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
    _newer_keys(cfg, ref)
    _brax_noise(cfg, ref)
    for key in ("reward", "command", "model", "ppo", "network", "symmetry", "early_stop"):
        assert cfg[key] == ref[key], key


def test_pretrained_small_step_config_matches_the_yaml():
    cfg = json.load(open(os.path.join(ROOT, "pretrained", "bittle_step_64_48_32", "config.json")))
    ref = config.build(os.path.join(ROOT, "configs", "bittle_step_64_48_32.yaml"))
    _newer_keys(cfg, ref)
    for key in ("reward", "command", "model", "ppo", "network", "symmetry", "early_stop"):
        assert cfg[key] == ref[key], key
    assert (cfg["network"]["policy_layers"], cfg["ppo"]["seed"]) == ([64, 48, 32], 4)
