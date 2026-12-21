"""Physics invariants of bittle_rl_controller/model/bittle.xml (plain MuJoCo, no JAX)."""
import os

import mujoco
import numpy as np
import pytest

from bittle_rl_controller import physics
from bittle_rl_controller.config import DEFAULTS

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

# Weighed by the user (grams), 2026-12-20: Bittle 249 g, battery 58 g, servos 14 g each
SERVO = 14.0
EXPECTED_BODY_MASS = {
    "body": 45.0 + 4 * SERVO,              # plastic + ESP32 board + 4 shoulder servos
    "battery": 58.0,
    "left_upper_arm": 5.0, "right_upper_arm": 5.0, "left_upper_leg": 5.0, "right_upper_leg": 5.0,
    "lowleg1": 17.5, "lowleg2": 17.5, "lowleg3": 17.5, "lowleg4": 17.5,  # knee servo + shin + paw
}
EXPECTED_TOTAL = 249.0


@pytest.fixture(scope="module")
def model():
    return physics.load()


@pytest.fixture(scope="module")
def stance(model):
    m, d = model
    return physics.stance(m, d, seconds=3.0)


def test_body_masses_match_weighed_parts(model):
    m, _ = model
    masses = {k: v * 1000 for k, v in physics.body_masses(m).items()}
    for name, grams in EXPECTED_BODY_MASS.items():
        assert masses[name] == pytest.approx(grams, abs=0.01), name
    assert sum(masses.values()) == pytest.approx(EXPECTED_TOTAL, abs=0.01)


def test_no_geom_gets_mass_from_density(model):
    """Every massive geom must state its mass: a forgotten `mass` silently uses density 1000."""
    m, _ = model
    spec = mujoco.MjSpec.from_file(physics.MODEL_XML)
    for g in spec.geoms:
        if g.type == mujoco.mjtGeom.mjGEOM_PLANE:
            continue
        has_mass = not np.isnan(g.mass) and g.mass >= 0
        assert has_mass and g.mass < 0.1, f"geom {g.name or '(unnamed)'} has mass {g.mass}"


def test_servo_blocks_do_not_collide(model):
    m, _ = model
    for g in range(m.ngeom):
        if m.geom(g).name.startswith("servo"):
            assert m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0


def test_no_self_collision_pairs(model):
    """Robot geoms may touch the floor but never each other."""
    m, _ = model
    floor = m.geom("floor").id
    robot = [g for g in range(m.ngeom) if g != floor]
    for i in robot:
        for j in robot:
            if i < j:
                collide = (m.geom_contype[i] & m.geom_conaffinity[j]) or (m.geom_contype[j] & m.geom_conaffinity[i])
                assert not collide, (m.geom(i).name, m.geom(j).name)


def test_stance_only_paws_touch_floor(stance):
    assert set(stance["contacts"]) == set(physics.PAW_GEOMS)


def test_stance_paws_rest_on_floor(stance):
    """No air cushion (old margin bug) and no deep sinking."""
    for name, z in stance["paw_bottom_z"].items():
        assert -0.0005 < z < 0.0005, f"{name} bottom at {z * 1000:.2f} mm"


def test_stance_is_upright_and_still(stance):
    assert stance["up_z"] > 0.999
    assert stance["base_xy_drift"] < 0.005
    assert 0.060 < stance["base_z"] < 0.070


def test_reset_height_close_to_settled_height(model, stance):
    """env.reset() starts from qpos0 with no settling: it must not start inside the floor."""
    m, _ = model
    start_z = m.qpos0[2]
    assert 0.0 <= start_z - stance["base_z"] < 0.002


def test_left_right_mirror(model):
    m, d = model
    for left, right in physics.MIRROR_PAIRS:
        bl, br = m.body(left).id, m.body(right).id
        assert m.body_mass[bl] == pytest.approx(m.body_mass[br])
        pl, pr = m.body_pos[bl], m.body_pos[br]
        assert pl == pytest.approx(pr * np.array([1, -1, 1]), abs=1e-9), (left, right)
    for side in ("LF", "LB"):
        mirror = {"LF": "RF", "LB": "RB"}[side]
        a, b = m.geom(f"servo_{side}").pos, m.geom(f"servo_{mirror}").pos
        assert a == pytest.approx(b * np.array([1, -1, 1]))


def test_config_model_section_rewrites_the_mjcf():
    """The defaults are the values in bittle.xml (file unchanged); other values are written in."""
    with open(physics.MODEL_XML) as f:
        assert physics.build_model_xml(DEFAULTS["model"]) == f.read()
    text = physics.build_model_xml(dict(DEFAULTS["model"], kp=8.0, battery_pos=[0.0, 0.0, -0.015]))
    assert 'kp="8.0"' in text and '<body name="battery" pos="0.0 0.0 -0.015">' in text


@pytest.mark.parametrize("cfg, run", [("bittle_walk", "bittle_walk"), ("bittle_crawl", "bittle_crawl"),
                                      ("bittle_step", "bittle_step")])
def test_configs_rebuild_the_model_of_the_pretrained_run(cfg, run):
    """bittle_walk.yaml pins the robot model of 1.0 / 1.1; bittle.xml is the one of bittle_step (2026-12-21)."""
    from bittle_rl_controller import config
    a = mujoco.MjModel.from_xml_string(physics.build_model_xml(config.build(os.path.join(ROOT, "configs", cfg + ".yaml"))["model"]))
    b = mujoco.MjModel.from_xml_path(os.path.join(ROOT, "pretrained", run, "snapshot", "bittle.xml"))
    for f in ("body_mass", "body_ipos", "body_iquat", "body_inertia", "dof_damping", "dof_armature", "dof_frictionloss",
              "actuator_gainprm", "actuator_biasprm", "actuator_forcerange", "geom_friction"):
        np.testing.assert_allclose(getattr(a, f), getattr(b, f), rtol=0, atol=1e-7, err_msg=f)


def test_servo_step_response_is_plausible():
    """Measured P1S model: a 30 deg step settles to 63 % within ~50 ms and peaks below ~1000 deg/s."""
    m, d = physics.load()
    r = physics.step_response(m, d, "joint_left_upper_arm", 30)
    assert 5 < r["t63_ms"] < 80 and 200 < r["peak_deg_s"] < 1200, r
