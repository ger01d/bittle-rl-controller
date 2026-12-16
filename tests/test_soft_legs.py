"""Soft upper legs and the sideways weight offset (config section `model`)."""
import jax
import jax.numpy as jp
import mujoco
import numpy as np
import pytest

from bittle_rl_controller import config, physics
from bittle_rl_controller.env import make_env

SOFT = dict(config.DEFAULTS["model"], leg_flex_stiffness=3.0)


@pytest.fixture(scope="module")
def soft_xml(tmp_path_factory):
    p = tmp_path_factory.mktemp("soft") / "bittle.xml"
    p.write_text(physics.build_model_xml(SOFT))
    return str(p)


def _paw_shift_mm(model_cfg, force_n):
    """Sideways movement of an extended leg's paw under a sideways force, body held."""
    m = mujoco.MjModel.from_xml_string(physics.build_model_xml(model_cfg))
    d = mujoco.MjData(m)
    m.opt.gravity[:] = 0
    b = m.body("body").id
    m.body_mass[b], m.body_inertia[b] = 1e6, 1e6               # held in place
    # extended leg pointing down: hip -> knee -> paw in one line
    q1, q2 = np.radians(90.0), 0.0                             # ik_gait_gen angles: x forward, down positive
    pose = dict(zip(physics.JOINT_NAMES, [q1 - np.pi / 2, q2 + np.pi / 2] * 4))
    physics.set_pose(m, d, pose)
    d.qpos[2] = 0.5
    site, body = m.site("site_paw_LF").id, m.body("lowleg1").id
    mujoco.mj_forward(m, d)
    start, hip = d.site_xpos[site].copy(), d.xanchor[m.joint("joint_left_upper_arm").id].copy()
    for _ in range(400):
        d.qfrc_applied[:] = 0
        mujoco.mj_applyFT(m, d, np.array([0.0, force_n, 0.0]), np.zeros(3), d.site_xpos[site], body, d.qfrc_applied)
        mujoco.mj_step(m, d)
    mujoco.mj_forward(m, d)
    return (d.site_xpos[site] - start)[1] * 1000, np.linalg.norm((start - hip)[[0, 2]]) * 1000


def test_one_newton_moves_the_extended_paw_3_mm():
    shift, length = _paw_shift_mm(SOFT, 1.0)
    assert length == pytest.approx(95, abs=2)                  # the leg really is extended
    assert shift == pytest.approx(3.0, abs=0.15)
    assert _paw_shift_mm(SOFT, -1.0)[0] == pytest.approx(-shift, abs=0.1)    # the paw sits 17.5 mm to the side
    assert abs(_paw_shift_mm(config.DEFAULTS["model"], 1.0)[0]) < 0.01    # rigid legs


def test_play_is_free_up_to_the_stops():
    play = dict(config.DEFAULTS["model"], leg_play_deg=1.0)
    small, large = _paw_shift_mm(play, 0.05)[0], _paw_shift_mm(play, 0.5)[0]
    assert small == pytest.approx(95 * np.radians(1.0), abs=0.3) and large == pytest.approx(small, abs=0.4)


def test_servo_joints_are_found_by_name(soft_xml):
    """The passive joints sit between the servo joints; pose, observation and firmware constants do not care."""
    from bittle_rl_controller.export import firmware_constants
    mdl = config.DEFAULTS["model"]
    soft = make_env(config.DEFAULTS, xml_path=soft_xml)
    rigid = make_env(config.DEFAULTS)
    assert soft.sys.nv == rigid.sys.nv + 4 and soft.observation_size == rigid.observation_size
    a, b = soft.reset(jax.random.PRNGKey(0)), rigid.reset(jax.random.PRNGKey(0))
    np.testing.assert_allclose(a.obs["state"], b.obs["state"], atol=1e-6)
    np.testing.assert_allclose(a.pipeline_state.site_xpos, b.pipeline_state.site_xpos, atol=1e-6)
    fa = firmware_constants(soft_xml, mdl["default_pose_deg"], mdl["joint_range_deg"])
    fb = firmware_constants(physics.MODEL_XML, mdl["default_pose_deg"], mdl["joint_range_deg"])
    for k in fa:
        np.testing.assert_allclose(fa[k], fb[k], rtol=1e-6, err_msg=k)


def _com_y_mm(env, sys):
    from brax.mjx import pipeline
    ps = pipeline.init(sys, jp.array(env.sys.qpos0), jp.zeros(env.sys.qd_size()))
    mass = np.asarray(sys.body_mass)
    return float((np.asarray(ps.xipos)[:, 1] * mass).sum() / mass.sum() * 1000)


def test_weight_offset_moves_the_whole_robot():
    env = make_env(config.DEFAULTS, weight_offset_mm=4.0)
    assert _com_y_mm(env, env.sys) == pytest.approx(4.0, abs=0.01)
    assert _com_y_mm(env, env._shift_weight(-6.0)) == pytest.approx(-2.0, abs=0.01)
    assert _com_y_mm(env, make_env(config.DEFAULTS).sys) == pytest.approx(0.0, abs=0.01)


def test_random_weight_offset_changes_per_episode_only():
    from brax.envs.wrappers import training as wrappers
    env = wrappers.wrap(make_env(config.DEFAULTS, weight_offset_rand_mm=4.0), episode_length=6, action_repeat=1)
    s = env.reset(jax.random.split(jax.random.PRNGKey(1), 64))
    step, seen = jax.jit(env.step), []
    for _ in range(12):
        s = step(s, jp.zeros((64, 13)))
        seen.append(np.asarray(s.info["weight_mm"]))
    seen = np.array(seen)
    assert (seen[:6] == seen[0]).all() and (seen[6:] == seen[6]).all()
    assert (seen[0] != seen[6]).all()
    assert np.abs(seen).max() <= 4.0 and np.abs(seen).max() > 3.0 and abs(seen.mean()) < 1.0


def test_imu_zero_error_is_seen_by_the_policy():
    """Roll + = right side down, as on the robot."""
    q = np.asarray(make_env(config.DEFAULTS, imu_roll_deg=2.0).reset(jax.random.PRNGKey(0)).obs["state"][:4])
    p = np.asarray(make_env(config.DEFAULTS).reset(jax.random.PRNGKey(0)).obs["state"][:4])
    def roll(q):
        return np.degrees(np.arctan2(2 * (q[0] * q[1] + q[2] * q[3]), 1 - 2 * (q[1] ** 2 + q[2] ** 2)))
    assert roll(q) - roll(p) == pytest.approx(2.0, abs=0.05)
