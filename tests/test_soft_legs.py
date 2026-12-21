"""Soft upper legs, paw friction and servo errors (config section `model`)."""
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
    mujoco.mj_setConst(m, d)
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


def test_soft_knee_bends_the_shin_sideways():
    knee = dict(config.DEFAULTS["model"], knee_flex_stiffness=1.0)
    shift = _paw_shift_mm(knee, 0.5)[0]
    assert shift == pytest.approx(1000 * 0.5 * 0.05 ** 2 / 1.0, abs=0.1)       # F L^2 / k, shin 50 mm
    both = _paw_shift_mm(dict(knee, leg_flex_stiffness=3.0), 0.5)[0]
    assert both == pytest.approx(shift + _paw_shift_mm(SOFT, 0.5)[0], abs=0.1)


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


def test_paw_friction_in_the_contact():
    """MuJoCo takes the higher value of paw and floor (0.58): look at the contacts, not at the file."""
    for value, expected in ((0.4, 0.58), (2.0, 2.0)):
        m = mujoco.MjModel.from_xml_string(physics.build_model_xml(dict(config.DEFAULTS["model"], paw_friction=value)))
        d = mujoco.MjData(m)
        physics.set_pose(m, d)
        for _ in range(50):
            mujoco.mj_step(m, d)
        assert d.ncon >= 4
        np.testing.assert_allclose([d.contact[i].friction[0] for i in range(d.ncon)], expected)


def test_servo_error_reaches_the_servo_but_not_the_policy():
    from brax.envs.wrappers import training as wrappers
    env = wrappers.wrap(make_env(config.DEFAULTS, servo_error_deg=3.0), episode_length=8, action_repeat=1)
    s = env.reset(jax.random.split(jax.random.PRNGKey(1), 64))
    step, err, info = jax.jit(env.step), [], []
    for _ in range(16):
        s = step(s, jp.zeros((64, 13)))
        err.append(np.degrees(np.asarray(s.info["servo_error"])))
        info.append((np.asarray(s.info["act_buf"]), np.asarray(s.pipeline_state.ctrl), np.asarray(s.obs["state"])[:, 6:14]))
    err = np.array(err)
    assert (err[:8] == err[0]).all() and (err[8:] == err[8]).all() and (err[0] != err[8]).all()    # per episode
    assert 2.5 < np.abs(err).max() <= 3.0 and abs(err.mean()) < 0.3
    # servo target = command of two steps ago (dead time) + error; the observation only holds the command
    a2j = np.asarray(env.unwrapped._actuator_from_joint)
    command = info[2][0][:, -1]
    np.testing.assert_allclose(info[4][1], (command + np.radians(err[0]))[:, a2j], atol=1e-5)
    base = env.unwrapped
    np.testing.assert_allclose(info[2][2], (command - np.asarray(base._default_angles)) / np.asarray(base._joint_range), atol=1e-5)


def test_soft_leg_model_swings_like_the_real_one():
    """Finger taps on the standing robot (2026-12-16): sideways 5-7 swings/s with a damping ratio of
    0.05-0.11. Model with the soft legs fitted to them (leg_flex 0.8 / 0.0005), own solver settings and time step."""
    import os
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
    import tap_test
    root = os.path.join(os.path.dirname(__file__), "..")
    cfg = config.build(os.path.join(root, "configs", "bittle_crawl.yaml"))
    m = mujoco.MjModel.from_xml_string(physics.build_model_xml(
        dict(cfg["model"], leg_flex_stiffness=0.8, leg_flex_damping=0.0005)))
    d = mujoco.MjData(m)
    physics.set_pose(m, d)
    b, dt, rows = m.body("body").id, m.opt.timestep, []
    for i in range(int(3.0 / dt)):
        t = i * dt - 1.7
        d.qfrc_applied[:] = 0
        if 0 <= t < 0.02:
            f = np.array([0.0, -2.0 * np.sin(np.pi * t / 0.02), 0.0])
            mujoco.mj_applyFT(m, d, f, np.zeros(3), d.xpos[b] + [0, 0, 0.005], b, d.qfrc_applied)
        mujoco.mj_step(m, d)
        if t > -0.2:
            rows.append([1, (t + 0.2) * 1e6, *np.degrees(d.qvel[3:6]), 0, 0, 1])
    r = tap_test.analyse(np.array(rows))[0]
    assert r["axis"] == "roll" and 5.0 < r["hz"] < 7.0 and 0.05 < r["zeta"] < 0.16, r


def test_model_masses_grip_and_centre_of_gravity():
    """bittle.xml: 249 g, grip 0.58 on floor and robot; cog_offset_mm moves the whole robot's centre of gravity as set."""
    mc = dict(config.DEFAULTS["model"], cog_offset_mm=[2.0, -1.0])
    m = mujoco.MjModel.from_xml_string(physics.build_model_xml(mc))
    ref = mujoco.MjModel.from_xml_string(physics.build_model_xml(dict(mc, cog_offset_mm=[0.0, 0.0], body_mass_g=101.0001)))
    assert abs(m.body_mass[1:].sum() - 0.249) < 1e-9 and abs(m.body("battery").mass[0] - 0.058) < 1e-12
    assert m.geom("floor").friction[0] == m.geom("body_box").friction[0] == m.geom("paw_LF").friction[0] == 0.58
    com = []
    for model in (m, ref):
        d = mujoco.MjData(model)
        mujoco.mj_forward(model, d)
        com.append(d.subtree_com[1].copy())
    np.testing.assert_allclose((com[0] - com[1])[:2] * 1000, mc["cog_offset_mm"], atol=0.01)
    assert abs(com[0][2] - com[1][2]) < 1e-6          # height unchanged (reference body 0.1 mg heavier)
