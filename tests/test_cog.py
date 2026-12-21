"""Varying centre of gravity (config model.cog_rand_mm)."""
import os

import jax
import jax.numpy as jp
import mujoco
import numpy as np

from bittle_rl_controller import config
from bittle_rl_controller.env import make_env

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CFG = config.build(os.path.join(ROOT, "configs", "bittle_balance.yaml"))


def _whole_robot_cog(sys):
    """Centre of gravity from the masses the physics really uses (brax may have merged bodies)."""
    m = sys.mj_model
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    mass, ipos = np.asarray(sys.body_mass), np.asarray(sys.body_ipos)
    world = np.array([d.xpos[b] + d.xmat[b].reshape(3, 3) @ ipos[b] for b in range(m.nbody)])
    return (mass[:, None] * world).sum(0) / mass.sum()


def test_the_whole_robot_moves_by_exactly_that_many_mm():
    env = make_env(CFG)
    move = 1000 * (_whole_robot_cog(env._shift_cog(jp.array([-3.0, 1.5]))) - _whole_robot_cog(env.sys))
    np.testing.assert_allclose(move, [-3.0, 1.5, 0.0], atol=1e-3)


def test_physics_feels_it():
    """Standing still, the floor carries the robot exactly where its centre of gravity is."""
    from brax.mjx import pipeline
    env = make_env(CFG)

    @jax.jit
    def carried_at_mm(mm):
        sys = env._shift_cog(mm)
        s = env.reset(jax.random.PRNGKey(0)).pipeline_state.replace(qvel=jp.zeros(env.sys.nv))
        ctrl = env._default_angles[env._actuator_from_joint]
        s, f = jax.lax.scan(lambda s, _: ((n := pipeline.step(sys, s, ctrl)), n.qfrc_constraint[:6]), s, None, length=500)
        f = f[-100:].mean(0)                                   # force and torque of the floor on the body
        return 1000 * jp.array([-f[4], f[3]]) / f[2], f[2]
    centre, weight = carried_at_mm(jp.zeros(2))
    moved, _ = carried_at_mm(jp.array([-4.0, 2.0]))
    assert abs(float(weight) - 0.249 * 9.81) < 0.05                # bittle.xml: 249 g, battery counted (brax merges it)
    np.testing.assert_allclose(np.asarray(moved - centre), [-4.0, 2.0], atol=0.4)


def test_drawn_once_per_episode_and_not_observed():
    from brax.envs.wrappers import training as wrappers
    env = wrappers.wrap(make_env(CFG), episode_length=8, action_repeat=1)
    s = env.reset(jax.random.split(jax.random.PRNGKey(1), 256))
    step, cog, priv = jax.jit(env.step), [], []
    for _ in range(16):
        s = step(s, jp.zeros((256, 13)))
        cog.append(np.asarray(s.info["cog_mm"]))
        priv.append(np.asarray(s.obs["privileged_state"]))
    cog = np.array(cog)
    assert (cog[:8] == cog[0]).all() and (cog[8:] == cog[8]).all() and (cog[0] != cog[8]).all()
    for i, limit in enumerate((4.0, 2.0)):
        assert 0.95 * limit < np.abs(cog[..., i]).max() <= limit and abs(cog[..., i].mean()) < 0.15 * limit
    assert s.obs["state"].shape == (256, 40)                   # same inputs as version 1.1
    # the critic knows it: last 2 values = offset / range, from the first step of the episode on (the last
    # step of an episode returns brax's restored reset obs, which has 0 there)
    for k in (0, 6, 8, 14):
        np.testing.assert_allclose(priv[k][:, -2:], cog[k] / [4.0, 2.0], atol=1e-6)
    np.testing.assert_array_equal(priv[15][:, -2:], 0.0)
    np.testing.assert_allclose(np.asarray(s.obs["privileged_state"][:, :40]), np.asarray(s.obs["state"]))
    assert make_env(CFG).observation_size == {"state": 40, "privileged_state": 85}
    assert "cog_mm" not in make_env(config.build(os.path.join(ROOT, "configs", "bittle_crawl.yaml"))).reset(jax.random.PRNGKey(0)).info
