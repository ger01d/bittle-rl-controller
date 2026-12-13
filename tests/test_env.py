"""Env behaviour: sizes, commands, episode handling under brax's wrappers, reward terms."""
import jax
import jax.numpy as jp
import numpy as np
import pytest

from bittle_rl_controller import env as E
from bittle_rl_controller.config import DEFAULTS


@pytest.fixture(scope="module")
def env():
    return E.make_env(DEFAULTS)


def test_sizes(env):
    assert env.observation_size == {"state": 39, "privileged_state": 82}
    assert env.action_size == 13
    s = env.reset(jax.random.PRNGKey(0))
    assert s.obs["state"].shape == (39,) and s.obs["privileged_state"].shape == (82,)


def test_command_sampling_ranges(env):
    keys = jax.random.split(jax.random.PRNGKey(1), 4000)
    cmd = np.asarray(jax.vmap(env._sample_cmd)(keys))
    v, w = cmd[:, 0], cmd[:, 1]
    back = v < 0
    assert 0.25 < back.mean() < 0.35                                   # p_back 0.3
    assert v[~back].min() >= 0.03 - 1e-6 and v[~back].max() <= 0.20 + 1e-6
    assert v[back].min() >= -0.20 - 1e-6 and v[back].max() <= -0.03 + 1e-6
    kappa = w / v
    assert np.abs(kappa).max() <= 2.5 + 1e-5
    assert 0.2 < np.mean(np.abs(kappa) < 1e-9) < 0.3                   # p_straight 0.25
    assert np.mean(np.abs(kappa[back]) > 1e-9) > 0.6                   # curves also backward


def test_schedule_is_deterministic_and_piecewise():
    e = E.make_env(DEFAULTS, cmd_schedule=[(0.0, 0.10, 0.0), (1.0, -0.05, 2.0)])
    s = e.reset(jax.random.PRNGKey(0))
    np.testing.assert_allclose(np.asarray(s.info["cmd"]), [0.10, 0.0])
    step = jax.jit(e.step)
    a = jp.zeros(13)
    for _ in range(50):
        s = step(s, a)
    np.testing.assert_allclose(np.asarray(s.info["cmd"]), [-0.05, -0.10], atol=1e-7)
    np.testing.assert_allclose(np.asarray(s.obs["state"][37:39]), [-0.5, -0.4], atol=1e-6)


def test_episodes_restart_under_brax_wrappers(env):
    """brax's AutoResetWrapper resets only pipeline_state and obs; the env clears its own
    episode state (step counter, gait phase, swing statistics) at each episode start."""
    from brax.envs.wrappers import training as wrappers
    w = wrappers.wrap(env, episode_length=30, action_repeat=1)
    s = w.reset(jax.random.split(jax.random.PRNGKey(2), 2))
    step = jax.jit(w.step)
    a = jp.zeros((2, 13))
    counters = []
    for _ in range(65):
        s = step(s, a)
        counters.append(np.asarray(s.info["step_counter"]))
    counters = np.array(counters)
    assert counters[29].tolist() == [30, 30] and counters[30].tolist() == [1, 1]


def test_zero_action_walks_the_feedforward_gait():
    """Action 0 = the original gait scaled to the command: the robot moves in the commanded
    direction without any learned correction."""
    for v in (0.10, -0.06):
        e = E.make_env(DEFAULTS, cmd_schedule=[(0.0, v, 0.0)])
        s = e.reset(jax.random.PRNGKey(0))
        x0 = float(s.pipeline_state.xpos[e._body_id, 0])
        step = jax.jit(e.step)
        for _ in range(250):
            s = step(s, jp.zeros(13))
        speed = (float(s.pipeline_state.xpos[e._body_id, 0]) - x0) / 5.0
        assert np.sign(speed) == np.sign(v) and abs(speed) > 0.4 * abs(v), (v, speed)


def test_reward_terms():
    assert float(E.vel_tracking_reward(0.10, 0.10, 5.0)) == pytest.approx(5.0)
    assert float(E.vel_tracking_reward(0.0, 0.10, 5.0)) == 0.0
    assert float(E.vel_tracking_reward(-0.05, -0.10, 5.0)) == pytest.approx(2.5)     # sign-symmetric tent
    limit = np.radians(900.0)
    t = jp.zeros(8)
    assert float(E.slew_penalty(t + limit * 0.02 * 0.9, t, 0.02, limit, 1.0)) == 0.0
    assert float(E.slew_penalty(t.at[0].set(limit * 0.02 + 0.02), t, 0.02, limit, 1.0)) == pytest.approx(1.0, rel=1e-4)
    pen, yaw = E.heading_penalty(E.yaw_quat(0.2), 0.0, 50.0, 10.0)
    assert float(yaw) == pytest.approx(0.2, abs=1e-6) and float(pen) == pytest.approx(50 * 0.04, rel=1e-4)
    pen, _ = E.heading_penalty(E.yaw_quat(1.0), 0.0, 50.0, 10.0, yaw_clip=0.5)
    assert float(pen) == pytest.approx(50 * 0.25, rel=1e-4)
    assert float(E.terminal_reward(True, 3.0, 0.02, 20.0)) == -20.0
    assert float(E.terminal_reward(False, 3.0, 0.02, 20.0)) == pytest.approx(0.06)


def test_paw_contact_hysteresis():
    z = jp.array([0.005, 0.0085, 0.009, 0.007])
    c, air = E.paw_contact_hysteresis(z, jp.array([1.0, 1.0, 0.0, 1.0]), 0.008, 0.0085)
    np.testing.assert_allclose(np.asarray(air), [0.0, 1.0, 1.0, 0.0])
    np.testing.assert_allclose(np.asarray(c), 1.0 - np.asarray(air))
