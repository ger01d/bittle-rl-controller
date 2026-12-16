"""Higher steps (command.lift_max_cm, the R2 trigger): geometry, priority of the body height, env
bookkeeping, mirror map."""
import os

import jax
import jax.numpy as jp
import numpy as np
import pytest

from bittle_rl_controller import config, ik_gait_gen as G
from bittle_rl_controller.env import BittleEnv, make_env
from bittle_rl_controller.symmetry import mirror_policy_obs

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
LIFT_MAX, DROP_MAX = 1.75, 1.4
STEP = LIFT_MAX * 0.02 / G.LIFT_RATE_S


@pytest.fixture(scope="module")
def cfg():
    return config.build(os.path.join(ROOT, "configs", "bittle_step.yaml"))


def rollout(env, n, seed=0):
    def body(s, _):
        m = env.step(s, jp.zeros(13))
        ps = m.pipeline_state
        return m, (s.obs["state"], m.info["drop"], m.info["lift"], ps.site_xpos[env._paw_site_ids, 2])
    s0 = env.reset(jax.random.PRNGKey(seed))
    _, out = jax.jit(lambda s: jax.lax.scan(body, s, None, length=n))(s0)
    return [np.asarray(v) for v in out]


def test_config_limits(cfg):
    assert (cfg["command"]["lift_max_cm"], cfg["command"]["drop_max_cm"]) == (LIFT_MAX, DROP_MAX)


def test_swing_heights():
    p = G.feedforward_params(0.1, 0.0)
    np.testing.assert_allclose(G.swing_heights(p, 0.0), G.swing_heights(p))
    np.testing.assert_allclose(G.swing_heights(p, 1.0), [1.5, 1.5, 2.7, 2.7], atol=1e-6)
    np.testing.assert_allclose(G.swing_heights(p, 2.0), [2.5, 2.5, 2.7, 2.7], atol=1e-6)     # rear: capped
    # the policy can balance front against rear, but not cancel the lift
    low = G.params_ff_residual(0.1, 0.0, -jp.ones(9))
    np.testing.assert_allclose(G.swing_heights(low, 2.0), [2.0, 2.0, 2.25, 2.25], atol=1e-6)


def test_only_the_swing_changes():
    """The planted paws stay where they are; the peak of the swing is higher by the lift."""
    cx, ch = G.stance_centres(config.DEFAULTS["model"]["default_pose_deg"])
    p = jp.array([2.0] * 4 + [0.5, 1.0, 1.5, 0.25, 0.25])

    def paw(phase, lift):
        deg = np.asarray(G.joint_deg(phase, p, jp.asarray(cx), jp.asarray(ch), jp.zeros(4), lift))
        return np.array([G.leg_xh(deg[2 * k], deg[2 * k + 1]) for k in range(4)])
    for phase in (0.3, 0.6, 0.9):
        np.testing.assert_allclose(paw(phase, 2.0), paw(phase, 0.0), atol=1e-4)
    np.testing.assert_allclose(paw(0.125, 0.0)[:, 1] - paw(0.125, 2.0)[:, 1], [2.0, 2.0, 1.5, 1.5], atol=1e-3)


def test_needs_the_body_height():
    with pytest.raises(ValueError):
        BittleEnv(cmd_lift_max_cm=2.0)
    with pytest.raises(ValueError):
        BittleEnv(cmd_drop_max_cm=2.0, cmd_schedule=[(0.0, 0.1, 0.0, 0.0, 1.0)])


def test_obs_rate_limit_and_paw_height(cfg):
    env = make_env(cfg, cmd_schedule=[(0.0, 0.10, 0.0, 0.0, 0.0), (2.5, 0.10, 0.0, 0.0, LIFT_MAX)])
    assert env.observation_size == {"state": 41, "privileged_state": 84}
    obs, _, lift, paw = rollout(env, 260)
    assert np.abs(np.diff(lift)).max() <= STEP + 1e-5 and lift[-1] == LIFT_MAX
    np.testing.assert_allclose(obs[1:, 38], lift[:-1] / LIFT_MAX, atol=1e-6)      # obs = applied lift
    np.testing.assert_allclose(obs[:, 39], 1.0, atol=1e-6)                        # command stays last
    gain = (paw[150:].max(0) - paw[25:125].max(0)) * 100
    # gait without a policy: the body sways, so the rear (2.0 -> 2.7 cm, capped) gains less than it is told
    assert (gain[:2] > 1.5).all() and (gain[2:] > 0.1).all(), gain


def test_body_height_has_priority(cfg):
    """Both triggers held: the lift fades out while the body goes down, and comes back only after it is up."""
    env = make_env(cfg, cmd_schedule=[(0.0, 0.05, 0.0, 0.0, LIFT_MAX), (1.0, 0.05, 0.0, DROP_MAX, LIFT_MAX),
                                      (2.0, 0.05, 0.0, 0.0, LIFT_MAX)])
    _, drop, lift, _ = rollout(env, 150)
    assert lift[40] == LIFT_MAX and drop[40] == 0
    assert lift[80] == 0 and drop[80] == DROP_MAX
    assert (np.diff(lift)[drop[1:] > 0] <= 0).all()                               # lowered: never rising
    assert lift[-1] == LIFT_MAX and drop[-1] == 0
    low = make_env(cfg, cmd_schedule=[(0.0, 0.05, 0.0, 1.0, LIFT_MAX)])
    assert float(low.reset(jax.random.PRNGKey(0)).info["lift"]) == 0.0


def test_sampling_and_auto_reset(cfg):
    env = make_env(cfg)
    d = np.asarray(jax.vmap(env._sample_lift)(jax.random.split(jax.random.PRNGKey(0), 20000)))
    c = cfg["command"]
    assert (d == 0).mean() == pytest.approx(c["p_lift_zero"], abs=0.02)
    assert (d == LIFT_MAX).mean() == pytest.approx(c["p_lift_full"], abs=0.02)
    assert d.min() >= 0 and d.max() <= LIFT_MAX

    from brax.envs.wrappers import training as wrappers
    env = wrappers.wrap(env, episode_length=20, action_repeat=1)
    s = env.reset(jax.random.split(jax.random.PRNGKey(1), 16))
    first = np.asarray(s.obs["state"])
    assert ((first[:, 37] == 0) | (first[:, 38] == 0)).all() and (first[:, 38] > 0).any()
    step = jax.jit(env.step)
    for _ in range(20):
        s = step(s, jp.zeros((16, 13)))
    np.testing.assert_allclose(s.obs["state"], first, atol=1e-6)                  # brax restores the first obs
    s = step(s, jp.zeros((16, 13)))
    assert np.abs(np.asarray(s.info["lift"]) - first[:, 38] * LIFT_MAX).max() <= STEP + 1e-5


def test_mirror_map_with_lift():
    o = np.random.default_rng(0).normal(size=(5, 41)).astype(np.float32)
    m = np.asarray(mirror_policy_obs(o))
    np.testing.assert_allclose(mirror_policy_obs(m), o)
    np.testing.assert_allclose(m[:, 37:], o[:, 37:] * [1, 1, 1, -1])              # drop, lift, speed, yaw rate
    np.testing.assert_allclose(m[:, :38], np.asarray(mirror_policy_obs(np.delete(o, 38, 1)))[:, :38])
