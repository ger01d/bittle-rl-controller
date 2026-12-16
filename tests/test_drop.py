"""Body height command (command.drop_max_cm, the L2 trigger): geometry, env bookkeeping, mirror maps."""
import os

import jax
import jax.numpy as jp
import numpy as np
import pytest

from bittle_rl_controller import config, ik_gait_gen as G
from bittle_rl_controller.env import JOINT_MAX_DEG, BittleEnv, make_env
from bittle_rl_controller.symmetry import mirror_policy_obs

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DROP_MAX = 2.0


@pytest.fixture(scope="module")
def cfg():
    return config.build(os.path.join(ROOT, "configs", "bittle_crawl.yaml"))


def test_stance_and_limits():
    pose = config.DEFAULTS["model"]["default_pose_deg"]
    cx, ch = G.stance_centres(pose)
    np.testing.assert_allclose(G.stance_deg(cx, ch, 0.0), pose, atol=1e-3)
    for d in np.linspace(0, DROP_MAX, 9):
        deg = np.asarray(G.stance_deg(cx, ch, d))
        assert (deg < np.array(JOINT_MAX_DEG) - 3).all(), (d, deg)
        for k in range(4):                                    # every paw d cm closer to its joint
            assert G.leg_xh(deg[2 * k], deg[2 * k + 1])[1] == pytest.approx(ch[k] - d, abs=1e-3)


def test_off_is_the_baseline_feedforward():
    np.testing.assert_allclose(G.feedforward_params(0.1, 0.1, 0.0), G.feedforward_params(0.1, 0.1), atol=1e-7)
    with pytest.raises(ValueError):                           # a height command needs drop_max_cm
        BittleEnv(cmd_schedule=[(0.0, 0.1, 0.0, 1.0)])


def test_obs_rate_limit_and_body_height(cfg):
    env = make_env(cfg, cmd_schedule=[(0.0, 0.10, 0.0, 0.0), (1.0, 0.10, 0.0, DROP_MAX), (3.0, 0.10, 0.0, 0.0)])
    assert env.observation_size == {"state": 40, "privileged_state": 83}

    def body(s, _):
        n = env.step(s, jp.zeros(13))
        return n, (s.obs["state"], n.info["drop"], n.pipeline_state.xpos[env._body_id, 2])
    s0 = env.reset(jax.random.PRNGKey(0))
    _, (obs, drop, z) = jax.jit(lambda s: jax.lax.scan(body, s, None, length=200))(s0)
    drop, z, obs = np.asarray(drop), np.asarray(z) * 100, np.asarray(obs)
    assert np.abs(np.diff(drop)).max() <= DROP_MAX * 0.02 / G.DROP_RATE_S + 1e-5
    np.testing.assert_allclose(obs[1:, 37], drop[:-1] / DROP_MAX, atol=1e-6)      # obs = applied drop
    np.testing.assert_allclose(obs[:, 38], 1.0, atol=1e-6)                        # command stays last
    assert z[30:50].mean() - z[120:150].mean() == pytest.approx(DROP_MAX, abs=0.2)
    assert z[185:].mean() == pytest.approx(z[30:50].mean(), abs=0.2)              # and up again


def test_episode_starts_lowered_without_a_jump(cfg):
    env = make_env(cfg, cmd_schedule=[(0.0, 0.05, 0.0, DROP_MAX)])
    s = env.reset(jax.random.PRNGKey(0))
    assert float(s.info["drop"]) == DROP_MAX and float(s.obs["state"][37]) == 1.0
    z0 = float(s.pipeline_state.xpos[env._body_id, 2])
    step = jax.jit(env.step)
    for _ in range(15):
        s = step(s, jp.zeros(13))
        assert abs(float(s.pipeline_state.xpos[env._body_id, 2]) - z0) < 0.004
    assert not s.done


def test_sampling_shares(cfg):
    env = make_env(cfg)
    d = np.asarray(jax.vmap(env._sample_drop)(jax.random.split(jax.random.PRNGKey(0), 20000)))
    c = cfg["command"]
    assert (d == 0).mean() == pytest.approx(c["p_drop_zero"], abs=0.02)
    assert (d == DROP_MAX).mean() == pytest.approx(c["p_drop_full"], abs=0.02)
    assert d.min() >= 0 and d.max() <= DROP_MAX


def test_auto_reset_restores_the_start_height(cfg):
    """After a brax auto-reset the applied drop belongs to the restored first obs."""
    from brax.envs.wrappers import training as wrappers
    env = wrappers.wrap(make_env(cfg), episode_length=20, action_repeat=1)
    s = env.reset(jax.random.split(jax.random.PRNGKey(1), 4))
    first = np.asarray(s.obs["state"][:, 37]) * DROP_MAX
    step = jax.jit(env.step)
    for _ in range(20):
        s = step(s, jp.zeros((4, 13)))
    np.testing.assert_allclose(np.asarray(s.obs["state"][:, 37]) * DROP_MAX, first, atol=1e-6)
    s = step(s, jp.zeros((4, 13)))
    assert np.abs(np.asarray(s.info["drop"]) - first).max() <= DROP_MAX * 0.02 / G.DROP_RATE_S + 1e-5


def test_mirror_map_with_height():
    o = np.random.default_rng(0).normal(size=(5, 40)).astype(np.float32)
    m = np.asarray(mirror_policy_obs(o))
    np.testing.assert_allclose(mirror_policy_obs(m), o)
    np.testing.assert_allclose(m[:, 37:], o[:, 37:] * [1, 1, -1])                 # drop, speed, yaw rate
    np.testing.assert_allclose(m[:, :37], np.asarray(mirror_policy_obs(np.delete(o, 37, 1)))[:, :37])
