"""Mirror maps of bittle_rl_controller/symmetry.py: involution, physics check, the loss wrapper."""
import jax
import jax.numpy as jp
import numpy as np
import pytest

from bittle_rl_controller import physics, symmetry
from bittle_rl_controller.config import DEFAULTS
from bittle_rl_controller.symmetry import JOINT_PERM, mirror_action, mirror_policy_obs


def test_mirror_maps_are_involutions():
    o = np.random.default_rng(0).normal(size=(5, 39)).astype(np.float32)
    a = np.random.default_rng(1).normal(size=(5, 13)).astype(np.float32)
    np.testing.assert_allclose(mirror_policy_obs(mirror_policy_obs(o)), o)
    np.testing.assert_allclose(mirror_action(mirror_action(a)), a)


def _mirror_q_qd(q, qd, js):
    q = np.array(q)
    qd = np.array(qd)
    q[1] *= -1                                   # base y
    q[4] *= -1
    q[6] *= -1                                   # quat x, z
    q[js:js + 8] = q[js:js + 8][JOINT_PERM]
    qd[1] *= -1                                  # linear vy
    qd[3] *= -1
    qd[5] *= -1                                  # angular wx, wz (pseudovector)
    qd[6:14] = qd[6:14][JOINT_PERM]
    return jp.array(q), jp.array(qd)


def test_mirror_maps_match_physics(tmp_path):
    """A state and its mirror image (the gait half a cycle later, mirrored command and actions)
    must give mirror-image observations and the same reward."""
    from brax.mjx import pipeline
    from bittle_rl_controller.env import make_env

    # The measured model has its centre of gravity 1.3 mm right: centre it. Grip 1.0: with 0.58 the paws slip,
    # and MuJoCo's pyramidal friction cone is not exactly mirror-symmetric for slipping contacts.
    xml = tmp_path / "bittle.xml"
    bat = DEFAULTS["model"]["battery_pos"]
    xml.write_text(physics.build_model_xml(dict(DEFAULTS["model"], battery_pos=[bat[0], 0.0, bat[2]], paw_friction=1.0,
                                                floor_friction=1.0)))
    env_a = make_env(DEFAULTS, xml_path=str(xml), cmd_schedule=[(0.0, 0.10, 1.5)])
    env_b = make_env(DEFAULTS, xml_path=str(xml), cmd_schedule=[(0.0, 0.10, -1.5)])
    s_a = env_a.reset(jax.random.PRNGKey(3))
    ps = s_a.pipeline_state
    q_m, qd_m = _mirror_q_qd(ps.q, ps.qd, 7)
    info_b = dict(s_a.info)
    info_b["ik_phase"] = jp.array(0.5)
    info_b["cmd"] = s_a.info["cmd"] * jp.array([1.0, -1.0])
    for k in ("prev_targets", "joint_norm", "fw_pos", "fw_vel", "joint_mean_ema", "joint_var_ema"):
        info_b[k] = s_a.info[k][JOINT_PERM]
    info_b["act_buf"] = s_a.info["act_buf"][:, JOINT_PERM]
    s_b = s_a.replace(pipeline_state=pipeline.init(env_b.sys, q_m, qd_m), info=info_b)
    step_a, step_b = jax.jit(env_a.step), jax.jit(env_b.step)
    acts = jax.random.uniform(jax.random.PRNGKey(4), (8, 13), minval=-0.6, maxval=0.6)
    worst = 0.0
    for a in acts:
        s_a = step_a(s_a, a)
        s_b = step_b(s_b, mirror_action(a))
        oa, ob = np.asarray(s_a.obs["state"]), np.asarray(s_b.obs["state"])
        worst = max(worst, float(np.abs(mirror_policy_obs(oa) - ob).max()))
    assert worst < 2e-3, worst
    assert float(s_a.reward) == pytest.approx(float(s_b.reward), abs=1e-3)


def test_symmetry_loss_zero_for_symmetric_policy():
    def sym_policy(_n, _p, obs):                  # mu(o) = f(o) + P f(M o) is equivariant
        o = obs["state"]
        f = lambda x: jp.tanh(x[..., 6:19] * 2.0 + x[..., 1:2])  # noqa: E731
        mu = f(o) + mirror_action(f(mirror_policy_obs(o)))
        return jp.concatenate([mu, jp.zeros_like(mu)], -1)

    def asym_policy(_n, _p, obs):
        mu = obs["state"][..., 6:19] + jp.eye(13)[0]
        return jp.concatenate([mu, jp.zeros_like(mu)], -1)
    obs = {"state": jp.array(np.random.default_rng(2).normal(size=(7, 39)), jp.float32),
           "privileged_state": jp.zeros((7, 82))}
    assert float(symmetry.symmetry_loss(sym_policy, None, None, obs)) < 1e-10
    assert float(symmetry.symmetry_loss(asym_policy, None, None, obs)) > 0.1


def test_install_adds_weighted_term_and_uninstall_restores():
    from brax.training.agents.ppo import losses as ppo_losses
    original = ppo_losses.compute_ppo_loss

    class Net:
        class policy_network:
            @staticmethod
            def apply(_n, _p, obs):
                mu = obs["state"][..., 6:19] + 1.0
                return jp.concatenate([mu, jp.zeros_like(mu)], -1)

    class Params:
        policy = None

    class Data:
        observation = {"state": jp.ones((3, 39)), "privileged_state": jp.zeros((3, 82))}

    ppo_losses.compute_ppo_loss = lambda *a, **k: (jp.array(1.0), {"policy_loss": 0.5})
    try:
        symmetry.install(2.0)
        loss, m = ppo_losses.compute_ppo_loss(Params(), None, Data(), None, Net())
        l_sym = symmetry.symmetry_loss(Net.policy_network.apply, None, None, Data.observation)
        assert float(loss) == pytest.approx(1.0 + 2.0 * float(l_sym))
        assert float(m["sym_loss"]) == pytest.approx(float(l_sym))
        symmetry.uninstall()
        assert ppo_losses.compute_ppo_loss()[0] == 1.0
    finally:
        symmetry.uninstall()
        ppo_losses.compute_ppo_loss = original


def test_layout_maps_reproduce_the_old_maps_and_flip_the_sideways_lean():
    for n, drop, lift in ((39, False, False), (40, True, False), (41, True, True)):
        perm, sign, aperm, asign = symmetry.layout_maps(9, drop, lift)
        ref_perm, ref_sign = symmetry._OBS_MAPS[n]
        assert np.array_equal(perm, ref_perm) and np.array_equal(sign, ref_sign)
        assert np.array_equal(aperm, symmetry.ACT_PERM) and (asign == 1).all()
    maps = symmetry.layout_maps(11, True, True)
    o = np.random.default_rng(0).normal(size=(5, 43)).astype(np.float32)
    a = np.random.default_rng(1).normal(size=(5, 15)).astype(np.float32)
    np.testing.assert_allclose(mirror_policy_obs(mirror_policy_obs(o, maps), maps), o)
    np.testing.assert_allclose(mirror_action(mirror_action(a, maps), maps), a)
    m = mirror_action(a, maps)
    np.testing.assert_allclose(m[:, 9], a[:, 9])          # lean forward stays
    np.testing.assert_allclose(m[:, 10], -a[:, 10])       # lean sideways: the other side
    mo = mirror_policy_obs(o, maps)
    np.testing.assert_allclose(mo[:, 32], -o[:, 32])      # its observation too
    np.testing.assert_allclose(mo[:, [33, 34]], -o[:, [33, 34]])   # phase sin / cos after the 11 parameters
