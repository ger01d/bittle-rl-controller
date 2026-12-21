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
    return config.build(os.path.join(ROOT, "configs", "bittle_step.yaml"), ["model.ik_lean=0"])   # the R2 layer, 41 inputs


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
    assert env.observation_size == {"state": 41, "privileged_state": 86}            # + 2: centre of gravity
    obs, _, lift, paw = rollout(env, 260)
    assert np.abs(np.diff(lift)).max() <= STEP + 1e-5 and lift[-1] == LIFT_MAX
    np.testing.assert_allclose(obs[1:, 38], lift[:-1] / LIFT_MAX, atol=1e-6)      # obs = applied lift
    np.testing.assert_allclose(obs[:, 39], 1.0, atol=1e-6)                        # command stays last
    gain = (paw[150:].max(0) - paw[25:125].max(0)) * 100
    # gait without a policy: the body sways, so the rear (2.0 -> 2.7 cm, capped) gains less than it is told
    assert (gain[:2] > 1.2).all() and (gain[2:] > 0.1).all(), gain     # measured servo model: front ~1.3-1.4 cm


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


def test_lift_speed_narrows_like_the_stick():
    """At lift 0 the speed stays; at full lift 0.03 .. 0.20 becomes 0.05 .. 0.12; linear in between,
    curvature kept, backward untouched."""
    def f(vx, lift, yaw=0.0):
        return np.asarray(G.lift_speed(jp.array([vx, yaw]), lift, LIFT_MAX, (0.03, 0.20), (0.05, 0.12)))
    for vx in (0.03, 0.1, 0.2):
        np.testing.assert_allclose(f(vx, 0.0)[0], vx, atol=1e-7)
    np.testing.assert_allclose([f(0.03, LIFT_MAX)[0], f(0.20, LIFT_MAX)[0]], [0.05, 0.12], atol=1e-7)
    np.testing.assert_allclose(f(0.115, LIFT_MAX / 2)[0], (0.04 + 0.16) / 2, atol=1e-7)   # middle of 0.04 .. 0.16
    v, w = f(0.20, LIFT_MAX, yaw=0.20 * 2.0)
    np.testing.assert_allclose(w / v, 2.0, atol=1e-6)
    np.testing.assert_allclose(f(-0.1, LIFT_MAX, yaw=0.05), [-0.1, 0.05])


def test_lift_speed_matches_the_firmware_stick(tmp_path):
    """Firmware: vx = fwdMin + stick * (fwdMax - fwdMin) (pad_map.h), with fwdMin / fwdMax moving linearly with
    the applied lift (vxFwdMin / vxFwdMax in the .ino). Training samples vx = 0.03 + stick * 0.17.
    (Stick right at the dead zone edge = stand, so the scan starts one step above it.)"""
    import shutil
    import subprocess
    if shutil.which("g++") is None:
        pytest.skip("g++ not installed")
    src = tmp_path / "pad.cpp"
    src.write_text('#include <stdio.h>\n#include "pad_map.h"\nint main(){float vx,k;\n'
                   'for(int i=1;i<=10;i++) for(int j=0;j<=4;j++){float f=j/4.0f, ry=i/10.0f;\n'
                   'float y=PAD_DEADZONE+ry*(1-PAD_DEADZONE); int ay=-(int)lroundf(y*PAD_AXIS_FULL);\n'
                   'padToCommand(0, ay, vx, k, 0.20f+(0.12f-0.20f)*f, 0.20f, 0.03f+(0.05f-0.03f)*f);\n'
                   'printf("%g %g %g\\n", (double)ry, (double)f, (double)vx);}}\n')
    exe = str(tmp_path / "pad")
    subprocess.run(["g++", "-O2", "-I", os.path.join(ROOT, "firmware", "bittle_rl_dualshock"), "-o", exe, str(src)],
                   check=True)
    for line in subprocess.run([exe], capture_output=True, text=True, check=True).stdout.split("\n")[:-1]:
        ry, f, vx_fw = map(float, line.split())
        vx = G.lift_speed(jp.array([0.03 + ry * 0.17, 0.0]), f * LIFT_MAX, LIFT_MAX, (0.03, 0.20), (0.05, 0.12))[0]
        assert abs(float(vx) - vx_fw) < 2e-3, (ry, f, float(vx), vx_fw)     # stick axis is quantised to 1/512


def test_random_commands_follow_the_lift(cfg):
    """Training: forward commands lie in the range the applied lift allows; walking backward the lift goes to 0."""
    from brax.envs.wrappers import training as wrappers
    env = wrappers.wrap(make_env(cfg), episode_length=250, action_repeat=1)
    s = env.reset(jax.random.split(jax.random.PRNGKey(2), 512))
    step, obs = jax.jit(env.step), [np.asarray(s.obs["state"])]
    first = obs[0]
    assert (first[first[:, 39] < 0, 38] == 0).all() and (first[first[:, 39] > 0, 38] > 0).any()
    for _ in range(150):
        s = step(s, jp.zeros((512, 13)))
        obs.append(np.asarray(s.obs["state"]))
    obs = np.concatenate(obs)
    f, vx = obs[:, 38], obs[:, 39] * cfg["command"]["obs_scale"]
    fwd = vx > 0
    (lo, hi), (llo, lhi) = cfg["command"]["vx_range"], cfg["command"]["lift_vx_range"]
    assert (vx[fwd] >= lo + (llo - lo) * f[fwd] - 1e-5).all() and (vx[fwd] <= hi + (lhi - hi) * f[fwd] + 1e-5).all()
    assert vx[fwd & (f == 1.0)].max() <= lhi + 1e-5 and vx[fwd & (f == 1.0)].min() >= llo - 1e-5
    assert (f[fwd] == 1.0).any() and (f[~fwd] < 1.0).all()                      # full lift forward, never backward
    # an env walking backward for a while has no lift any more (falls by 1/15 per step from 1)
    traj = np.stack(np.split(obs, len(obs) // 512))                                # (t, env, obs)
    back = traj[..., 39] < 0
    long_back = back[16:] & np.stack([back[16 - k:len(back) - k] for k in range(1, 17)]).all(0)
    assert long_back.any() and (traj[16:, :, 38][long_back] == 0).all()


def test_schedules_are_used_as_given(cfg):
    """Evaluation / export: a schedule sets speed and lift directly (no narrowing, lift also backward)."""
    env = make_env(cfg, cmd_schedule=[(0.0, 0.03, 0.0, 0.0, LIFT_MAX), (1.5, -0.05, 0.0, 0.0, LIFT_MAX)])
    obs, _, lift, _ = rollout(env, 120)
    np.testing.assert_allclose(obs[20:70, 39], 0.3, atol=1e-6)
    assert lift[-1] == LIFT_MAX


def test_slow_power_leans_lifted_commands_to_the_slow_end():
    """command.lift_slow_power: at full lift ~70 % of uniform forward commands land in 0.03-0.05 m/s; without lift unchanged."""
    u = np.linspace(0.0, 1.0, 2001)
    vx = 0.03 + u * 0.17
    full = np.array([float(G.lift_speed(jp.array([v, 0.0]), LIFT_MAX, LIFT_MAX, (0.03, 0.20), (0.03, 0.08), 2.5)[0]) for v in vx])
    none = np.array([float(G.lift_speed(jp.array([v, 0.0]), 0.0, LIFT_MAX, (0.03, 0.20), (0.03, 0.08), 2.5)[0]) for v in vx])
    assert abs((full <= 0.05).mean() - 0.69) < 0.02 and full.min() >= 0.03 - 1e-6 and full.max() <= 0.08 + 1e-6
    np.testing.assert_allclose(none, vx, atol=1e-6)
