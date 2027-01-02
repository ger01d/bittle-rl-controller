"""Rough ground, paw corrections and 240 Hz (terrain.py, model.ik_mode "paws", configs/bittle_rough.yaml)."""
import os

import jax
import jax.numpy as jp
import numpy as np
import pytest

from bittle_rl_controller import config, export, ik_gait_gen, physics, symmetry
from bittle_rl_controller.env import make_env
from bittle_rl_controller.terrain import LEVELS, PAW_R, STAIRS, TREAD, Terrain

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _cfg(name="bittle_rough", **model):
    cfg = config.build(os.path.join(ROOT, "configs", name + ".yaml"))
    cfg["model"].update(model)
    return cfg


def _env(tmp_path, cfg, **kw):
    path = tmp_path / "bittle.xml"
    path.write_text(physics.build_model_xml(cfg["model"], terrain=cfg["terrain"]["enabled"],
                                            walls=cfg["terrain"]["walls"]))
    return make_env(cfg, xml_path=str(path), **kw)


@pytest.fixture(scope="module")
def terrain():
    return Terrain(config.DEFAULTS["terrain"])


def test_surface_heights(terrain):
    flat = Terrain.make()
    pts = jp.asarray(np.random.default_rng(0).uniform(-2, 2, (500, 2)), jp.float32)
    assert float(jp.abs(jax.vmap(lambda p: terrain.paw(flat, p))(pts)).max()) == 0.0
    hill = Terrain.make(np.tan(np.radians(10.0)), yaw=0.7, hill_at=(0.4, 1.4))
    z = jax.vmap(lambda p: terrain.smooth(hill, p))(pts)
    n = jax.vmap(lambda p: terrain.normal(hill, p))(pts)
    steep = np.degrees(np.arccos(np.asarray(n[:, 2])))
    assert np.percentile(steep, 90) == pytest.approx(10.0, abs=0.1) and steep.min() < 0.5       # slopes and flat parts
    assert 0.15 < float(z.max() - z.min()) < 0.20
    for kind in range(4):                              # full roughness: the highest point 1 cm, the paw sinks into no gap deeper
        rough = Terrain.make(rough=1.0, patch=kind * LEVELS + LEVELS - 1)
        z = np.asarray(jax.vmap(lambda p: terrain.paw(rough, p))(jp.asarray(np.random.default_rng(1).uniform(0, 1.44, (20000, 2)), jp.float32)))
        assert -1e-6 <= z.min() and 0.0085 < z.max() <= 0.0101


def test_planes_touch_the_paw_on_the_surface(terrain):
    g = Terrain.make(np.tan(np.radians(8.0)), 1.0, LEVELS - 1, yaw=0.3, hill_at=(0.5, 1.5))
    paws = jp.array([[0.05, 0.03, 0.0], [0.05, -0.03, 0.0], [-0.08, 0.03, 0.0], [-0.08, -0.03, 0.0]])
    z = jax.vmap(lambda p: terrain.paw(g, p))(paws[:, :2]) + PAW_R
    paws = paws.at[:, 2].set(z)                        # paw centres exactly where they touch
    pos, quat = terrain.planes(g, paws, jp.array([0.0, 0.0, 0.06]))
    w, x, y, zq = quat.T
    n = jp.stack([2 * (x * zq + w * y), 2 * (y * zq - w * x), 1 - 2 * (x * x + y * y)], axis=1)
    dist = jp.sum((paws - pos[:4]) * n[:4], axis=1) - PAW_R
    np.testing.assert_allclose(dist, 0.0, atol=1e-6)
    np.testing.assert_allclose(terrain.paw_height(g, paws), PAW_R, atol=1e-6)


def test_zero_corrections_are_the_gait_of_the_command(tmp_path):
    sched = [(0.0, 0.12, 1.0)]
    old, new = _cfg("bittle_step", ik_lean=0), _cfg("bittle_step", ik_mode="paws", ik_lean=0, ik_swing_h_cm=[0.5, 2.0])
    a, b = _env(tmp_path, old, cmd_schedule=sched), _env(tmp_path, new, cmd_schedule=sched)
    assert (a.action_size, b.action_size, b.observation_size["state"]) == (13, 12, 40)
    sa, sb = a.reset(jax.random.PRNGKey(0)), b.reset(jax.random.PRNGKey(0))
    step_a, step_b = jax.jit(a.step), jax.jit(b.step)
    for _ in range(25):
        sa, sb = step_a(sa, jp.zeros(13)), step_b(sb, jp.zeros(12))
        np.testing.assert_allclose(sa.info["prev_targets"], sb.info["prev_targets"], atol=1e-6)
    obs = np.asarray(sb.obs["state"])
    assert np.all(obs[22:30] == 0.0) and obs.shape == (40,)
    sb = step_b(sb, jp.zeros(12).at[4].set(1.0))       # raise the front left paw only
    moved = np.abs(np.asarray(sb.info["prev_targets"]) - np.asarray(step_a(sa, jp.zeros(13)).info["prev_targets"]))
    assert moved[:2].max() > 0.01 and moved[2:].max() < 1e-6


def test_swing_height_ends_at_the_same_lift():
    p = ik_gait_gen.feedforward_params(0.05, 0.0)
    new = [np.asarray(ik_gait_gen.paw_mode_heights(p, (1.5, 2.0), jp.asarray(x), 1.75)) for x in (0.0, 1.75)]
    np.testing.assert_allclose(new[0], [1.5, 1.5, 2.0, 2.0], atol=1e-6)
    np.testing.assert_allclose(new[1], ik_gait_gen.swing_heights(p, 1.75), atol=1e-6)


@pytest.mark.parametrize("name,steps,hold", [("bittle_rough", 2, 1), ("bittle_rough_50hz", 0, 5)])
def test_dead_time(tmp_path, name, steps, hold):
    """240 Hz: the servos get the target of two control steps ago; 50 Hz: at the end of a step they have the new one."""
    env = _env(tmp_path, _cfg(name), cmd_schedule=[(0.0, 0.15, 0.0)])
    assert env._hold_steps == hold and env.dt == pytest.approx(1 / 240 if hold == 1 else 0.02)
    s, step, targets = env.reset(jax.random.PRNGKey(0)), jax.jit(env.step), []
    for k in range(6):
        s = step(s, jp.full(12, 0.5))
        targets.append(np.asarray(s.info["prev_targets"]))
        if k >= steps:
            np.testing.assert_allclose(s.pipeline_state.ctrl, targets[k - steps][np.array([0, 2, 6, 4, 1, 3, 7, 5])], atol=1e-6)


@pytest.mark.parametrize("kind", ["", "loop", "clocks", "air"])
def test_paw_mirror_maps(kind, tmp_path):
    from brax.mjx import pipeline

    from test_symmetry import _mirror_q_qd
    loop, clocks = kind == "loop", kind in ("clocks", "air")
    n_act, n_obs = {"": (12, 40), "loop": (17, 45), "clocks": (12, 44), "air": (13, 45)}[kind]         # loop: with model.ik_rhythm
    maps = symmetry.paw_layout_maps(True, True, loop or kind == "air", loop, clocks)
    o = np.random.default_rng(0).normal(size=(5, n_obs)).astype(np.float32)
    a = np.random.default_rng(1).normal(size=(5, n_act)).astype(np.float32)
    np.testing.assert_allclose(symmetry.mirror_policy_obs(symmetry.mirror_policy_obs(o, maps), maps), o)
    np.testing.assert_allclose(symmetry.mirror_action(symmetry.mirror_action(a, maps), maps), a)
    cfg = _cfg("bittle_rough_50hz", battery_pos=[0.0056, 0.0, -0.015], paw_friction=1.0, floor_friction=1.0, cog_rand_mm=[0.0, 0.0])
    cfg["terrain"]["enabled"] = False
    cfg["model"].update(ik_loop=loop, ik_rhythm=loop, ik_leg_clocks=0.5 * clocks, ik_air_time=kind == "air", solver_steps=20, solver_ls_steps=30)      # the same contacts on both sides
    ea, eb = (_env(tmp_path, cfg, cmd_schedule=[(0.0, 0.10, k)]) for k in (1.5, -1.5))
    assert (ea.action_size, ea.observation_size["state"]) == (n_act, n_obs)
    sa = ea.reset(jax.random.PRNGKey(3))
    q, qd = _mirror_q_qd(sa.pipeline_state.q, sa.pipeline_state.qd, 7)
    info = dict(sa.info, ik_phase=jp.array(0.5), cmd=sa.info["cmd"] * jp.array([1.0, -1.0]))
    for k in ("prev_targets", "joint_norm", "fw_pos", "fw_vel", "joint_mean_ema", "joint_var_ema"):
        info[k] = sa.info[k][symmetry.JOINT_PERM]
    info["act_buf"] = sa.info["act_buf"][:, symmetry.JOINT_PERM]
    sb = sa.replace(pipeline_state=pipeline.init(eb.sys, q, qd), info=info)
    step_a, step_b = jax.jit(ea.step), jax.jit(eb.step)
    for act in jax.random.uniform(jax.random.PRNGKey(4), (8, n_act), minval=-0.6, maxval=0.6):
        sa, sb = step_a(sa, act), step_b(sb, symmetry.mirror_action(act, maps))
        np.testing.assert_allclose(symmetry.mirror_policy_obs(np.asarray(sa.obs["state"]), maps), sb.obs["state"], atol=2e-3)


def test_difficulty_follows_success(terrain):
    k = jax.random.PRNGKey(0)
    nxt = lambda level, fell, way: float(terrain.next_level(k, jp.array(level), jp.array(fell), jp.array(way), jp.array(1.0)))  # noqa: E731
    assert nxt(0.5, False, 0.9) == pytest.approx(0.6)
    assert nxt(0.5, True, 0.9) == pytest.approx(0.4)
    assert nxt(0.5, False, 0.2) == pytest.approx(0.4)
    assert nxt(0.5, False, 0.6) == pytest.approx(0.5)
    assert nxt(0.0, True, 0.0) == 0.0
    assert 0.0 <= nxt(0.95, False, 1.0) <= 1.0


def test_new_ground_every_episode(tmp_path):
    """With brax's training wrappers: other ground after a reset, and the robot starts on it, not in it."""
    from brax.envs.wrappers import training
    cfg = _cfg("bittle_rough_50hz")
    cfg["terrain"].update(shares=[0, 0, 0, 1], level_start=1.0)
    env = _env(tmp_path, cfg)
    w = training.wrap(env, episode_length=6, action_repeat=1)
    s, step, seen = w.reset(jax.random.split(jax.random.PRNGKey(0), 8)), jax.jit(w.step), []
    for k in range(19):
        s = step(s, jp.zeros((8, 12)))
        if k in (0, 6, 12, 18):                        # first step of an episode
            seen.append(np.asarray(s.info["ground"]["yaw"]))
            z = np.asarray(jax.vmap(env.paw_z)(s.pipeline_state, s.info))
            assert z.min() > PAW_R - 0.003 and z.max() < PAW_R + 0.02, z
            assert np.isfinite(np.asarray(s.obs["state"])).all() and np.abs(np.asarray(s.pipeline_state.qd)).max() < 30
    assert all((np.abs(a - b) > 1e-6).all() for a, b in zip(seen, seen[1:]))


def test_firmware_export_refuses(monkeypatch):
    from bittle_rl_controller import evaluate
    cfg = _cfg()
    monkeypatch.setattr(evaluate, "load_run", lambda *a, **k: (cfg, "", ""))
    with pytest.raises(ValueError, match="firmware can't run"):
        export.build_pack("x")


def test_left_and_right_paws_on_different_plates():
    """Paving with p_between_plates = 1: along a joint between a high and a low row, for the whole way."""
    cfg = dict(config.DEFAULTS["terrain"], bump_max_cm=2.0, p_between_plates=1.0, shares=[0, 0, 1, 0], grip=[0.3, 0.8])
    t = Terrain(cfg)
    g = jax.vmap(lambda k: t.sample(k, jp.array(1.0)))(jax.random.split(jax.random.PRNGKey(0), 3000))
    kind = np.asarray(g["patch"]) // LEVELS
    side = jp.array([[0.05, 0.0325], [0.05, -0.0325]])
    diff = np.asarray(jax.vmap(lambda one: jax.vmap(lambda x: t.paw(one, side[0] + jp.array([x, 0.0])) - t.paw(one, side[1] + jp.array([x, 0.0])))(
        jp.linspace(0.0, 1.0, 21)))(g))
    for k in (1, 3):
        d = np.abs(diff[kind == k])
        assert d.mean() > 0.008 and np.median(d) > 0.008, (k, d.mean())
    assert 0.3 <= float(g["grip"].min()) and float(g["grip"].max()) <= 0.8


def test_no_slope_too_slippery_to_stand_on():
    t = Terrain(dict(config.DEFAULTS["terrain"], slope_max_deg=20.0, grip=[0.3, 0.8], shares=[0, 1, 0, 1]))
    g = jax.vmap(lambda k: t.sample(k, jp.array(1.0)))(jax.random.split(jax.random.PRNGKey(1), 3000))
    assert float((g["slope"] / g["grip"]).max()) <= 0.6 + 1e-6
    assert np.degrees(np.arctan(float(g["slope"].max()))) == pytest.approx(20.0, abs=0.1)


def test_any_grip_on_easy_ground_too():
    """terrain.grip_any: the whole range at every difficulty; without it easy ground is never slippery."""
    lo = {}
    for any_ in (False, True):
        t = Terrain(dict(config.DEFAULTS["terrain"], slope_max_deg=20.0, grip=[0.15, 1.3], grip_any=any_))
        g = jax.vmap(lambda k: t.sample(k, jp.array(0.0)))(jax.random.split(jax.random.PRNGKey(2), 3000))
        lo[any_] = float(g["grip"].min())
        assert lo[any_] >= 0.15 and float(g["grip"].max()) <= 1.3 and float((g["slope"] / g["grip"]).max()) <= 0.6 + 1e-6
    assert lo[False] > 0.9 and lo[True] < 0.17


def test_changing_grip_servos_and_sensor(tmp_path):
    """The policy gets the disturbed tilt, the critic the true one; grip and servo strength change with the episode."""
    from brax.envs.wrappers import training
    cfg = _cfg("bittle_rough_hard", servo_strength_rand=0.15, tilt_bias_deg=1.5, tilt_noise_deg=0.3, gyro_noise=0.05)
    cfg["terrain"]["grip"] = [0.3, 0.8]
    env = _env(tmp_path, cfg)
    w = training.wrap(env, episode_length=5, action_repeat=1)
    s, step, strength, grip = w.reset(jax.random.split(jax.random.PRNGKey(0), 16)), jax.jit(w.step), [], []
    sizes = env.observation_size
    assert (s.obs["state"].shape[1], s.obs["privileged_state"].shape[1]) == (sizes["state"], sizes["privileged_state"]) == (40, 94)
    for k in range(9):
        s = step(s, jp.zeros((16, 12)))
        if k in (1, 6):                                # in two different episodes
            pol, crit = np.asarray(s.obs["state"]), np.asarray(s.obs["privileged_state"])
            np.testing.assert_array_equal(pol[:, 6:], crit[:, 6:40])
            off = np.degrees(2 * np.abs(pol[:, 1:3] - crit[:, 1:3]))
            assert 0.2 < off.mean() < 2.0 and off.max() < 4.0
            strength.append(np.asarray(s.info["real"]["strength"]))
            grip.append(np.asarray(s.info["ground"]["grip"]))
    for v, lo, hi in ((strength, 0.85, 1.15), (grip, 0.3, 0.8)):
        assert all((x >= lo - 1e-6).all() and (x <= hi + 1e-6).all() for x in v) and np.ptp(v[0]) > 0.05
        assert (np.abs(v[0] - v[1]) > 1e-6).any()


def test_grip_on_a_slope():
    """The walk without a policy up a slope of 12 degrees: the solver settings of bittle_rough_hard against a fine calculation."""
    import mujoco

    def speed(cfg_model, **opt):
        m = mujoco.MjModel.from_xml_string(physics.build_model_xml(cfg_model))
        for k, v in opt.items():
            setattr(m.opt, k, v)
        a = np.radians(12.0)
        m.opt.gravity[:] = [-9.81 * np.sin(a), 0.0, -9.81 * np.cos(a)]
        d = mujoco.MjData(m)
        q = [m.joint(n).qposadr[0] for n in physics.JOINT_NAMES]
        ctrl = [int(np.where(m.actuator_trnid[:, 0] == m.joint(n).id)[0][0]) for n in physics.JOINT_NAMES]
        d.qpos[q] = np.radians(physics.STAND_POSE_DEG)
        cx, ch = ik_gait_gen.stance_centres(physics.STAND_POSE_DEG)
        p = np.asarray(ik_gait_gen.feedforward_params(0.10, 0.0))
        phase, start = 0.0, None
        targets = jax.jit(lambda ph, k: ik_gait_gen.joint_deg(ph, jp.asarray(p).at[:4].multiply(k), cx, ch, ik_gait_gen.gait_offsets(1.0, 0.25),
                                                              heights=k * jp.array([1.5, 1.5, 2.0, 2.0])))
        for i in range(200):
            phase = (phase + 0.02 / p[6]) % 1.0
            d.ctrl[ctrl] = np.radians(np.asarray(targets(phase, min(1.0, i / 20))))
            for _ in range(int(round(0.02 / m.opt.timestep))):
                mujoco.mj_step(m, d)
            if i == 50:
                start = d.qpos[0]
        return 100 * (d.qpos[0] - start) / (149 * 0.02)
    base = config.DEFAULTS["model"]
    fine = speed(base, timestep=0.0005, iterations=50, ls_iterations=50, cone=1, impratio=20.0)
    assert abs(speed(_cfg("bittle_rough_hard")["model"]) - fine) < 1.5
    assert speed(base) < fine - 2.0                    # what the old settings do: far too slippery


def test_only_the_legs_touch_the_ground():
    import mujoco
    m = mujoco.MjModel.from_xml_string(physics.build_model_xml(_cfg("bittle_rough_hard")["model"], terrain=True))
    assert (m.opt.timestep, m.opt.cone, m.opt.iterations) == (0.002, 0, 4)
    on = [(m.geom(i).name, m.body(int(m.geom_bodyid[i])).name) for i in range(m.ngeom) if m.geom_bodyid[i] and (m.geom_contype[i] or m.geom_conaffinity[i])]
    assert len(on) == 8 and all(b.startswith("lowleg") for _, b in on)


def test_ducking_costs_and_a_single_short_leg_hardly_does(tmp_path):
    """reward.fac_body_height: all paws up = the body lower. The same steps with and without the penalty."""
    cost = {}
    for name, act in (("all", jp.zeros(12).at[4:8].set(1.0)), ("one", jp.zeros(12).at[4].set(1.0))):
        total = []
        for fac in (0.0, 2.0):
            cfg = _cfg("bittle_rough_50hz")
            cfg["reward"]["fac_body_height"] = fac
            env = _env(tmp_path, cfg, cmd_schedule=[(0.0, 0.1, 0.0)], ground=Terrain.make())
            s, step = env.reset(jax.random.PRNGKey(0)), jax.jit(env.step)
            for _ in range(12):
                s = step(s, act)
            total.append(float(s.reward))
        cost[name] = (total[0] - total[1]) / env.dt
    assert cost["all"] == pytest.approx(2.0 * 2.0 ** 2, rel=0.01)         # 2 cm lower
    assert cost["one"] == pytest.approx(cost["all"] / 16, rel=0.02)


def test_solver_settings_reach_the_model():
    import mujoco
    cfg = _cfg("bittle_rough_hard", friction_cone="elliptic", solver_steps=6, solver_ls_steps=20, impratio=2.0)
    o = mujoco.MjModel.from_xml_string(physics.build_model_xml(cfg["model"])).opt
    assert (o.cone, o.iterations, o.ls_iterations, o.impratio) == (1, 6, 20, 2.0)


# ---------------------------------------------------------------- terrain.walls
@pytest.fixture(scope="module")
def solid():
    return Terrain(dict(config.DEFAULTS["terrain"], walls=True, bump_max_cm=2.0))


def _stairs(**kw):
    return Terrain.make(rough=1.0, patch=STAIRS * LEVELS + LEVELS - 1, **kw)


def test_walls_and_edges_next_to_a_paw(solid):
    """2 cm steps along x, the first edge at x = TREAD."""
    def wall(x, z, **kw):
        paw = jp.array([[x, 0.05, z]] * 4, jp.float32)
        pos, quat = solid.planes(_stairs(**kw), paw, jp.zeros(3))
        assert pos.shape == (9, 3) and quat.shape == (9, 4)
        n = jax.vmap(lambda q: jp.array([2 * (q[1] * q[3] + q[0] * q[2]), 2 * (q[2] * q[3] - q[0] * q[1]), 1 - 2 * (q[1] ** 2 + q[2] ** 2)]))(quat)
        return float(pos[0, 2]), float((paw[0] - pos[5]) @ n[5]), np.asarray(n[5])
    ground, gap, n = wall(TREAD - 0.007, 0.012)                  # below the edge: a wall 7 mm in front
    assert ground == pytest.approx(0.0, abs=1e-3) and gap == pytest.approx(0.007, abs=1e-3) and n[0] < -0.99
    ground, gap, n = wall(TREAD - 0.004, 0.024)                  # above it: the edge, diagonally below the paw
    assert gap == pytest.approx(np.hypot(0.004, 0.004), abs=1.5e-3) and n[0] < -0.5 and n[2] > 0.5
    ground, gap, n = wall(TREAD + 0.03, 0.03)                    # on the step: its top, no wall near
    assert ground == pytest.approx(0.02, abs=1e-4) and gap > 1.0
    _, gap, n = wall(0.05, 0.012)                                # middle of the lowest step
    assert gap > 1.0 and n[2] == pytest.approx(1.0)
    turned = np.pi / 2                                           # the same edge seen from a turned start
    pos, quat = solid.planes(_stairs(patch_yaw=turned), jp.array([[0.05, -(TREAD - 0.007), 0.012]] * 4, jp.float32), jp.zeros(3))
    assert float(pos[5, 1]) == pytest.approx(-TREAD, abs=1e-3)


def test_a_low_paw_does_not_pass_a_step(tmp_path):
    """Bittle pushed against a 2 cm step with its paws on the ground: they stay in front of it."""
    cfg = _cfg("bittle_rough_walls")
    env = _env(tmp_path, cfg, cmd_schedule=[(0.0, 0.2, 0.0)], ground=_stairs(patch_at=(TREAD - 0.09, 0.0)))
    s = jax.jit(env.reset)(jax.random.PRNGKey(0))
    step = jax.jit(env.step)
    s = step(s, jp.zeros(env.action_size))
    front = []
    for _ in range(25):
        st = s.pipeline_state
        s = s.replace(pipeline_state=st.replace(qvel=st.qvel.at[0].set(0.25), qd=st.qd.at[0].set(0.25)))
        s = step(s, jp.zeros(env.action_size))
        front.append([(float(p[0]), float(p[2])) for p in s.pipeline_state.site_xpos[:2]])
    low_inside = sum(x > 0.09 + 0.004 and z < 0.02 + PAW_R - 0.004 for f in front for x, z in f)   # in the step, below its top
    assert max(x for f in front for x, _ in f) > 0.075           # it got there
    assert low_inside == 0


def test_body_plane_never_above_the_ground_under_a_paw(solid):
    rng = np.random.default_rng(2)
    for kind in range(5):
        g = Terrain.make(np.tan(np.radians(15.0)), 1.0, kind * LEVELS + LEVELS - 1, yaw=0.4, hill_at=(0.6, 1.5))
        body = np.array([*rng.uniform(-1, 1, 2), 0.3])
        paws = np.concatenate([body[:2] + np.array([[0.05, 0.03], [0.05, -0.03], [-0.05, 0.03], [-0.05, -0.03]]), np.full((4, 1), 0.3)], axis=1)
        pos, quat = solid.planes(g, jp.asarray(paws, jp.float32), jp.asarray(body, jp.float32))
        q = np.asarray(quat[4])
        n = np.array([2 * (q[1] * q[3] + q[0] * q[2]), 2 * (q[2] * q[3] - q[0] * q[1]), 1 - 2 * (q[1] ** 2 + q[2] ** 2)])
        under = np.asarray(pos[4, 2]) - ((paws[:, :2] - np.asarray(pos[4, :2])) @ n[:2]) / n[2]
        assert (under - np.asarray(pos[:4, 2])).max() < 1e-4


def test_walls_off_changes_nothing():
    cfg = _cfg("bittle_rough_hard")
    assert "wall_LF" not in physics.build_model_xml(cfg["model"], terrain=True)
    assert Terrain(cfg["terrain"]).patches.shape[0] == 4 * LEVELS


def test_more_and_higher_stairs():
    cfg = dict(config.DEFAULTS["terrain"], walls=True, bump_max_cm=2.0, curriculum=False)
    old, new = Terrain(cfg), Terrain(dict(cfg, stair_max_cm=3.0, stair_share=0.46, shares=[0.15, 0.2, 0.35, 0.3]))
    top = np.asarray(new.patches).max((1, 2))
    np.testing.assert_allclose(top[STAIRS * LEVELS:], 4 * 0.03 * np.arange(1, LEVELS + 1) / LEVELS, atol=1e-4)
    np.testing.assert_array_equal(new.patches[:STAIRS * LEVELS], old.patches[:STAIRS * LEVELS])
    keys = jax.random.split(jax.random.PRNGKey(0), 20000)
    for terrain, share in ((old, 0.125), (new, 0.65 * 0.46)):
        g = jax.vmap(lambda k: terrain.sample(k, jp.float32(0.9)))(keys)
        kind, rough = np.asarray(g["patch"]) // LEVELS, np.asarray(g["rough"]) > 0
        assert abs(((kind == STAIRS) & rough).mean() - share) < 0.01
        rest = np.bincount(kind[rough & (kind != STAIRS)], minlength=4) / (rough & (kind != STAIRS)).sum()
        np.testing.assert_allclose(rest, [1 / 6, 1 / 3, 1 / 3, 1 / 6], atol=0.02)
    with pytest.raises(ValueError, match="stair_share"):
        Terrain(dict(cfg, walls=False, stair_share=0.3))


def test_critic_sees_the_step_in_front_of_the_paws(tmp_path):
    cfg = _cfg("bittle_stairs_128")
    ahead = [-3.0, 1.5, 3.0, 5.0, 8.0]
    # the front paws stand a little before the first step of 3 cm, the rear paws far behind them
    at = dict(cmd_schedule=[(0.0, 0.1, 0.0)])
    old = _env(tmp_path, cfg, ground=_stairs(), **at)
    cfg["terrain"]["critic_ahead_cm"] = ahead
    probe = _env(tmp_path, cfg, ground=Terrain.make(), **at)
    front = float(np.asarray(probe.reset(jax.random.PRNGKey(0)).pipeline_state.site_xpos)[:2, 0].max())
    env = _env(tmp_path, cfg, ground=_stairs(patch_at=(TREAD - 0.04 - front, 0.0)), **at)
    assert env.observation_size == {"state": 40, "privileged_state": old.observation_size["privileged_state"] + 20}
    s = env.reset(jax.random.PRNGKey(0))
    assert s.obs["privileged_state"].shape == (env.observation_size["privileged_state"],)
    np.testing.assert_allclose(np.asarray(s.obs["privileged_state"])[:40], np.asarray(s.obs["state"]), atol=1e-6)
    seen = np.asarray(s.obs["privileged_state"])[-20:].reshape(4, 5)
    paws = np.asarray(s.pipeline_state.site_xpos)[:4, 0] + TREAD - 0.04 - front      # along the stairs
    points = np.concatenate([paws[:, None], paws[:, None] + 0.01 * np.array(ahead)], axis=1) / TREAD
    level = np.floor(points) % 8
    level = np.minimum(level, 8 - level)                                             # 4 steps up, 4 down
    clear = np.abs(points - np.round(points)) * TREAD > 0.008                        # not on an edge itself
    clear, expected = clear[:, 1:] & clear[:, :1], np.clip(level[:, 1:] - level[:, :1], -1, 1)
    assert clear.sum() >= 8 and (expected[:2][clear[:2]] == 1).sum() >= 2 and (expected[clear] == 0).any()
    np.testing.assert_allclose(seen[clear], expected[clear], atol=0.02)


def test_driver_pulls_r2_on_edges(tmp_path):
    """command.p_lift_edges: R2 fully pulled on stairs in this share of the time and never while ducked; bumps and flat
    ground as before; off by default."""
    cfg = _cfg("bittle_stairs_64_driver")
    p, top = cfg["command"]["p_lift_edges"], cfg["command"]["lift_max_cm"]
    assert (p, cfg["network"]["policy_layers"], cfg["terrain"]["stair_max_cm"]) == (0.85, [64], 2.5)
    keys = jax.random.split(jax.random.PRNGKey(1), 256)

    def commands(ground):
        env = _env(tmp_path, cfg, ground=ground)
        s = jax.vmap(env.reset)(keys)
        info = {k: v for k, v in s.info.items() if k.startswith(("lift", "drop")) or k == "ground"}

        def one(info, n):
            def step(i):
                _, drop, d = env._drop_command_step(i, n == 0, n + 1)
                _, lift, l = env._lift_command_step(i, n == 0, n + 1, drop, jp.array([0.1, 0.0]))
                return {**i, **d, **l}, (lift, drop)
            return jax.vmap(step)(info)
        return [np.asarray(v)[40:] for v in jax.lax.scan(one, info, jp.arange(800))[1]]
    for ground, edges in ((_stairs(), True), (Terrain.make(rough=1.0, patch=LEVELS + 2), True), (Terrain.make(rough=1.0, patch=3), False),
                          (Terrain.make(), False)):
        lift, drop = commands(ground)
        full = (lift > top - 1e-3).mean()
        assert (0.70 < full < 0.87) if edges else full < 0.2
        assert (lift[drop > 0] < top - 1e-3).all()
    with pytest.raises(ValueError, match="p_lift_edges"):
        _env(tmp_path, dict(cfg, terrain=dict(cfg["terrain"], enabled=False, walls=False, stair_share=0.0)))


def test_turning_commands(tmp_path):
    """command.yaw_max: own yaw rate up to the limit for the speed, some commands on the spot; the basic gait turns there by
    itself and the reward stays finite."""
    cfg = _cfg("bittle_turn_64")
    c = cfg["command"]
    env = _env(tmp_path, cfg)
    cmd = np.asarray(jax.vmap(env._sample_cmd)(jax.random.split(jax.random.PRNGKey(0), 20000)))
    spot = cmd[:, 0] == 0
    assert spot.mean() == pytest.approx(c["p_spin"], abs=0.01)
    assert (np.abs(cmd[spot, 1]) >= c["spin_min"]).all() and np.abs(cmd[spot, 1]).max() == pytest.approx(c["yaw_max"], abs=0.02)
    lim = c["yaw_max"] - c["yaw_max_per_v"] * np.abs(cmd[:, 0])
    assert (np.abs(cmd[:, 1]) <= lim + 1e-5).all() and (np.abs(cmd[~spot, 1]) > 0.8 * lim[~spot]).mean() > 0.05
    assert (cmd[~spot, 1] == 0).mean() == pytest.approx(c["p_straight"], abs=0.02)
    full = np.asarray(jax.vmap(lambda a: env._lift_cmd(a, c["lift_max_cm"]))(jp.asarray(cmd)))
    assert np.abs(full[:, 1]).max() <= c["yaw_max"] * c["yaw_lift_factor"] + 1e-5
    env = _env(tmp_path, cfg, cmd_schedule=[(0.0, 0.0, 0.8)], ground=Terrain.make())
    s = env.reset(jax.random.PRNGKey(0))

    def step(s, _):
        s = env.step(s, jp.zeros(12))
        return s, (s.pipeline_state.q, s.reward, s.info["cmd"])
    q, r, cc = [np.asarray(v) for v in jax.jit(lambda s: jax.lax.scan(step, s, None, length=250))(s)[1]]
    yaw = np.unwrap(2 * np.arctan2(q[:, 6], q[:, 3]))
    assert np.isfinite(r).all() and np.allclose(cc, [0.0, 0.8])
    assert 0.6 < (yaw[-1] - yaw[50]) / 4.0 < 1.0 and np.linalg.norm(q[-1, :2] - q[50, :2]) < 0.05


def test_trembling_costs(tmp_path):
    """reward.fac_jitter: the reward without it minus fac * (second difference of the servo targets)^2, summed over the joints."""
    cfg = _cfg("bittle_turn_64_calm")
    fac = cfg["reward"]["fac_jitter"]
    acts = np.random.default_rng(0).uniform(-1, 1, (12, 12)).astype(np.float32)

    def run(f):
        env = _env(tmp_path, {**cfg, "reward": {**cfg["reward"], "fac_jitter": f}}, cmd_schedule=[(0.0, 0.1, 0.0)], ground=Terrain.make())
        s, out, step = env.reset(jax.random.PRNGKey(0)), [], jax.jit(env.step)
        for a in acts:
            s = step(s, jp.asarray(a))
            out.append((float(s.reward), np.asarray(s.info["prev_targets"]), "target_change" in s.info))
        return out
    on, off = run(fac), run(0.0)
    q = np.array([o[1] for o in on])
    np.testing.assert_array_equal(q, [o[1] for o in off])
    assert on[0][2] and not off[0][2]
    want = fac * np.sum((q[2:] - 2 * q[1:-1] + q[:-2]) ** 2, axis=1) * 0.02
    np.testing.assert_allclose([a[0] - b[0] for a, b in zip(off[2:], on[2:])], want, atol=2e-4)
    assert want.min() > 5e-3


def test_rhythm(tmp_path):
    """model.ik_rhythm: output 12 at 0 gives the same walk; + rhythm: slower, longer steps, the same speed; the mirror map
    fits the longer observation."""
    from bittle_rl_controller import symmetry
    cfg = _cfg("bittle_two_gaits_64_rhythm")
    kw = dict(cmd_schedule=[(0.0, 0.05, 0.0)], ground=Terrain.make())
    new = _env(tmp_path, cfg, **kw)
    old = _env(tmp_path, {**cfg, "model": {**cfg["model"], "ik_rhythm": False}}, **kw)
    assert (new.action_size, new.observation_size["state"]) == (13, 41) and (old.action_size, old.observation_size["state"]) == (12, 40)

    def walk(env, act, n=300):
        def step(s, _):
            s = env.step(s, act)
            return s, (s.pipeline_state.q, s.obs["state"], s.info["ik_params"])
        return [np.asarray(v) for v in jax.jit(lambda s: jax.lax.scan(step, s, None, length=n))(env.reset(jax.random.PRNGKey(0)))[1]]
    qo, oo, _ = walk(old, jp.zeros(12))
    q0, o0, p0 = walk(new, jp.zeros(13))
    np.testing.assert_allclose(q0, qo, atol=1e-6)
    np.testing.assert_allclose(np.delete(o0, 36, axis=1), oo, atol=1e-6)
    q1, o1, p1 = walk(new, jp.zeros(13).at[12].set(1.0))
    assert p1[-1, 6] == pytest.approx(1.4 * p0[-1, 6], rel=1e-3) and p1[-1, 0] == pytest.approx(1.4 * p0[-1, 0], rel=1e-3)
    assert o1[-1, 36] == pytest.approx(2 * (p1[-1, 6] - 0.4) / 2.1 - 1, abs=1e-5)
    assert np.abs(np.asarray(ik_gait_gen.rhythm(ik_gait_gen.feedforward_params(0.2, 0.0), 1.0))[:4]).max() <= 4.0
    maps = symmetry.env_maps(new)
    assert sorted(maps[0]) == list(range(41)) and sorted(maps[2]) == list(range(13)) and maps[1][40] == -1 and (maps[1][36:40] == 1).all()


def test_r2_from_a_height_on(tmp_path):
    """command.lift_from_cm: R2 fully pulled on ground at least this high, bumps too; mostly not on easy ground. Low paws without R2,
    the same high steps with it."""
    cfg = _cfg("bittle_two_gaits_64")
    c = cfg["command"]
    assert (c["lift_from_cm"], c["p_lift_edges"], cfg["model"]["ik_swing_h_cm"], cfg["network"]["policy_layers"]) == (0.7, 0.9, [1.0, 1.3], [64])
    keys = jax.random.split(jax.random.PRNGKey(1), 128)
    share = {}
    for name, patch in (("bumps 0.4", 0), ("bumps 0.8", 1), ("stairs 0.6", 4 * LEVELS), ("stairs 1.2", 4 * LEVELS + 1), ("paving 0.4", LEVELS),
                        ("cables 2.0", 2 * LEVELS + 4), ("flat", None)):
        env = _env(tmp_path, cfg, ground=Terrain.make() if patch is None else Terrain.make(rough=1.0, patch=patch))
        if patch is not None:
            assert float(env._terrain.height_cm(jp.asarray(patch))) == pytest.approx(float(name.split()[1]), abs=1e-5)
        s = jax.vmap(env.reset)(keys)
        info = {k: v for k, v in s.info.items() if k.startswith(("lift", "drop")) or k == "ground"}

        def one(info, n):
            def step(i):
                _, drop, d = env._drop_command_step(i, n == 0, n + 1)
                _, lift, up = env._lift_command_step(i, n == 0, n + 1, drop, jp.array([0.1, 0.0]))
                return {**i, **d, **up}, lift
            return jax.vmap(step)(info)
        lift = np.asarray(jax.lax.scan(one, info, jp.arange(600))[1])[40:]
        share[name] = float((lift > c["lift_max_cm"] - 1e-3).mean())
    for name, x in share.items():
        assert (0.8 < x < 0.95) if name in ("bumps 0.8", "stairs 1.2", "cables 2.0") else x < 0.15, share
    p = ik_gait_gen.feedforward_params(0.05, 0.0)
    low, high = (np.asarray(ik_gait_gen.paw_mode_heights(p, (1.0, 1.3), jp.asarray(v), 1.75)) for v in (0.0, 1.75))
    old = np.asarray(ik_gait_gen.paw_mode_heights(p, (1.5, 2.0), jp.asarray(1.75), 1.75))
    np.testing.assert_allclose(low, [1.0, 1.0, 1.3, 1.3], atol=1e-5)
    np.testing.assert_allclose(high, old, atol=0.1)


def test_calm_basic_gait(tmp_path):
    """model.ik_lag: the hind legs later without R2, more way per cycle: at 0.2 m/s the basic gait alone rocks less than half as
    much and keeps the speed. With full R2 the old gait."""
    cfg = _cfg("bittle_calm_gait_64")
    m = cfg["model"]
    assert (m["ik_lag"], m["ik_lag_gain"], m["ik_swing_h_cm"], m["ik_rhythm"], cfg["command"]["lift_from_cm"]) == (0.34, 1.3, [1.0, 1.3], False, 0.7)

    def walk(model, v, lift):
        env = _env(tmp_path, {**cfg, "model": {**m, **model}}, cmd_schedule=[(0.0, v, 0.0, 0.0, lift)], ground=Terrain.make())

        def step(s, _):
            s = env.step(s, jp.zeros(12))
            return s, (s.pipeline_state.q, s.pipeline_state.qd[3:5], s.info["ik_params"])
        q, w, p = [np.asarray(x) for x in jax.jit(lambda s: jax.lax.scan(step, s, None, length=300))(env.reset(jax.random.PRNGKey(0)))[1]]
        return np.linalg.norm(q[-1, :2] - q[100, :2]) / 3.98, np.abs(w[100:]).mean(), p[-1]
    old = {"ik_lag": 0.25, "ik_lag_gain": 1.0}
    v1, wobble1, p1 = walk({}, 0.2, 0.0)
    v0, wobble0, p0 = walk(old, 0.2, 0.0)
    assert 0.18 < v1 < 0.215 and wobble1 < 0.5 * wobble0 and p1[8] == pytest.approx(0.34) and p1[6] == pytest.approx(1.3 * p0[6], rel=1e-3)
    np.testing.assert_allclose(walk({}, 0.06, 1.75)[2], walk(old, 0.06, 1.75)[2], atol=1e-5)


def test_outputs_averaged_with_the_last(tmp_path):
    """model.ik_average: the paws get the mean of this and the last output; back and forth cancels out completely."""
    cfg = _cfg("bittle_calm_gait_64_average")
    assert cfg["model"]["ik_average"] and (cfg["reward"]["fac_jitter"], cfg["reward"]["fac_paw_smooth"]) == (2.0, 0.0)
    kw = dict(cmd_schedule=[(0.0, 0.1, 0.0)], ground=Terrain.make())
    new = _env(tmp_path, cfg, **kw)
    old = _env(tmp_path, {**cfg, "model": {**cfg["model"], "ik_average": False}}, **kw)
    acts = np.random.default_rng(0).uniform(-1, 1, (10, 12)).astype(np.float32)
    mean = 0.5 * (acts + np.concatenate([np.zeros((1, 12), np.float32), acts[:-1]]))

    def walk(env, a):
        s, out, step = env.reset(jax.random.PRNGKey(0)), [], jax.jit(env.step)
        for x in a:
            s = step(s, jp.asarray(x))
            out.append((np.asarray(s.info["prev_targets"]), np.asarray(s.info["paw_up"])))
        return [np.array(v) for v in zip(*out)]
    np.testing.assert_allclose(walk(new, acts)[0], walk(old, mean)[0], atol=1e-5)
    flip = np.tile([1.0, -1.0], 5)[:, None] * np.full((10, 12), 0.6, np.float32)
    assert np.abs(walk(new, flip)[1][2:]).max() < 1e-6 and np.abs(walk(old, flip)[1][2:]).max() > 0.1


def test_rocking_costs_without_r2(tmp_path):
    """reward.fac_wobble: fac * (roll rate^2 + pitch rate^2), nothing with full R2."""
    cfg = _cfg("bittle_calm_64_smooth")
    fac = cfg["reward"]["fac_wobble"]
    assert fac > 0 and cfg["reward"]["fac_jitter"] == 3.0

    def run(f, lift):
        env = _env(tmp_path, {**cfg, "reward": {**cfg["reward"], "fac_wobble": f}}, cmd_schedule=[(0.0, 0.08, 0.0, 0.0, lift)], ground=Terrain.make())
        s, out, step = env.reset(jax.random.PRNGKey(0)), [], jax.jit(env.step)
        for _ in range(12):
            s = step(s, jp.zeros(12))
            out.append((float(s.reward), float(np.sum(np.asarray(s.pipeline_state.qd[3:5]) ** 2))))
        return np.array(out)
    on, off = run(fac, 0.0), run(0.0, 0.0)
    np.testing.assert_allclose(off[:, 0] - on[:, 0], fac * on[:, 1] * 0.02, atol=1e-5)
    assert on[:, 1].max() > 0.01
    np.testing.assert_allclose(run(fac, 1.75)[:, 0], run(0.0, 1.75)[:, 0], atol=1e-6)


def test_loop_settings(tmp_path):
    """model.ik_loop: with the step lengths of the basic gait as outputs it walks like the basic gait, with 0 it marches on the spot;
    the last 4 outputs move the loops forward."""
    cfg = _cfg("bittle_shape_64")
    kw = dict(cmd_schedule=[(0.0, 0.10, 0.0)], ground=Terrain.make())
    new = _env(tmp_path, cfg, **kw)
    old = _env(tmp_path, {**cfg, "model": {**cfg["model"], "ik_loop": False, "ik_rhythm": False}}, **kw)

    def walk(env, act, n=250):
        def step(s, _):
            s = env.step(s, act)
            return s, (s.info["prev_targets"], s.pipeline_state.q[0], s.info["ik_params"], s.obs["state"])
        return [np.asarray(v) for v in jax.jit(lambda s: jax.lax.scan(step, s, None, length=n))(env.reset(jax.random.PRNGKey(0)))[1]]
    t0, x0, p0, _ = walk(old, jp.zeros(12))
    length = float(p0[-1, 0])
    t1, x1, _, o1 = walk(new, jp.zeros(17).at[:4].set(length / 4.0))
    np.testing.assert_allclose(t1[100:], t0[100:], atol=1e-4)
    assert x0[-1] > 0.3 and x1[-1] == pytest.approx(x0[-1], abs=0.05) and abs(walk(new, jp.zeros(17))[1][-1]) < 0.03
    t2, _, _, o2 = walk(new, jp.zeros(17).at[:4].set(length / 4.0).at[13:].set(0.5))
    np.testing.assert_allclose(o2[-1, 37:41], 0.5, atol=1e-6)
    assert np.abs(o1[:, 37:41]).max() == 0.0 and np.abs(t2[100:] - t1[100:]).max() > 0.05


def test_leg_clocks(tmp_path):
    """model.ik_leg_clocks: 0 walks like the basic gait, 1 makes one leg run faster by the set share and drift away from the others."""
    cfg = _cfg("bittle_clocks_64")
    kw = dict(cmd_schedule=[(0.0, 0.10, 0.0)], ground=Terrain.make())
    new = _env(tmp_path, cfg, **kw)
    old = _env(tmp_path, {**cfg, "model": {**cfg["model"], "ik_leg_clocks": 0.0}}, **kw)

    def walk(env, act, n=200):
        def step(s, _):
            s = env.step(s, act)
            return s, (s.pipeline_state.q, s.info["ik_params"][6], s.obs["state"])
        return [np.asarray(v) for v in jax.jit(lambda s: jax.lax.scan(step, s, None, length=n))(env.reset(jax.random.PRNGKey(0)))[1]]
    np.testing.assert_allclose(walk(new, jp.zeros(12))[0], walk(old, jp.zeros(12))[0], atol=1e-5)
    _, T, o = walk(new, jp.zeros(12).at[9].set(1.0), 60)        # the right front leg alone
    turns = np.diff(np.unwrap(np.arctan2(o[20:, 32:36], o[20:, 36:40]), axis=0), axis=0) / (2 * np.pi)
    rel = turns * T[21:, None] / float(new.dt)
    np.testing.assert_allclose(rel[:, 1], 1.0 + cfg["model"]["ik_leg_clocks"], atol=0.02)
    np.testing.assert_allclose(rel[:, [0, 2, 3]], 1.0, atol=0.02)


def test_air_time(tmp_path):
    """model.ik_air_time: 0 walks like the basic gait, 1 gives half of a 1.5 times longer cycle in the air at about the same speed."""
    cfg = _cfg("bittle_clocks_64_air")
    kw = dict(cmd_schedule=[(0.0, 0.20, 0.0)], ground=Terrain.make())
    new = _env(tmp_path, cfg, **kw)
    old = _env(tmp_path, {**cfg, "model": {**cfg["model"], "ik_air_time": False}}, **kw)
    assert (new.action_size, new.observation_size["state"]) == (13, 45)

    def walk(env, act, n=250):
        def step(s, _):
            s = env.step(s, act)
            return s, (s.pipeline_state.q, s.info["ik_params"], s.obs["state"])
        return [np.asarray(v) for v in jax.jit(lambda s: jax.lax.scan(step, s, None, length=n))(env.reset(jax.random.PRNGKey(0)))[1]]
    q0, p0, o0 = walk(old, jp.zeros(12))
    q1, p1, o1 = walk(new, jp.zeros(13))
    np.testing.assert_allclose(q1, q0, atol=1e-5)
    np.testing.assert_allclose(np.delete(o1, 40, axis=1), o0, atol=1e-5)
    _, p2, o2 = walk(new, jp.zeros(13).at[12].set(1.0))
    assert p2[-1, 7] == pytest.approx(0.5) and p2[-1, 6] == pytest.approx(1.5 * p1[-1, 6], rel=1e-3) and o2[-1, 40] == pytest.approx(1.0)
    assert np.abs(np.diff(p2[:, 7])).max() <= 0.3 * float(new.dt) + 1e-6
    np.testing.assert_allclose(p2[-1, :4], p1[-1, :4], atol=1e-5)


def test_clearance(tmp_path):
    """reward.fac_clearance: an edge 2 cm ahead of the front paws counts when walking towards it, not when walking away; smooth slopes
    never do, and with the factor only the reward changes."""
    cfg = _cfg("bittle_clocks_64_clear")
    env = _env(tmp_path, cfg, cmd_schedule=[(0.0, 0.10, 0.0)], ground=Terrain.make(slope=0.2, hill_at=(0.5, 1.5)))
    s = env.reset(jax.random.PRNGKey(0))
    assert float(jp.abs(env._too_low(s.pipeline_state, env._ground, 1.0)).max()) < 1e-6
    flat = _env(tmp_path, cfg, cmd_schedule=[(0.0, 0.10, 0.0)], ground=Terrain.make())
    s = flat.reset(jax.random.PRNGKey(0))
    front = float(s.pipeline_state.site_xpos[flat._paw_site_ids][:2, 0].max())
    flat._terrain.paw = lambda g, p: 0.02 * (p[0] > front + 0.01)
    np.testing.assert_allclose(flat._too_low(s.pipeline_state, flat._ground, 1.0), [1, 1, 0, 0], atol=1e-6)
    np.testing.assert_allclose(flat._too_low(s.pipeline_state, flat._ground, -1.0), 0.0, atol=1e-6)

    def walk(fac):
        e = _env(tmp_path, {**cfg, "reward": {**cfg["reward"], "fac_clearance": fac}}, cmd_schedule=[(0.0, 0.10, 0.0)],
                 ground=Terrain.make(rough=1.0, patch=9))
        step = lambda s, _: (lambda n: (n, (n.reward, n.pipeline_state.q)))(e.step(s, jp.zeros(12)))
        return [np.asarray(v) for v in jax.jit(lambda s: jax.lax.scan(step, s, None, length=150))(e.reset(jax.random.PRNGKey(0)))[1]]
    (r0, q0), (r1, q1) = walk(0.0), walk(20.0)
    np.testing.assert_allclose(q1, q0, atol=1e-6)
    assert (r1 <= r0 + 1e-6).all() and (r0 - r1).max() > 0.05 and (r0 - r1).max() <= 20.0 * 0.02 + 1e-6
