"""The IK gait layer (bittle_rl_controller/ik_gait_gen.py)."""
import os

import jax.numpy as jp
import numpy as np
import pytest

from bittle_rl_controller import ik_gait_gen as g
from bittle_rl_controller import symmetry
from bittle_rl_controller.config import DEFAULTS

POSE = DEFAULTS["model"]["default_pose_deg"]
CX, CH = g.stance_centres(POSE)
DATA = os.path.join(os.path.dirname(__file__), "data")


def test_reproduces_the_original_gait_table():
    """s = 0.25, lam = 0.25: the 4-beat walk of kinematic-model-opencat (57 frames, step 3.5 cm,
    lift front 0.5 / rear 2.0 cm, integer frame shifts of the original table)."""
    tab = np.load(os.path.join(DATA, "original_gait_table.npy"))
    off = (28 / 57, 0.0, 43 / 57, 14 / 57)
    params = jp.array([3.5] * 4 + [0.5, 2.0, 1.5, 0.25, 0.25])
    for f in range(57):
        np.testing.assert_allclose(np.asarray(g.joint_deg(f / 57, params, CX, CH, off)), tab[f], atol=1e-3)


def test_zero_step_is_the_default_pose():
    for ph in (0.0, 0.3, 0.77):
        np.testing.assert_allclose(np.asarray(g.joint_deg(ph, g.initial_params(), CX, CH, g.gait_offsets(1.0, 0.25))),
                                   POSE, atol=1e-3)


def test_ik_fk_round_trip():
    for dx, dz in [(1.0, -8.0), (-2.5, -7.0), (3.0, -6.5)]:
        q1, q2 = g.ik_2link(jp.float32(dx), jp.float32(dz))
        x, z = g.fk_2link(q1, q2)
        assert float(x) == pytest.approx(dx, abs=1e-4) and float(z) == pytest.approx(dz, abs=1e-4)


def test_rear_lag_walk_to_trot_never_pace():
    for lam in (0.25, 0.3, 0.4, 0.5):
        for d in np.linspace(-1, 1, 21):
            lag = float(g.rear_lag(d, lam))
            assert 0.25 - 1e-6 <= lag <= 0.75 + 1e-6          # pace would be lag 0 (= 1)
    np.testing.assert_allclose(np.asarray(g.gait_offsets(1.0, 0.25)), [0.5, 0.0, 0.75, 0.25])
    np.testing.assert_allclose(np.mod(np.asarray(g.gait_offsets(-1.0, 0.25)), 1.0), [0.5, 0.0, 0.25, 0.75])
    for d in (1.0, 0.3, -1.0):                                 # trot: diagonal pairs together
        o = np.mod(np.asarray(g.gait_offsets(d, 0.5)), 1.0)
        assert o[0] == pytest.approx(o[3]) and o[1] == pytest.approx(o[2])


def test_direction_turnover_is_rate_limited():
    back = jp.array([-3.0] * 4 + [0.5, 2.0, 1.5, 0.25, 0.25])
    assert float(g.direction_target(back)) == -1.0
    d = g.direction_step(jp.array(1.0), back, 0.02)
    assert float(d) == pytest.approx(1.0 - 2 * 0.02 / g.DIR_RATE_S)


def test_feedforward_speed_model_and_curves():
    a = np.asarray(g.feedforward_params(jp.float32(0.055), jp.float32(0.0)))
    assert a[6] == pytest.approx(1.5) and g.K_SPEED * a[0] / a[6] == pytest.approx(0.055, rel=1e-4)
    a = np.asarray(g.feedforward_params(jp.float32(0.15), jp.float32(0.0)))   # shorter cycle, outer step 3.5
    assert a[6] == pytest.approx(g.FF_L_OUT_MAX * g.K_SPEED / 0.15, rel=1e-5) and a[0] == pytest.approx(3.5, rel=1e-5)
    a = np.asarray(g.feedforward_params(jp.float32(0.1), jp.float32(0.25)))   # kappa 2.5 left: left legs inner
    assert a[0] < a[1] and a[2] < a[3]
    b = np.asarray(g.feedforward_params(jp.float32(-0.1), jp.float32(-0.25)))  # backward: negative steps
    np.testing.assert_allclose(b[:4], -a[:4], rtol=1e-6)
    assert float(g.k_speed(0.25)) == pytest.approx(g.K_SPEED)


def test_tight_turns_and_turning_on_the_spot():
    ff = lambda v, w: np.asarray(g.feedforward_params(jp.float32(v), jp.float32(w)))
    a = ff(0.0, 1.0)                                           # on the spot to the left: left legs backward, right legs forward
    assert a[0] == pytest.approx(-a[1]) and a[0] < -3.0 and a[0] == a[2] and a[1] == a[3]
    np.testing.assert_allclose(ff(0.0, -1.0)[:4], -a[:4], rtol=1e-6)
    assert ff(0.0, 0.4)[6] > a[6] and float(g.direction_target(jp.array(a))) == pytest.approx(0.0, abs=1e-6)
    np.testing.assert_allclose(ff(0.0, 0.0)[:4], 0.0)
    for v in (0.05, 0.1, -0.1):                                # no jump at KAPPA_PIVOT, none towards v = 0, mirrored
        k = g.KAPPA_PIVOT * abs(v)
        np.testing.assert_allclose(ff(v, k * 0.9999), ff(v, k * 1.0001), atol=5e-3)
        np.testing.assert_allclose(ff(v, 0.8)[[1, 0, 3, 2]], ff(v, -0.8)[:4], rtol=1e-6)
        left, right = ff(v, 0.8)[:2]
        assert left < right                                    # + always turns to the left, also backward
    np.testing.assert_allclose(ff(1e-3, 0.8)[:4], ff(0.0, 0.8)[:4], atol=0.1)
    assert float(g.yaw_limit(0.0, 1.2, 3.5)) == pytest.approx(1.2) and float(g.yaw_limit(-0.2, 1.2, 3.5)) == pytest.approx(0.5)
    assert float(g.yaw_limit(0.0, 1.2, 3.5, 1.0, 0.45)) == pytest.approx(0.54)


def test_residual_ranges_and_rate_limit():
    p = np.asarray(g.params_ff_residual(jp.float32(0.055), jp.float32(0.0), jp.array([0.0] * 6 + [1.0, 0.0, 1.0])))
    assert p[6] == pytest.approx(1.5 * 1.3) and p[8] == pytest.approx(0.5)            # relative T, lam -> trot
    p = np.asarray(g.params_ff_residual(jp.float32(0.055), jp.float32(0.0), jp.array([0.0] * 6 + [-1.0] * 3)))
    assert p[6] == pytest.approx(1.5 * 0.7) and p[7] == pytest.approx(0.2) and p[8] == pytest.approx(0.25)
    a = jp.array([-1.0, 1.0, 0.0, 0.5, -1.0, 1.0, 0.0, 1.0, -1.0])
    np.testing.assert_allclose(np.asarray(g.params_to_norm(g.params_from_action(a))), np.asarray(a), atol=1e-6)
    q = g.rate_limit(g.initial_params(), g.params_from_action(a), 0.02, 0.3)
    rate = np.array([0.3] * 7 + [g.PATTERN_RATE_S] * 2)
    step = (g.PARAM_HI - g.PARAM_LO) * 0.02 / rate
    assert np.all(np.abs(np.asarray(q - g.initial_params())) <= step + 1e-6)


@pytest.mark.parametrize("d", [1.0, -1.0, 0.3])
def test_mirror_is_half_a_cycle_later(d):
    """Mirrored parameters and shifts at phase + 1/2 give the mirrored joint angles, so the obs
    mirror map (phase sin/cos sign flip) is exact."""
    rng = np.random.default_rng(5)
    for _ in range(5):
        prm = jp.asarray(g.params_from_action(jp.asarray(rng.uniform(-1, 1, 9))))
        dphi = jp.asarray(rng.uniform(-0.1, 0.1, 4))
        ph = rng.uniform()
        a = np.asarray(g.joint_deg(ph, prm, CX, CH, g.gait_offsets(d, prm[8]) + dphi))
        full = jp.concatenate([prm, dphi])[symmetry.ACT_PERM]
        b = np.asarray(g.joint_deg(ph + 0.5, full[:9], CX, CH, g.gait_offsets(d, full[8]) + full[9:]))
        np.testing.assert_allclose(b, a[symmetry.JOINT_PERM], atol=1e-3)


def test_swing_min_only_moves_the_lower_clip_of_the_swing_fraction():
    """model.ik_swing_min: default 0.2 unchanged; 0.1 lets the policy shorten the swing, nothing else moves."""
    a = jp.array([0.0] * 7 + [-1.0, 0.0])
    p20 = np.asarray(g.params_ff_residual(jp.float32(0.05), jp.float32(0.0), a))
    p10 = np.asarray(g.params_ff_residual(jp.float32(0.05), jp.float32(0.0), a, s_min=0.1))
    assert abs(p20[7] - 0.2) < 1e-6 and abs(p10[7] - 0.1) < 1e-6
    np.testing.assert_allclose(np.delete(p20, 7), np.delete(p10, 7))


def test_lean_moves_the_stance_centres():
    """model.ik_lean: lean_fwd shifts every paw centre back (body forward), lean_side lowers the left legs;
    with lean 0 the joint angles are those of the 9 parameters."""
    base = jp.array([2.0, 2.0, 2.0, 2.0, 1.0, 2.0, 1.2, 0.25, 0.25])
    off = g.gait_offsets(1.0, 0.25)
    for ph in (0.1, 0.45, 0.8):
        ref = np.asarray(g.joint_deg(ph, base, CX, CH, off, 1.0))
        np.testing.assert_allclose(np.asarray(g.joint_deg(ph, jp.concatenate([base, jp.zeros(2)]), CX, CH, off, 1.0)), ref, atol=1e-5)
        lean = np.asarray(g.joint_deg(ph, jp.concatenate([base, jp.array([0.8, 0.5])]), CX, CH, off, 1.0))
        moved = np.asarray(g.joint_deg(ph, base, CX - 0.8, CH - 0.5 * np.array([1, -1, 1, -1]), off, 1.0))
        np.testing.assert_allclose(lean, moved, atol=1e-5)
    assert g.n_params(0) == 9 and g.n_params(2) == 11
    p = np.asarray(g.params_ff_residual(jp.float32(0.08), jp.float32(0.0), jp.array([0.0] * 9 + [1.0, -1.0])))
    np.testing.assert_allclose(p[9:], [g.LEAN_FWD_MAX, -g.LEAN_SIDE_MAX])
    np.testing.assert_allclose(np.asarray(g.params_to_norm(jp.asarray(p)))[9:], [1.0, -1.0], atol=1e-6)


def test_march_only_lifts_the_paws():
    """stride 0 (model.ik_march): without the network the paws go up and down on the spot; its forward output moves them as before."""
    prm, off = jp.array([3.5] * 4 + [1.0, 1.3, 1.0, 0.25, 0.34]), g.gait_offsets(1.0, 0.34)

    def paws(ph, **kw):
        q = np.radians(np.asarray(g.joint_deg(ph, prm, CX, CH, off, **kw)).reshape(4, 2) + [90.0, -90.0])
        return np.stack([g.UPPER_CM * np.cos(q[:, 0]) + g.LOWER_CM * np.cos(q.sum(1)),
                         -g.UPPER_CM * np.sin(q[:, 0]) - g.LOWER_CM * np.sin(q.sum(1))], 1)

    full, march, moved = (np.array([paws(ph, **kw) for ph in np.linspace(0, 1, 41)])
                          for kw in ({}, {"stride": 0.0}, {"stride": 0.0, "paw_x": jp.array([1.0, -2.0, 3.0, 0.0])}))
    assert np.ptp(full[..., 0], axis=0).min() > 6.0 and np.ptp(march[..., 0], axis=0).max() < 1e-3
    np.testing.assert_allclose(march[..., 1], full[..., 1], atol=1e-3)
    np.testing.assert_allclose(moved[..., 0] - march[..., 0], np.tile([1.0, -2.0, 3.0, 0.0], (41, 1)), atol=1e-3)
