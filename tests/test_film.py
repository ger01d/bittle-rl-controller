"""tools/film: the ground as in the training, falls in the recording, order of the pictures. Nothing is drawn here."""
import json
import os

import jax.numpy as jp
import numpy as np
import pytest

from bittle_rl_controller import terrain as T
from tools.film import scene, simulate

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = json.load(open(os.path.join(ROOT, "pretrained", "bittle_calm_64", "config.json")))["terrain"]


def _ground(**kw):
    g = T.Terrain.make(slope=0.3, yaw=0.7, hill_at=(0.9, 2.1), patch_at=(0.3, 0.8), patch_yaw=-1.1, **kw)
    return g, {n: np.asarray(g[n]) for n in scene.GROUND}


@pytest.mark.parametrize("patch", [T.LEVELS + 3, T.STAIRS * T.LEVELS + 2])
def test_ground_as_in_training(patch):
    terrain, ground = T.Terrain(CFG), scene.Ground(CFG)
    g, n = _ground(rough=1.0, patch=patch)
    for x, y in np.random.default_rng(0).uniform(-1, 1, (40, 2)):
        assert scene.hill_height(n, x, y) == pytest.approx(float(terrain.smooth(g, jp.array([x, y]))), abs=1e-5)
        # a paw never stands lower than on the ground itself
        assert ground.height(n, np.array(x), np.array(y)) <= float(terrain.paw(g, jp.array([x, y]))) + 2e-3
    assert scene.KINDS[ground.kind(n)] == {1: "plates", T.STAIRS: "stairs"}[patch // T.LEVELS]


@pytest.mark.parametrize("stages", [1, 2, 5])
def test_every_picture_once(stages):
    n = stages * scene.STAGE
    used = []
    for m in range(scene.film_length(n)):
        k, k2, p = scene.moment(m, n)
        used += [k] if k2 is None else [k, k2]
        assert (k2 is None) == (p == 0) and (k2 is None or (k2 - k == scene.OVERLAP and k2 // scene.STAGE == k // scene.STAGE + 1))
    assert sorted(used) == list(range(n))


def test_falls_take_their_time():
    steps, robots = simulate.STEPS, scene.ROBOTS
    shapes = {"hill_at": (2,), "patch_at": (2,)}
    raw = {n: np.zeros((steps, robots, *shapes.get(n, ()))) for n in scene.GROUND}
    raw["q"], raw["qd"], raw["fallen"] = np.zeros((steps, robots, 15)), np.zeros((steps, robots, 14)), np.zeros((steps, robots))
    raw["q"][..., 0] = np.arange(steps)[:, None]
    raw["fallen"][50, 3] = 1
    raw["slope"][51:, 3] = 0.2               # new ground after the fall

    class Lying:
        def run(self, q, qd, g, n):
            assert q[0] == 49 and g["slope"] == 0
            return np.full((n, 15), -1.0)
    out = simulate.with_falls(raw, Lying())
    assert out["fell"].sum() == 1 and out["fell"][50, 3]
    down = simulate.TUMBLE + simulate.LIE + simulate.SINK
    assert (out["q"][50:50 + down, 3] == -1).all() and (out["slope"][50:50 + down, 3] == 0).all()
    assert (out["sink"][50:50 + simulate.TUMBLE + simulate.LIE, 3] == 0).all()
    assert out["sink"][50 + down - 1, 3] == pytest.approx(-simulate.DEPTH) and out["sink"][50 + down + simulate.RISE - 1, 3] == 0
    again = 50 + down + simulate.RISE
    assert (out["q"][again:again + 20, 3, 0] == 52 + np.arange(20)).all() and (out["slope"][again:, 3] > 0).all()
    np.testing.assert_array_equal(out["q"][:, 0], raw["q"][:, 0])
