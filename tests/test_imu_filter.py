"""Tilt calculation of the firmware (imu_filter.h): walking in the simulation with the real sensor's errors."""
import filecmp
import os
import shutil
import sys

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "tools"))


def test_both_sketches_use_the_same_filter():
    a, b = (os.path.join(ROOT, "firmware", f"bittle_rl_{s}", "imu_filter.h") for s in ("dev", "dualshock"))
    assert filecmp.cmp(a, b, shallow=False)


@pytest.mark.skipif(shutil.which("g++") is None, reason="g++ not installed")
def test_gentle_pull_while_walking_is_more_accurate():
    import fit_model as F
    sim = F.Simulator(os.path.join(ROOT, "pretrained", "bittle_crawl"))
    cmd = np.tile([0.10, 0.0, 0.0, 0.0], (1000, 1))
    legs = {"stiffness": 0.85, "damping": 0.001, "paw_t": 0.03}
    new, old = sim.run([({**legs, "filter": f}, cmd, 0) for f in (1.0, 2.0)])
    err = [np.std(r["roll"][100:] - r["true_roll"][100:]) for r in (new, old)]
    assert err[0] < 1.6 and err[0] < 0.7 * err[1], err
    assert abs(np.mean(new["roll"][-250:] - new["true_roll"][-250:])) < 0.5      # no drift after 20 s
