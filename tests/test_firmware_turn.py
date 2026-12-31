"""Tight curves and turning on the spot in the firmware: basic gait and limits as in ik_gait_gen.py, stick mapping."""
import os
import shutil
import subprocess

import numpy as np
import pytest

from bittle_rl_controller import ik_gait_gen as g

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
FW = os.path.join(ROOT, "firmware", "bittle_rl_dualshock")
pytestmark = pytest.mark.skipif(shutil.which("g++") is None, reason="g++ not installed")
FLAGS = ["-DPOLICY_IK", "-DIK_PHASE_SHIFT_ON", "-DIK_GAIT_FAMILY", "-DIK_DROP_MAX_CM=1.4f", "-DIK_LIFT_MAX_CM=1.75f", "-DIK_PAWS",
         "-DIK_PAW_RANGE_CM=2.0f", "-DIK_PAW_RATE_S=0.15f", "-DIK_SWING_H_FRONT=1.5f", "-DIK_SWING_H_REAR=2.0f"]
YAW = (1.2, 3.5, 0.45)


def run(tmp_path, body, lines):
    src, exe = tmp_path / "t.cpp", str(tmp_path / "t")
    src.write_text(f'#include <cstdio>\n#include "{FW}/policy_core.h"\n#include "{FW}/pad_map.h"\nint main() {{ {body} }}\n')
    subprocess.run(["g++", "-O1", "-std=c++17", "-Wall", *FLAGS, "-o", exe, str(src)], check=True)
    out = subprocess.run([exe], input="\n".join(" ".join(f"{v:.9g}" for v in ln) for ln in lines), capture_output=True, text=True, check=True).stdout
    return np.array([[float(v) for v in ln.split()] for ln in out.strip().split("\n")])


def test_basic_gait_matches(tmp_path):
    grid = [(v, w) for v in (-0.2, -0.1, -0.03, 0.0, 0.03, 0.05, 0.1, 0.2) for w in np.linspace(-1.2, 1.2, 13)]
    got = run(tmp_path, 'float v, w, o[IK_NPAR]; while (scanf("%f %f", &v, &w) == 2) { ikFeedforward(v, w, o); for (int i = 0; i < 9; i++) '
              'printf("%.7g ", o[i]); printf("%.7g\\n", yawLimit(v, 1.2f, 3.5f, 0.5f, 0.45f)); }', grid)
    want = np.array([np.append(np.asarray(g.feedforward_params(v, w)), g.yaw_limit(v, *YAW[:2], 0.5, YAW[2])) for v, w in grid])
    np.testing.assert_allclose(got, want, atol=2e-5)
    got = run(tmp_path, 'float v, w, o[IK_NPAR]; while (scanf("%f %f", &v, &w) == 2) { ikFeedforward(v, w, o, 0.34f, 1.3f); for (int i = 0; i < 9; i++) '
              'printf("%.7g ", o[i]); printf("\\n"); }', grid)
    np.testing.assert_allclose(got, [np.asarray(g.feedforward_params(v, w, lag=0.34, gain=1.3)) for v, w in grid], atol=2e-5)


def test_stick(tmp_path):
    def limit(v):
        return float(g.yaw_limit(v, *YAW[:2]))

    def stick(points):
        return run(tmp_path, 'float x, y, v, k; while (scanf("%f %f", &x, &y) == 2) { padToTurn((int)(x * 512), (int)(-y * 512), v, k, 0.2f, 0.1f, 0.03f, 0.2f, '
                   '[](float s) { return yawLimit(s, 1.2f, 3.5f, 0.f, 0.45f); }); printf("%.7g %.7g\\n", v, k); }', points)
    still, left, right, half, fwd, slow, full, gentle, back, nudge = stick(          # x right, y up
        [(0, 0), (-1, 0), (1, 0), (-0.65, 0), (0, 1), (-1, 0.15), (-1, 1), (-0.5, 1), (-1, -1), (-1, -0.2)])
    assert tuple(still) == (0, 0) and stick([(0.25, 0.0)])[0][1] == 0                # a little sideways: stand
    assert tuple(left) == pytest.approx((0, 1.2)) and tuple(right) == pytest.approx((0, -1.2))      # left = to the left
    assert half[0] == 0 and 0.2 < half[1] < 0.7
    assert tuple(fwd) == pytest.approx((0.2, 0))
    assert slow[0] * slow[1] == pytest.approx(limit(slow[0]), rel=1e-4) and slow[0] < 0.04            # nearly on the spot: no jump
    assert full[0] * full[1] == pytest.approx(0.5, rel=1e-4) and 0 < gentle[1] < 0.35 * full[1]
    assert back[0] == pytest.approx(-0.1, abs=1e-3) and back[0] * back[1] < 0        # backward like a car, as before
    assert tuple(nudge) == pytest.approx((0, 1.2))                                   # slightly back keeps turning the same way
