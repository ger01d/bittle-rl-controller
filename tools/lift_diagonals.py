#!/usr/bin/env python3
"""Which way does Bittle tip when a diagonal pair of paws is lifted? Gives the centre of gravity.

    python tools/lift_diagonals.py --sim [--com-right 5] [--fwd 0] [--up 0]     # the test in the simulation
    python tools/lift_diagonals.py --bt [--shift 0 -6 6]                        # on the robot (developer firmware)

Bittle stands in the walking stance and lifts LF + RB, then RF + LB, slowly by --lift mm. It stands on the
other diagonal then and tips a little, until one of the lifted paws is back on the floor: the side it tips to
is the side of the centre of gravity. --shift moves the body over the paws [mm, + = forward]; where the
tipping direction changes, the centre of gravity is exactly above that diagonal.
Only slow pose commands (`c`, `M`) and the IMU; the servos are never released.
"""
import argparse
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, ".."), HERE]
from bittle_rl_controller import physics  # noqa: E402
from bittle_rl_controller.ik_gait_gen import LOWER_CM, UPPER_CM, leg_xh  # noqa: E402

DOF = [8, 12, 9, 13, 11, 15, 10, 14]             # env joint order -> OpenCat joint number
PAIRS = {"LF+RB": (0, 3), "RF+LB": (1, 2)}        # lifted legs (LF RF LB RB)


def pose_deg(shift_mm=0.0, lifted=(), lift_mm=0.0):
    """8 joint angles [deg], env order: walking stance, body shifted over the paws, some paws lifted."""
    out = []
    for leg in range(4):
        x, h = leg_xh(*physics.STAND_POSE_DEG[2 * leg:2 * leg + 2])
        x, h = x - shift_mm / 10, h - (lift_mm / 10 if leg in lifted else 0.0)
        d = math.hypot(x, h)
        a = math.acos((UPPER_CM**2 + d**2 - LOWER_CM**2) / (2 * UPPER_CM * d))
        b = math.acos((UPPER_CM**2 + LOWER_CM**2 - d**2) / (2 * UPPER_CM * LOWER_CM))
        out += [math.degrees(math.atan2(h, x) + a) - 90, math.degrees(b - math.pi) + 90]
    return np.array(out)


EXTENDED = np.array([0.0, 90.0] * 4)              # straight legs, vertical


def extended_deg(lifted=(), bend_deg=0.0):
    """Straight legs, the lower legs of the lifted paws bent by bend_deg."""
    p = EXTENDED.copy()
    for leg in lifted:
        p[2 * leg + 1] -= bend_deg
    return p


def smooth(frm, to, n):
    for k in range(1, n + 1):
        f = k / n
        yield frm + (to - frm) * f * f * (3 - 2 * f)


class SimBittle:
    def __init__(self, right_mm=0.0, fwd_mm=0.0, up_mm=0.0, soft=True):
        import mujoco
        self.mj = mujoco
        self.m = mujoco.MjModel.from_xml_string(physics.build_model_xml({"leg_flex_stiffness": 3.0} if soft else {}))
        b = self.m.body("body").id
        self.m.body_ipos[b] += physics.whole_robot_shift(self.m, b, 0.001) * np.array([fwd_mm, -right_mm, up_mm])
        self.d = mujoco.MjData(self.m)
        mujoco.mj_setConst(self.m, self.d)
        mujoco.mj_resetData(self.m, self.d)
        self.act = [[a for a in range(self.m.nu) if self.m.actuator_trnid[a, 0] == self.m.joint(n).id][0] for n in physics.JOINT_NAMES]
        self.pose = np.array(physics.STAND_POSE_DEG)
        physics.set_pose(self.m, self.d)
        self.wait(1.0)

    def wait(self, seconds):
        for _ in range(int(seconds / self.m.opt.timestep)):
            self.mj.mj_step(self.m, self.d)

    def move(self, pose, seconds):
        for p in smooth(self.pose, pose, max(1, int(seconds * 20))):
            self.d.ctrl[self.act] = np.radians(np.round(p))
            self.wait(0.05)
        self.pose = pose

    def attitude(self):
        w, x, y, z = self.d.qpos[3:7]
        return math.degrees(math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))), math.degrees(math.asin(2 * (w * y - z * x)))


class RealBittle:
    def __init__(self, robot):
        import robot as tool
        self.robot, self.tool = robot, tool
        r, p = tool.imu_attitude(robot)
        print(f"before: roll {r:+.1f} pitch {p:+.1f}")
        if max(abs(r), abs(p)) > 15:
            raise SystemExit("Bittle is not standing upright -- nothing was moved")
        robot.send("c\n")
        robot.wait_for("Calibration pose", 4.0)
        self.pose = np.zeros(8)
        self.move(np.array(physics.STAND_POSE_DEG), 3.0)
        self.wait(1.5)

    def wait(self, seconds):
        time.sleep(seconds)

    def move(self, pose, seconds):
        for p in smooth(self.pose, pose, max(1, int(seconds * 20))):
            by_dof = dict(zip(DOF, np.round(p).astype(int)))
            self.robot.send("M " + " ".join(str(by_dof[d]) for d in range(8, 16)) + "\n")
            self.robot.wait_for("walk joints:", 1.0)
            time.sleep(0.05)
        self.pose = pose

    def attitude(self):
        return self.tool.imu_attitude(self.robot)


def run(b, shifts, lift_mm, ramp, hold, quiet=False):
    """{(pair, shift): (roll, pitch) change while the pair is lifted}."""
    res = {}
    for s in shifts:
        b.move(pose_deg(s), 1.0)
        b.wait(hold)
        for name, legs in PAIRS.items():
            r0, p0 = b.attitude()
            b.move(pose_deg(s, legs, lift_mm), ramp)
            b.wait(hold)
            r, p = b.attitude()
            b.move(pose_deg(s), ramp)
            b.wait(hold)
            r1, p1 = b.attitude()
            dr, dp = r - (r0 + r1) / 2, p - (p0 + p1) / 2
            res[name, s] = (dr, dp)
            if not quiet:
                side = "level" if max(abs(dr), abs(dp)) < 1 else ("right" if dr > 0 else "left") + (" front" if dp > 0 else " rear")
                print(f"body {s:+5.1f} mm | lifted {name}: stance roll {r0:+.1f} pitch {p0:+.1f} -> roll {dr:+5.1f} pitch {dp:+5.1f}  tips to the {side}", flush=True)
    return res


def run_extended(b, bends, ramp, hold, repeat=1):
    """Legs straight, then bend the lower legs of one diagonal: Bittle tips to the side of its weight."""
    b.move(EXTENDED, 4.0)
    b.wait(2.0)
    for _ in range(repeat):
        for bend in bends:
            for name, legs in PAIRS.items():
                r0, p0 = b.attitude()
                if max(abs(r0), abs(p0)) > 12:
                    print(f"leaning too far (roll {r0:+.1f} pitch {p0:+.1f}) -- stopping here")
                    return
                b.move(extended_deg(legs, bend), ramp)
                b.wait(hold)
                r, p = b.attitude()
                b.move(EXTENDED, ramp)
                b.wait(hold)
                side = ("right" if r > r0 else "left") + (" front" if p > p0 else " rear")
                print(f"lower legs {name} bent {bend:.0f} deg: before roll {r0:+.1f} pitch {p0:+.1f} -> roll {r - r0:+5.1f} pitch {p - p0:+5.1f}  tips to the {side}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--com-right", type=float, default=0.0)
    ap.add_argument("--fwd", type=float, default=0.0)
    ap.add_argument("--up", type=float, default=0.0)
    ap.add_argument("--bt", action="store_true")
    ap.add_argument("--bt-mac")
    ap.add_argument("--port", default="/dev/ttyACM0")
    ap.add_argument("--bend", type=float, nargs="+", metavar="DEG", help="legs straight, bend the lower legs of each diagonal by this")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--shift", type=float, nargs="+", default=[0.0])
    ap.add_argument("--lift", type=float, default=10.0, help="[mm]")
    ap.add_argument("--ramp", type=float, default=1.0, help="[s]")
    ap.add_argument("--hold", type=float, default=1.5, help="[s]")
    a = ap.parse_args()
    if a.sim:
        if a.bend:
            return run_extended(SimBittle(a.com_right, a.fwd, a.up), a.bend, a.ramp, a.hold, a.repeat)
        run(SimBittle(a.com_right, a.fwd, a.up), a.shift, a.lift, a.ramp, a.hold)
        return
    import robot as tool
    link = tool.open_robot(a)
    b = RealBittle(link)
    try:
        if a.bend:
            run_extended(b, a.bend, a.ramp, a.hold, a.repeat)
        else:
            run(b, a.shift, a.lift, a.ramp, a.hold)
    finally:
        b.move(np.array(physics.STAND_POSE_DEG), 3.0)
    print("Bittle holds the walking stance.")


if __name__ == "__main__":
    main()
