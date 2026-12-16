#!/usr/bin/env python3
"""Does a policy stay on its feet? Many slightly different Bittles in the fast simulator (tools/fit_sim.cpp:
the robot's own firmware code), with the model values that reproduce the real robot: soft legs, grippy
paws, an angle error in every servo.

    python tools/robustness.py runs/my_run [more runs] [--robots 36] [--error 3] [--friction 2.0]

Per speed and trigger position: falls, typical largest tilt [deg] (median over the robots), roll rate [deg/s],
speed, paw clearance front / rear [mm], share of time with at least 3 paws on the floor, footfall the policy
commands: rear lag (0.25 = 4-beat walk, 0.5 = trot) and swing share (one leg at a time needs <= 0.25).
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fit_model as F  # noqa: E402

STEPS = 400
CASES = {   # (v, curvature, L2, R2), triggers 0 .. 1
    "walking": [(0.05, 0, 0, 0), (0.10, 0, 0, 0), (0.15, 0, 0, 0), (0.20, 0, 0, 0), (0.10, 2.5, 0, 0), (0.15, -2.5, 0, 0), (-0.05, 0, 0, 0), (-0.10, 0, 0, 0)],
    "crawling": [(0.05, 0, 1, 0), (0.10, 0, 1, 0), (0.15, 0, 1, 0), (-0.10, 0, 1, 0)],
    "half R2": [(0.03, 0, 0, 0.5), (0.05, 0, 0, 0.5), (0.10, 0, 0, 0.5), (0.15, 0, 0, 0.5), (0.10, 2.5, 0, 0.5), (-0.05, 0, 0, 0.5)],
    "full R2": [(0.03, 0, 0, 1), (0.05, 0, 0, 1), (0.08, 0, 0, 1), (0.10, 0, 0, 1), (0.15, 0, 0, 1), (0.10, 2.5, 0, 1), (0.10, -2.5, 0, 1), (-0.05, 0, 0, 1), (-0.08, 0, 0, 1)],
}


def robots(n, error_deg, friction, stiffness, seed=0):
    e = np.random.default_rng(seed).uniform(-error_deg, error_deg, (n, 8))
    return [{"stiffness": stiffness, "friction": friction, **{f"servo_{s}": float(x) for s, x in zip(F.SERVOS, row)}} for row in e]


def measure(r, v, kappa):
    """One rollout -> fell, largest tilt, roll rate, speed, clearance front / rear, >= 3 paws down, rear lag, swing share."""
    tilt = float(np.abs(r["true_roll"]).max())
    if not np.isfinite(tilt) or tilt > 60:
        return [1.0, min(tilt, 180.0) if np.isfinite(tilt) else 180.0] + [np.nan] * 7
    s = slice(100, None)
    x, y, yaw = r["x"][s], r["y"][s], np.radians(r["yaw"][s])
    if kappa:
        p = np.c_[x, y][::10]
        speed = np.sign(v) * np.linalg.norm(np.diff(p, axis=0), axis=1).sum() / ((len(p) - 1) * 0.2)
    else:
        h = np.angle(np.exp(1j * yaw).mean())
        speed = ((x[-1] - x[0]) * np.cos(h) + (y[-1] - y[0]) * np.sin(h)) / ((len(x) - 1) * 0.02)
    z = np.c_[r["zLF"], r["zRF"], r["zLB"], r["zRB"]][s]
    floor = np.percentile(z, 10, axis=0)
    clear = (np.percentile(z, 99, axis=0) - floor) * 1000
    up = z > floor + 0.003
    return [0.0, tilt, float(np.degrees(r["wx"][s].std())), float(speed), clear[:2].mean(), clear[2:].mean(),
            100.0 * (up.sum(1) <= 1).mean(), r["lag"][s].mean(), r["swing"][s].mean()]


def evaluate(run, n=36, error_deg=3.0, friction=2.0, stiffness=3.0, groups=None):
    with open(os.path.join(run, "config.json")) as f:
        c = json.load(f)["command"]
    sim, rob, out = F.Simulator(run), robots(n, error_deg, friction, stiffness), {}
    for g, cases in CASES.items():
        if groups and g not in groups:
            continue
        dmax, lmax = c.get("drop_max_cm", 0.0), c.get("lift_max_cm", 0.0)
        cases = [k for k in cases if (not k[2] or dmax) and (not k[3] or lmax)]
        cmds = [np.tile([v, v * k, d * dmax, li * lmax], (STEPS, 1)).astype(float) for v, k, d, li in cases]
        res = sim.run([(p, cm, i) for cm in cmds for i, p in enumerate(rob)])
        for j, case in enumerate(cases):
            out[g, case] = np.array([measure(r, case[0], case[1]) for r in res[n * j:n * j + n]])
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+")
    p.add_argument("--robots", type=int, default=36)
    p.add_argument("--error", type=float, default=3.0, help="servo angle errors +- [deg]")
    p.add_argument("--friction", type=float, default=2.0)
    p.add_argument("--stiffness", type=float, default=3.0, help="soft legs [N m/rad], 0 = rigid")
    p.add_argument("--groups", nargs="+", choices=list(CASES))
    a = p.parse_args()
    for run in a.runs:
        print(f"\n{run}: {a.robots} robots, servo errors +-{a.error:g} deg, friction {a.friction:g}")
        print("                        falls  largest tilt  roll rate   speed    clearance  >=3 paws  rear lag  swing")
        for (g, (v, k, _, _)), m in evaluate(run, a.robots, a.error, a.friction, a.stiffness, a.groups).items():
            q = np.nanmedian(m, 0) if (m[:, 0] == 0).any() else np.r_[np.nanmedian(m[:, :2], 0), [np.nan] * 7]
            print(f"  {g:<9} {v:+.2f} {f'curve {k:+.1f}' if k else '':<11}{int(m[:, 0].sum()):3d}     {q[1]:4.0f}         {q[2]:4.0f}      {q[3]:+.3f}   {q[4]:3.0f} / {q[5]:3.0f}    {q[6]:3.0f} %     {q[7]:.2f}    {q[8]:.2f}", flush=True)


if __name__ == "__main__":
    main()
