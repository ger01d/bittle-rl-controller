#!/usr/bin/env python3
"""Tap test: Bittle stands, you tap its body with a finger, the IMU records how it swings.

    python tools/tap_test.py --bt --out runs/taps.csv [--taps 8] [--timeout 120]     # developer firmware
    python tools/tap_test.py --show runs/taps.csv

Frequency and damping come from the gyro after the tap: damping ratio 1 = straight back to rest,
0.1 = swings on for several periods.
"""
import argparse
import csv
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
COLS = ["tap", "us", "gx", "gy", "gz", "ax", "ay", "az"]


def record(args):
    import lift_diagonals as L
    import robot as T
    link = T.open_robot(args)
    b = L.RealBittle(link)                        # slowly into the walking stance, then hold
    print("standing, roll/pitch %+.1f/%+.1f" % b.attitude())
    link.send(f"Y {args.taps} {args.timeout}\n")
    rows, t0 = [], time.time()
    while time.time() - t0 < args.timeout + 60:
        line = link.readline()
        if line.startswith("Y END"):
            break
        if line.startswith(("Y READY", "Y TAP", "Y ERR")):
            print(line, flush=True)
        elif line.startswith("Y ") and len(line.split()) == 9:
            rows.append([float(x) for x in line.split()[1:]])
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLS)
        w.writerows(rows)
    print(f"{len(rows)} samples -> {args.out}")


def swing(t, w):
    """Frequency [Hz], damping ratio, number of half swings above 10 % of the peak, time to calm [s]."""
    k = int(np.argmax(np.abs(w)))
    peak = abs(w[k])
    x, tx = w[k:] - np.median(w[-60:]), t[k:]
    zero = np.flatnonzero(np.diff(np.sign(x)) != 0)
    edges = np.r_[0, zero + 1, len(x)]
    ext = [(tx[a + int(np.argmax(np.abs(x[a:b])))], np.abs(x[a:b]).max()) for a, b in zip(edges[:-1], edges[1:]) if b > a]
    keep = [ext[0]]
    for e in ext[1:]:
        if e[1] < 0.1 * peak:
            break
        keep.append(e)
    calm = tx[np.flatnonzero(np.abs(x) > 0.1 * peak)[-1]] - tx[0]
    if len(keep) < 3:
        return np.nan, 1.0, len(keep), calm
    n = len(keep) - 1
    dec = np.log(keep[0][1] / keep[-1][1]) / n                     # per half swing
    return n / 2 / (keep[-1][0] - keep[0][0]), dec / np.hypot(np.pi, dec), len(keep), calm


def analyse(rows):
    """rows (n, 8) as recorded -> one dict per tap."""
    out = []
    for k in np.unique(rows[:, 0]):
        d = rows[rows[:, 0] == k]
        t, g = d[:, 1] / 1e6, d[:, 2:5] - np.median(d[:35, 2:5], 0)
        axis = int(np.argmax(np.abs(g[:, :2]).max(0)))
        f, z, n, calm = swing(t, g[:, axis])
        i = int(np.argmax(np.abs(g[:, axis])))
        first = g[np.flatnonzero(np.abs(g[:, axis]) > 0.3 * abs(g[i, axis]))[0], axis]
        side = {0: ("left", "right"), 1: ("back", "front")}[axis][int(first < 0)]
        out.append({"tap": int(k), "axis": ("roll", "pitch")[axis], "from": side, "peak": abs(g[i, axis]), "hz": f, "zeta": z, "half_swings": n, "calm_ms": 1000 * calm})
    return out


def show(rows):
    print(" tap  moved in  hit from   strength   swings per second   damping ratio   half swings   calm after")
    for r in analyse(rows):
        print(f"  {r['tap']:d}    {r['axis']:<6}   {r['from']:<6}    {r['peak']:5.0f} deg/s   {r['hz']:8.1f}          {r['zeta']:6.2f}         {r['half_swings']:3d}        {r['calm_ms']:5.0f} ms")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bt", action="store_true")
    p.add_argument("--bt-mac")
    p.add_argument("--port", default="/dev/ttyACM0")
    p.add_argument("--taps", type=int, default=8)
    p.add_argument("--timeout", type=int, default=120)
    p.add_argument("--out", default="runs/taps.csv")
    p.add_argument("--show", metavar="CSV")
    a = p.parse_args()
    if not a.show:
        record(a)
    show(np.loadtxt(a.show or a.out, delimiter=",", skiprows=1, ndmin=2))


if __name__ == "__main__":
    main()
