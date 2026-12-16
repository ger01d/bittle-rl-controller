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
    link.send("\n")                               # ends a recording that is still waiting
    time.sleep(0.5)
    list(link.lines_for(0.5))
    if args.stay:
        print("attitude, nothing moved: %+.1f/%+.1f" % T.imu_attitude(link))
    else:
        b = L.RealBittle(link)                    # slowly into the walking stance, then hold
        if args.straight:
            b.move(L.EXTENDED, 4.0)
            b.wait(2.0)
        print("standing%s, roll/pitch %+.1f/%+.1f" % ((" on straight legs" if args.straight else "",) + tuple(b.attitude())))
    rows, t0, n = [], time.time(), 0               # one tap per request: longer answers get lost on Bluetooth
    while n < args.taps and time.time() - t0 < args.timeout:
        link.send("Y 1 %d\n" % max(5, int(args.timeout - (time.time() - t0))))
        one = []
        while True:
            line = link.readline()
            if line.startswith("Y END"):
                break
            if line.startswith("Y ERR"):
                raise SystemExit(line)
            if line.startswith("Y ") and len(line.split()) == 9:
                one.append([n + 1.0] + [float(x) for x in line.split()[2:]])
            if time.time() - t0 > args.timeout + 20:
                break
        if one:
            n += 1
            rows += one
            print(f"tap {n}: {len(one)} samples", flush=True)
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


def vertical(rows):
    """Up-and-down movement after a tap from above, from the accelerometer -> one dict per tap."""
    out = []
    for k in np.unique(rows[:, 0]):
        d = rows[rows[:, 0] == k]
        a = (d[:, 7] - np.median(d[:35, 7])) * 9.81
        f, z, n, calm = swing(d[:, 1] / 1e6, a)
        g = np.abs(d[:, 2:4] - np.median(d[:35, 2:4], 0)).max()
        out.append({"tap": int(k), "peak": np.abs(a).max(), "hz": f, "zeta": z, "half_swings": n, "calm_ms": 1000 * calm, "turn": g})
    return out


def show_vertical(rows):
    print(" tap   jolt up/down   swings per second   damping ratio   half swings   calm after   turned (off-centre)")
    for r in vertical(rows):
        print(f"  {r['tap']:d}    {r['peak']:5.1f} m/s2    {r['hz']:8.1f}          {r['zeta']:6.2f}         {r['half_swings']:3d}        {r['calm_ms']:5.0f} ms     {r['turn']:4.0f} deg/s")


def show(rows):
    print(" tap  moved in  hit from   strength   swings per second   damping ratio   half swings   calm after")
    for r in analyse(rows):
        print(f"  {r['tap']:d}    {r['axis']:<6}   {r['from']:<6}    {r['peak']:5.0f} deg/s   {r['hz']:8.1f}          {r['zeta']:6.2f}         {r['half_swings']:3d}        {r['calm_ms']:5.0f} ms")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bt", action="store_true")
    p.add_argument("--bt-mac")
    p.add_argument("--port", default="/dev/ttyACM0")
    p.add_argument("--stay", action="store_true", help="Bittle already stands: do not move it")
    p.add_argument("--straight", action="store_true", help="stand on straight legs")
    p.add_argument("--above", action="store_true", help="taps from above: evaluate the up-and-down movement")
    p.add_argument("--taps", type=int, default=8)
    p.add_argument("--timeout", type=int, default=120)
    p.add_argument("--out", default="runs/taps.csv")
    p.add_argument("--show", metavar="CSV")
    a = p.parse_args()
    if not a.show:
        record(a)
    (show_vertical if a.above else show)(np.loadtxt(a.show or a.out, delimiter=",", skiprows=1, ndmin=2))


if __name__ == "__main__":
    main()
