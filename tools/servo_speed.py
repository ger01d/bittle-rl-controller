"""Servo top speed from the step test of `robot.py servospeed`: python tools/servo_speed.py CSV [CSV ...]

Per joint and direction: slope of the middle part of the step (20-80 % of the way), and a fit of the actuator model
of the simulation, tau * dv/dt = vmax * clip((target - q) / clip_deg, -1, 1) - v, after a dead time.
MuJoCo: vmax = forcerange / damping, clip = forcerange / kp, tau = inertia / damping. The dead time contains the ~10 ms
the reading itself takes; that shifts the curve but does not change its slope. No load: only the leg itself is moved.
"""
import csv
import sys

import numpy as np

NAMES = {8: "upper front left", 9: "upper front right", 10: "upper back right", 11: "upper back left",
         12: "lower front left", 13: "lower front right", 14: "lower back right", 15: "lower back left"}


def step_curve(t_ms, size, vmax, tau_ms, dead_ms, clip_deg, dt=0.0005):
    """Angle moved [deg] at the times t_ms after a step of `size` deg."""
    n = int(max(np.max(t_ms), 1) / 1000 / dt) + 2
    q, v, out = 0.0, 0.0, np.zeros(n)
    for i in range(1, n):
        v += (vmax * np.clip((size - q) / clip_deg, -1, 1) - v) * (1 - np.exp(-dt * 1000 / tau_ms))
        q += v * dt
        out[i] = q
    return np.interp((np.asarray(t_ms) - dead_ms) / 1000, np.arange(n) * dt, out)


def slope(t_ms, moved, size):
    """deg/s between 20 % and 80 % of the way (None: fewer than 3 readings there)."""
    m = (moved > 0.2 * size) & (moved < 0.8 * size)
    return None if m.sum() < 3 or np.ptp(t_ms[m]) < 5 else float(np.polyfit(t_ms[m] / 1000, moved[m], 1)[0])


def fit(t_ms, moved, size):
    """(vmax [deg/s], tau [ms], dead time [ms], clip [deg], rms error [deg])."""
    from scipy.optimize import least_squares
    lo, hi = np.array([200.0, 0.5, 0.0, 1.0]), np.array([3000.0, 60.0, 60.0, 40.0])
    best = None
    for v0 in (450.0, 900.0, 1400.0):
        r = least_squares(lambda p: step_curve(t_ms, size, *p) - moved, [v0, 5.0, 10.0, 8.0], bounds=(lo, hi), x_scale=[300, 5, 10, 5],
                          loss="soft_l1", f_scale=3.0, diff_step=1e-3)
        best = r if best is None or r.cost < best.cost else best
    err = step_curve(t_ms, size, *best.x) - moved
    return (*map(float, best.x), float(np.sqrt((err ** 2).mean())))


def load(paths):
    rows = [r for p in paths for r in csv.DictReader(open(p))]
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def main(paths):
    d = load(paths)
    ok = np.isfinite(d["measured_deg"])
    print(f"{len(ok)} readings, {(~ok).sum()} without answer, battery {d['battery_v'].min():.2f}-{d['battery_v'].max():.2f} V")
    print(f"{'joint':<21}{'step':>12}{'slope deg/s':>13}{'model: top speed':>18}{'tau ms':>8}{'dead ms':>9}{'clip deg':>10}{'error deg':>11}{'end deg':>9}")
    tops = []
    for dof in np.unique(d["dof"]):
        for up in (True, False):
            m = ok & (d["dof"] == dof) & ((d["to_deg"] > d["from_deg"]) == up)
            if not m.any():
                continue
            size = abs(d["to_deg"][m][0] - d["from_deg"][m][0])
            t, moved = d["waited_us"][m] / 1000, (d["measured_deg"][m] - d["from_deg"][m]) * (1 if up else -1)
            s, f, end = slope(t, moved, size), fit(t, moved, size), moved[t > 190]
            tops.append(s if s else f[0])
            print(f"{NAMES[int(dof)]:<21}{d['from_deg'][m][0]:+5.0f} ->{d['to_deg'][m][0]:+4.0f}{'-' if s is None else f'{s:.0f}':>13}{f[0]:18.0f}{f[1]:8.1f}{f[2]:9.1f}{f[3]:10.1f}{f[4]:11.1f}"
                  f"{end.mean() if len(end) else np.nan:9.1f}")
            w = np.unique(d["wait_ms"][m])
            print("   moved after ms: " + "  ".join(f"{int(x)}: {moved[d['wait_ms'][m] == x].mean():.0f}" for x in w))
    print(f"\ntop speed (slope), median {np.median(tops):.0f} deg/s ({min(tops):.0f}-{max(tops):.0f}); model F1 446, crawl model 924, datasheet ~860")


if __name__ == "__main__":
    main(sys.argv[1:])
