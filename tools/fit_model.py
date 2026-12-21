#!/usr/bin/env python3
"""Fit the robot model to walking telemetry: soft upper legs, joint play, weight offset, IMU zero, ...

    python tools/fit_model.py --run runs/X --robot runs/X/robot/a.csv [b.csv ...] [--lift 0 1 ...] [--drop ...]
        [--fit stiffness play com imu ...] [--fix stiffness=3 ...] [--holdout c.csv ...] [--selftest]

The same policy walks the recorded command sequence in the simulation (tools/fit_sim.cpp: the firmware's
own policy core + MuJoCo + the robot's IMU filter). Robot and simulation are compared per command segment,
over one gait cycle (the telemetry holds the cycle time, so the gait phase is known at every step):
  lean     mean roll [deg], + = right side down
  side     how far it rolls to the left and to the right (5th / 95th percentile) [deg]
  roll     roll rate over the gait cycle (raw gyro) [deg/s]: size and shape
  pitch    the same for the pitch rate
The search is random sampling followed by narrowing around the best; the spread of the good solutions
shows what the recordings can tell apart.
"""
import argparse
import csv
import itertools
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from bittle_rl_controller import physics  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DT, BINS, SETTLE = 0.02, 20, 60
COLS = ("roll", "pitch", "wx", "wy", "phase", "true_roll", "x", "y", "yaw", "zLF", "zRF", "zLB", "zRB", "lag", "swing")
SERVOS = ("LFs", "LFe", "RFs", "RFe", "LBh", "LBk", "RBh", "RBk")
# name: (default, low, high, unit)
PARAMS = {
    "stiffness": (0.0, 1.0, 6.0, "N m/rad"), "damping": (0.003, 0.001, 0.02, "N m s/rad"),
    "play": (0.0, 0.0, 6.0, "deg"), "com": (0.0, -10.0, 10.0, "mm left"), "batt": (0.0, -8.0, 8.0, "mm fwd"),
    "height": (0.0, -5.0, 20.0, "mm up"),
    "imu": (0.0, -4.0, 4.0, "deg"), "slope_x": (0.0, -2.0, 2.0, "deg"), "slope_y": (0.0, -2.0, 2.0, "deg"),
    "upper_R": (0.0, -4.0, 4.0, "deg"), "lower_R": (0.0, -4.0, 4.0, "deg"),
    **{f"servo_{n}": (0.0, -3.0, 3.0, "deg") for n in SERVOS}, "friction": (1.0, 0.5, 1.2, ""),
    "paw_t": (0.005, 0.005, 0.05, "s"), "paw_d": (1.0, 0.1, 1.0, ""), "kp": (5.0, 0.5, 10.0, "N m/rad"),
    "gear": (0.0, 0.0, 4.0, "deg"), "knee_stiffness": (0.0, 0.2, 6.0, "N m/rad"), "knee_damping": (0.001, 0.0001, 0.01, "N m s/rad"),
    "filter": (1.0, 0.0, 1.0, ""),
    "force": (0.3, 0.1, 1.0, "N m"), "armature": (1.0, 0.1, 3.0, "x"), "sdamp": (1.0, 0.3, 3.0, "x"),
    "body_g": (111.0, 80.0, 130.0, "g"), "battery_g": (68.0, 40.0, 80.0, "g"),
}
ORDER = ("stiffness", "damping", "play", "com", "batt", "height", "imu", "slope_x", "slope_y", "upper_R", "lower_R",
         *(f"servo_{n}" for n in SERVOS), "friction", "paw_t", "paw_d", "kp", "gear", "knee_stiffness", "knee_damping", "filter",
         "force", "armature", "sdamp", "body_g", "battery_g")


class Simulator:
    def __init__(self, run_dir, workdir=None, workers=None):
        import mujoco
        from bittle_rl_controller import export
        self.dir = workdir or tempfile.mkdtemp(prefix="fit_model_")
        self.workers = workers or os.cpu_count()
        pack, _ = export.build_pack(run_dir)
        self.blob = os.path.join(self.dir, "policy.bin")
        with open(self.blob, "wb") as f:
            f.write(export.pack_bin(pack))
        mj = os.path.dirname(mujoco.__file__)
        lib = [os.path.join(mj, f) for f in os.listdir(mj) if f.startswith("libmujoco.so")][0]
        defs = ["-DPOLICY_IK", "-DIK_PHASE_SHIFT_ON", "-DIK_GAIT_FAMILY"]
        if pack.ik.get("drop_max_cm"):
            defs.append(f"-DIK_DROP_MAX_CM={pack.ik['drop_max_cm']}f")
        if pack.ik.get("lift_max_cm"):
            defs.append(f"-DIK_LIFT_MAX_CM={pack.ik['lift_max_cm']}f")
        if abs(pack.ik.get("s_min", 0.2) - 0.2) > 1e-9:
            defs.append(f"-DIK_S_MIN={pack.ik['s_min']}f")
        if pack.ik.get("lean"):
            defs.append(f"-DIK_LEAN={int(pack.ik['lean'])}")
        self.exe = os.path.join(self.dir, "fit_sim")
        subprocess.run(["g++", "-O2", "-std=c++17", *defs, f"-I{mj}/include", "-o", self.exe,
                        os.path.join(ROOT, "tools", "fit_sim.cpp"), lib, f"-Wl,-rpath,{mj}"], check=True)
        with open(os.path.join(run_dir, "config.json")) as f:
            model = json.load(f)["model"]
        self.xml = {}
        for flex, play, knee in itertools.product((0, 1), repeat=3):     # the passive joints exist only where they are used
            path = os.path.join(self.dir, f"model_{flex}{play}{knee}.xml")
            with open(path, "w") as f:
                f.write(physics.build_model_xml({**model, "leg_flex_stiffness": 3.0 * flex, "leg_play_deg": 1.0 * play,
                                                 "knee_flex_stiffness": 3.0 * knee}))
            self.xml[flex, play, knee] = path

    def run(self, jobs):
        """jobs: [(params dict, commands (T, 4) [vx, omega, drop, lift], seed)] -> list of {column: (T,)}."""
        files = {}

        def one(job):
            par, cmd, seed = job
            v = {**{k: p[0] for k, p in PARAMS.items()}, **par}
            xml = self.xml[int(v["stiffness"] > 0), int(v["play"] > 0.02), int(v["knee_stiffness"] > 0)]
            line = " ".join(f"{v[k]:.8g}" for k in ORDER) + f" {seed}\n"
            r = subprocess.run([self.exe, self.blob, xml, files[id(cmd)]], input=line.encode(), capture_output=True, check=True)
            return dict(zip(COLS, np.frombuffer(r.stdout, np.float32).reshape(len(cmd), len(COLS)).T))
        for _, cmd, _ in jobs:
            if id(cmd) not in files:
                files[id(cmd)] = os.path.join(self.dir, f"cmd_{len(files)}.txt")
                np.savetxt(files[id(cmd)], cmd, fmt="%.8g")
        with ThreadPoolExecutor(self.workers) as ex:
            return list(ex.map(one, jobs))


def load_robot(path, drop=0.0, lift=0.0):
    """Telemetry CSV of tools/robot.py -> commands and the compared signals."""
    from bittle_rl_controller.env import ANG_FACTOR
    from bittle_rl_controller.ik_gait_gen import T_MAX, T_MIN
    with open(path) as f:
        rows = list(csv.reader(f))
    c, d = {n: i for i, n in enumerate(rows[0])}, np.array(rows[1:], float)
    w, x, y, z = (d[:, c[f"quat_{k}"]] for k in "wxyz")
    T = T_MIN + (d[:, c["last_act_6"]] + 1) / 2 * (T_MAX - T_MIN)      # obs[28]: applied cycle time
    phase = np.r_[0.0, np.cumsum(DT / T[1:])] % 1.0                    # the policy starts at phase 0
    n = len(d)
    return {"name": os.path.basename(path), "cmd": np.c_[d[:, c["cmd_vx"]], d[:, c["cmd_yaw"]], np.full(n, drop), np.full(n, lift)],
            "roll": np.degrees(np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))),
            "pitch": np.degrees(np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))),
            "wx": d[:, c["angvel_x"]] / ANG_FACTOR, "wy": d[:, c["angvel_y"]] / ANG_FACTOR, "phase": phase}


def segments(cmd):
    """[(start, stop)] of constant, walking commands."""
    edge = np.flatnonzero((np.abs(np.diff(cmd, axis=0)) > 1e-6).any(1)) + 1
    b = np.r_[0, edge, len(cmd)]
    return [(int(p), int(q)) for p, q in zip(b[:-1], b[1:]) if q - p >= SETTLE + 60 and abs(cmd[p, 0]) >= 0.02]


def features(sig, segs):
    """Per segment: lean, roll-rate and pitch-rate profile over the gait cycle [deg/s], worst roll."""
    out = []
    for a, b in segs:
        s = slice(a + SETTLE, b)
        if not np.isfinite(sig["roll"][a:b]).all():                    # unstable simulation
            nan = np.full(BINS, np.nan)
            out.append({"lean": np.nan, "left": np.nan, "right": np.nan, "wx": nan, "wy": nan, "worst": np.nan, "size": np.nan, "size_pitch": np.nan})
            continue
        k = np.minimum((sig["phase"][s] * BINS).astype(int), BINS - 1)
        n = np.maximum(np.bincount(k, minlength=BINS), 1)
        prof = [np.degrees(np.bincount(k, sig[c][s], BINS) / n) for c in ("wx", "wy")]
        lo, hi = np.percentile(sig["roll"][s], (5, 95))
        out.append({"lean": float(np.mean(sig["roll"][s])), "left": float(-lo), "right": float(hi), "wx": prof[0], "wy": prof[1],
                    "worst": float(np.abs(sig["roll"][a:b]).max()),
                    "size": float(np.degrees(np.std(sig["wx"][s]))), "size_pitch": float(np.degrees(np.std(sig["wy"][s])))})
    return out


def distance(f, g):
    """Squared differences robot f / simulation g in units of what counts as a good match
    (lean 1 deg, roll to the left / right 3 deg, size 20 %, shape 40 % of the robot's)."""
    def rel(key):
        return np.sqrt(np.mean((f[key] - g[key]) ** 2)) / max(np.sqrt(np.mean(f[key] ** 2)), 3.0)
    terms = {"lean": (f["lean"] - g["lean"]) / 1.0,
             "side": np.hypot(f["left"] - g["left"], f["right"] - g["right"]) / 3.0, "roll size": np.log(g["size"] / f["size"]) / 0.2,
             "pitch size": np.log(g["size_pitch"] / f["size_pitch"]) / 0.2,
             "roll shape": rel("wx") / 0.4, "pitch shape": rel("wy") / 0.4}
    return {k: float(min(v * v, 25.0)) if np.isfinite(v) else 25.0 for k, v in terms.items()}


class Fit:
    def __init__(self, sim, robots, seeds=2):
        self.sim, self.robots, self.seeds = sim, robots, seeds
        self.segs = [segments(r["cmd"]) for r in robots]
        self.target = [features(r, s) for r, s in zip(robots, self.segs)]

    def predict(self, pars):
        """[params] -> per params, per robot run, per segment: features averaged over the start seeds."""
        jobs = [(p, r["cmd"], s) for p in pars for r in self.robots for s in range(self.seeds)]
        res, it = self.sim.run(jobs), 0
        out = []
        for _ in pars:
            runs = []
            for segs in self.segs:
                fs = [features(res[it + s], segs) for s in range(self.seeds)]
                it += self.seeds
                runs.append([{k: np.mean([f[i][k] for f in fs], axis=0) for k in fs[0][i]} for i in range(len(segs))])
            out.append(runs)
        return out

    def losses(self, pars):
        out = []
        for runs in self.predict(pars):
            t = [distance(f, g) for tr, rr in zip(self.target, runs) for f, g in zip(tr, rr)]
            out.append({k: float(np.mean([d[k] for d in t])) for k in t[0]})
        return out

    def search(self, names, fixed, first=240, rounds=5, batch=96, rng=None, log=print):
        rng = rng or np.random.default_rng(0)
        lo, hi = (np.array([PARAMS[n][i] for n in names]) for i in (1, 2))
        X = lo + rng.random((first, len(names))) * (hi - lo)
        allx, ally = np.empty((0, len(names))), np.empty(0)
        for r in range(rounds + 1):
            y = np.array([sum(d.values()) for d in self.losses([{**fixed, **dict(zip(names, x))} for x in X])])
            allx, ally = np.vstack([allx, X]), np.r_[ally, y]
            top = allx[np.argsort(ally)[:16]]
            log(f"  round {r}: best {ally.min():.2f}  " + "  ".join(f"{n} {v:+.2f}" for n, v in zip(names, top[0])))
            sd = np.maximum(top.std(0), 0.01 * (hi - lo))
            X = np.clip(top[rng.integers(0, 8, batch)] + rng.normal(size=(batch, len(names))) * sd * 0.8, lo, hi)
        o = np.argsort(ally)
        return dict(zip(names, allx[o[0]])), float(ally[o[0]]), allx[o], ally[o]


def report(fit, par, title):
    print(f"\n{title}\n  run / command                      lean robot sim    roll size robot sim [deg/s]   pitch size robot sim   roll shape err   worst roll robot sim")
    for r, tr, gr, segs in zip(fit.robots, fit.target, fit.predict([par])[0], fit.segs):
        for f, g, (a, _) in zip(tr, gr, segs):
            v, w, d, li = r["cmd"][a]
            e = np.sqrt(np.mean((f["wx"] - g["wx"]) ** 2)) / max(np.sqrt(np.mean(f["wx"] ** 2)), 1e-6)
            print(f"  {r['name'][:17]:<17} v{v:+.2f} k{(w / v if v else 0):+4.1f} d{d:.0f} l{li:.0f}  {f['lean']:+5.1f} {g['lean']:+5.1f}      {f['size']:6.1f} {g['size']:6.1f}"
                  f"                {f['size_pitch']:6.1f} {g['size_pitch']:6.1f}            {100 * e:4.0f} %           {f['worst']:5.1f} {g['worst']:5.1f}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True)
    p.add_argument("--robot", nargs="+", required=True, metavar="CSV")
    p.add_argument("--lift", type=float, nargs="+", default=[0.0], help="lift [cm] of the recordings (one or one per file)")
    p.add_argument("--drop", type=float, nargs="+", default=[0.0])
    p.add_argument("--fit", nargs="+", default=["com", "imu", "stiffness"], choices=list(PARAMS))
    p.add_argument("--fix", nargs="*", default=[], metavar="NAME=VALUE")
    p.add_argument("--first", type=int, default=240)
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--selftest", action="store_true", help="fit simulated recordings with known values first")
    a = p.parse_args()
    fixed = {k: float(v) for k, v in (x.split("=") for x in a.fix)}
    n = len(a.robot)
    robots = [load_robot(f, (a.drop * n)[i], (a.lift * n)[i]) for i, f in enumerate(a.robot)]
    sim = Simulator(a.run)
    if a.selftest:
        rng = np.random.default_rng(5)
        truth = {**fixed, **{k: PARAMS[k][1] + (0.2 + 0.6 * rng.random()) * (PARAMS[k][2] - PARAMS[k][1]) for k in a.fit}}
        rec = sim.run([(truth, r["cmd"], 77) for r in robots])
        fake = [{**s, "cmd": r["cmd"], "name": "simulated"} for s, r in zip(rec, robots)]
        best, loss, *_ = Fit(sim, fake).search(a.fit, fixed, a.first, a.rounds)
        print("self-test  " + "  ".join(f"{k}: true {truth[k]:+.2f} found {best[k]:+.2f}" for k in a.fit) + f"  loss {loss:.2f}")
        return
    fit = Fit(sim, robots)
    nominal = {**fixed, "imu": 0.0}
    print("loss with the model as it is:", {k: round(v, 2) for k, v in fit.losses([fixed])[0].items()})
    best, loss, xs, ys = fit.search(a.fit, fixed, a.first, a.rounds)
    print(f"\nbest loss {loss:.2f}:", {k: round(v, 2) for k, v in fit.losses([{**fixed, **best}])[0].items()})
    good = xs[ys < loss * 1.1 + 0.1]
    for i, k in enumerate(a.fit):
        print(f"  {k:<10} {best[k]:+7.2f} {PARAMS[k][3]:<10} equally good: {good[:, i].min():+.2f} .. {good[:, i].max():+.2f}")
    report(fit, nominal, "Model as it is")
    report(fit, {**fixed, **best}, "Fitted model")


if __name__ == "__main__":
    main()
