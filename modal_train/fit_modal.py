"""Fit the robot model to taps and walking recordings on many Modal CPU cores (no GPU).

    modal run modal_train/fit_modal.py --robot "ff/a.csv,ff/b.csv@5.0"       (@5.0: only the first 5 s)
        [--run pretrained/bittle_crawl --blob runs/feedforward_zero/export/policy.bin]
        [--fit stiffness,damping,friction,servo,gear] [--fix "friction=0.8"] [--rounds 6] [--size 960]

        [--vmax 1322 --clip 26]                                               (servo held at the measured speed)

Random candidates first, then narrowing around the best ones. --robot holds feed-forward recordings (a zero
network, --blob), so no control loop can hide or cause a shake. At the end: recordings and falls with
policies (CHECKS), which are NOT part of the fit -- an independent check.
"""
import json
import math
import sys
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
REMOTE = "/root/fit"
BATCH, CORES = 40, 8

app = modal.App("bittle-model-fit")
image = (
    modal.Image.debian_slim(python_version="3.12").apt_install("g++").pip_install("mujoco==3.8.1", "numpy")
    .add_local_dir(str(ROOT / "bittle_rl_controller"), f"{REMOTE}/bittle_rl_controller", ignore=["__pycache__", "*.pyc"])
    .add_local_dir(str(ROOT / "tools"), f"{REMOTE}/tools", ignore=["__pycache__", "*.pyc"])
    .add_local_file(str(ROOT / "firmware/bittle_rl_dualshock/policy_core.h"), f"{REMOTE}/firmware/bittle_rl_dualshock/policy_core.h")
    .add_local_file(str(ROOT / "firmware/bittle_rl_dualshock/imu_filter.h"), f"{REMOTE}/firmware/bittle_rl_dualshock/imu_filter.h")
)
RANGES = {   # low, high, logarithmic
    "stiffness": (0.3, 6.0, True), "damping": (0.0003, 0.01, True), "knee_stiffness": (0.3, 10.0, True), "knee_damping": (0.0002, 0.01, True),
    "play": (0.0, 4.0, False), "paw_t": (0.005, 0.10, True), "paw_d": (0.1, 1.0, True),
    "friction": (0.5, 1.0, False), "servo": (0.0, 3.0, False), "kp": (0.5, 10.0, True), "gear": (0.0, 2.2, False),   # felt by hand: 1-2 deg
    "force": (0.2, 0.6, False), "armature": (0.2, 4.0, True), "sdamp": (0.5, 4.0, True),
    "com": (-1.0, 1.0, False), "batt": (-7.0, 4.0, False), "height": (-3.0, 10.0, False),   # centre of gravity [mm]; sideways only +-1: Bittle stands level on straight legs (test 2026-12-16)
}
# name: (run, recording or (speed, lift), on the robot, tilt filter of the firmware: 2 = old strong pull, 1 = new gentle one)
CHECKS = {
    "softlegs 0.05": ("runs/crawl_softlegs_s1", "runs/compare_20261217/soft_straight005.csv", None, 2.0),
    "softlegs 0.10": ("runs/crawl_softlegs_s1", "runs/compare_20261217/soft_straight010.csv", None, 2.0),
    "softlegs left": ("runs/crawl_softlegs_s1", "runs/compare_20261217/soft_left010.csv", None, 2.0),
    "sidelegs 0.05": ("runs/crawl_sidelegs_s1", "runs/compare_20261217/side_straight005.csv", None, 2.0),
    "sidelegs 0.10": ("runs/crawl_sidelegs_s1", "runs/compare_20261217/side_straight010.csv", None, 2.0),
    "R2 off 0.05": ("runs/bittle_step_s1", (0.05, 0.0), "walks", 2.0), "half R2 0.05": ("runs/bittle_step_s1", (0.05, 1.0), "fell", 2.0),
    "full R2 0.05": ("runs/bittle_step_s1", (0.05, 2.0), "always falls", 2.0),
    "1.1 at 0.10": ("pretrained/bittle_crawl", (0.10, 0.0), "never falls", 2.0), "1.1 at 0.20": ("pretrained/bittle_crawl", (0.20, 0.0), "never falls", 2.0),
    # 2026-12-19, new tilt calculation
    "step_bal_s1 full R2 0.05": ("runs/step_bal_s1", (0.05, 1.75), "rolls over", 1.0),
    "step_slow_s1 full R2 0.05": ("runs/step_slow_s1", (0.05, 1.75), "rolls over", 1.0),
    "step_slow_s1 R2 off 0.05": ("runs/step_slow_s1", (0.05, 0.0), "walks", 1.0),
    "balance_s1 at 0.10": ("runs/balance_s1", (0.10, 0.0), "never falls", 1.0),
}


def _job(args):
    sys.path[:0] = [REMOTE, f"{REMOTE}/tools"]
    import fit_worker
    kind, payload, cand = args
    try:
        return (fit_worker.score if kind == "score" else fit_worker.check)(payload, cand)
    except Exception as exc:  # one bad candidate must not stop the fit
        return {"total": 999.0, "error": repr(exc)[:300]}


@app.function(image=image, cpu=CORES, memory=4096, timeout=1200, max_containers=12)
def evaluate(kind, payload, cands):
    import multiprocessing as mp
    global _pool
    if "_pool" not in globals():
        _pool = mp.Pool(CORES)
    return _pool.map(_job, [(kind, payload, c) for c in cands], chunksize=1)


def build_payload(run, blob, robot):
    sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
    import numpy as np

    import fit_model as F
    from bittle_rl_controller import export
    pol = {}

    def policy(r, data=None):
        pack, _ = export.build_pack(str(ROOT / r))
        defs = [f"-DIK_{k}_MAX_CM={pack.ik[v]}f" for k, v in (("DROP", "drop_max_cm"), ("LIFT", "lift_max_cm")) if pack.ik.get(v)]
        defs += [f"-DIK_S_MIN={pack.ik['s_min']}f"] if abs(pack.ik.get("s_min", 0.2) - 0.2) > 1e-9 else []
        defs += [f"-DIK_LEAN={int(pack.ik['lean'])}"] if pack.ik.get("lean") else []
        return data or export.pack_bin(pack), defs, json.load(open(ROOT / r / "config.json"))["model"]
    pol["walk"] = policy(run, Path(ROOT / blob).read_bytes() if blob else None)
    walks, names = [], []
    for f in robot:
        f, _, weight = f.partition("~")            # file[@seconds][#policy.bin][~weight]: weight of this recording in the score
        f, _, gait = f.partition("#")              # #policy.bin: recorded with another feed-forward gait
        f, _, until = f.partition("@")
        key = "walk"
        if gait:
            key = "walk " + gait
            pol.setdefault(key, policy(run, Path(ROOT / gait).read_bytes()))
        rec = F.load_robot(str(ROOT / f))
        n = int(float(until) / F.DT) if until else len(rec["cmd"])
        rec = {k: v if k == "name" else v[:n] for k, v in rec.items()}
        segs = F.segments(rec["cmd"])
        assert len(segs) == 1, (f, segs)
        walks.append((rec["cmd"], F.features(rec, segs), key, float(weight or 1.0)))
        names.append(rec["name"])
        g = walks[-1][1][0]
        print(f"  {rec['name']}: roll rate {g['size']:.0f}, pitch rate {g['size_pitch']:.0f} deg/s, swing {g['left'] + g['right']:.0f} deg")
    checks, real = [], {}
    for name, (r, what, seen, filt) in CHECKS.items():
        pol.setdefault(r, policy(r))
        if isinstance(what, str):
            rec = F.load_robot(str(ROOT / what))
            cmd, seen = rec["cmd"], f"{np.degrees(np.std(rec['wx'][F.SETTLE:])):.0f} deg/s"
        else:
            cmd = np.tile([what[0], 0.0, 0.0, what[1]], (400, 1)).astype(float)
        checks.append((name, r, cmd, filt))
        real[name] = seen
    return {"policies": pol, "walks": walks, "checks": checks}, names, real


def measured_servo(c, vmax=0.0, clip=0.0):
    """Hold the servo at the measured step response (tools/servo_speed.py) whatever its force: vmax = top speed without
    load [deg/s] -> damping = force / vmax; clip = distance to the target where it starts to slow down [deg] -> kp = force / clip."""
    c = dict(c)
    if vmax > 0:
        c["sdamp"] = c["force"] / math.radians(vmax) / 0.0186        # factor on the damping of bittle.xml
    if clip > 0:
        c["kp"] = c["force"] / math.radians(clip)
    return c


@app.local_entrypoint()
def main(robot: str, run: str = "pretrained/bittle_crawl", blob: str = "runs/feedforward_zero/export/policy.bin",
         fit: str = "stiffness,damping,play,gear,friction,servo,kp,batt,height",
         fix: str = "", rounds: int = 6, size: int = 960, out: str = "runs/_logs/fit_modal.json", seed: int = 0,
         solver: str = "exact", vmax: float = 0.0, clip: float = 0.0):
    import time

    import numpy as np
    base = {"stiffness": 3.0, "damping": 0.003, "knee_stiffness": 0.0, "knee_damping": 0.001, "play": 0.0, "paw_t": 0.005, "paw_d": 1.0,
            "friction": 1.0, "servo": 0.0, "kp": 5.0, "gear": 0.0, "com": 0.0, "batt": 0.0, "height": 0.0,
            "force": 0.3, "armature": 1.0, "sdamp": 1.0, "body_g": 111.0, "battery_g": 68.0}
    known = {"weaker spring": {**base, "stiffness": 0.85, "damping": 0.001, "paw_t": 0.03},
             "only soft sideways": {**base, "stiffness": 0.8, "damping": 0.0005},
             "soft sideways, 3 mm back": {**base, "stiffness": 0.8, "damping": 0.0005, "batt": -3.0}}
    base.update({k: float(v) for k, v in (x.split("=") for x in fix.split(",") if x)})
    names = [n for n in fit.split(",") if n not in {x.split("=")[0] for x in fix.split(",") if x}]
    payload, walk_names, real = build_payload(run, blob, robot.split(","))
    payload["solver"] = solver          # "exact" (60 iterations, elliptic) | "train" (the training's solver, bittle.xml)
    print(f"contact solver: {solver}", flush=True)
    lo, hi, log = (np.array([RANGES[n][i] for n in names]) for i in range(3))
    lo, hi = np.where(log, np.log(lo), lo), np.where(log, np.log(hi), hi)

    def cand(x):
        return measured_servo({**base, **{n: float(np.exp(v) if g else v) for n, v, g in zip(names, x, log)}}, vmax, clip)

    def run_all(kind, cands):
        parts = [cands[i:i + BATCH] for i in range(0, len(cands), BATCH)]
        return [r for part in evaluate.starmap([(kind, payload, p) for p in parts]) for r in part]
    rng, t0 = np.random.default_rng(seed), time.time()
    X, allx, allr = lo + rng.random((size, len(names))) * (hi - lo), [], []
    for r in range(rounds):
        res = run_all("score", [cand(x) for x in X])
        allx += list(X)
        allr += res
        bad = [x["error"] for x in res if "error" in x]
        y = np.array([x["total"] for x in allr])
        order = np.argsort(y)
        top = np.array(allx)[order[:40]]
        print(f"round {r + 1}: {len(allr)} candidates, best {y[order[0]]:.2f}, 40th {y[order[39]]:.2f}, {time.time() - t0:.0f} s"
              + (f", {len(bad)} errors: {bad[0]}" if bad else ""), flush=True)
        sd = np.maximum(top.std(0), 0.02 * (hi - lo))
        X = np.clip(top[rng.integers(0, len(top), size)] + rng.normal(size=(size, len(names))) * sd * 0.7, lo, hi)
    best = [cand(allx[i]) for i in order[:5]]
    good = np.array([[cand(allx[i])[n] for n in names] for i in order if y[i] < y[order[0]] * 1.15 + 0.2])
    print(f"\n{len(good)} equally good solutions:")
    for n, a, b, c in zip(names, good.min(0), np.median(good, 0), good.max(0)):
        print(f"  {n:<10} {a:8.4f} .. {b:8.4f} .. {c:8.4f}")
    labels = [f"best {i + 1}" for i in range(len(best))] + list(known)
    cands = best + list(known.values())
    scores = [allr[i] for i in order[:5]] + run_all("score", list(known.values()))
    final = run_all("check", cands)
    robot_f = [w[1][0] for w in payload["walks"]]
    print("\nwalking without control loop, roll rate / pitch rate / swing:\n  robot: " + " | ".join(
        f"{n} {f['size']:.0f} {f['size_pitch']:.0f} {f['left'] + f['right']:.0f}" for n, f in zip(walk_names, robot_f)))
    for name, b, s, c in zip(labels, cands, scores, final):
        print(f"\n{name}: error {s['total']:.2f}   " + ", ".join(f"{k} {v:.3g}" for k, v in b.items()))
        if "sizes" not in s or "error" in c:
            print("   failed:", s.get("error"), c if "error" in c else "")
            continue
        print("   " + ", ".join(f"{k} {v:.2f}" for k, v in s.items() if isinstance(v, float) and k != "total"))
        print("   taps [Hz, damping, deg/s] / calm [ms]:", {k: np.round(v, 2).tolist() for k, v in s["taps"].items()})
        print("   walking:", " | ".join(" ".join(f"{x:.0f}" for x in z) for z in s["sizes"]))
        print("   check, not fitted:", "; ".join(f"{k}: {v[0]}/{v[1]} fell, {v[3]:.0f} deg/s (robot {real[k]})" for k, v in c.items()))
    (ROOT / out).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / out).write_text(json.dumps([{"name": n, "cand": b, "score": s, "check": c} for n, b, s, c in zip(labels, cands, scores, final)], indent=1))
