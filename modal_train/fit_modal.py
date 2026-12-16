"""Fit the robot model to taps and walking recordings on many Modal CPU cores (no GPU).

    modal run modal_train/fit_modal.py --run runs/X --robot "runs/X/robot/a.csv,runs/X/robot/b.csv"
        [--fit stiffness,damping,paw_t,paw_d,friction,servo] [--fix "friction=0.8"] [--rounds 6] [--size 960]

Random candidates first, then narrowing around the best ones. At the end: falls of the recorded policy with
higher steps (R2) and of --other (version 1.1), which are NOT part of the fit -- an independent check.
"""
import json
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
)
RANGES = {   # low, high, logarithmic
    "stiffness": (0.3, 4.0, True), "damping": (0.0003, 0.008, True), "paw_t": (0.005, 0.06, True), "paw_d": (0.1, 1.0, True),
    "friction": (0.6, 1.0, False), "servo": (0.0, 3.0, False), "kp": (0.5, 10.0, True), "gear": (0.8, 2.2, False),   # felt by hand: 1-2 deg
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


def build_payload(run, robot, other):
    sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
    import numpy as np

    import fit_model as F
    from bittle_rl_controller import export
    pol = {}
    for name, r in (("walk", run), ("other", other)):
        pack, _ = export.build_pack(r)
        defs = [f"-DIK_{k}_MAX_CM={pack.ik[v]}f" for k, v in (("DROP", "drop_max_cm"), ("LIFT", "lift_max_cm")) if pack.ik.get(v)]
        pol[name] = (export.pack_bin(pack), defs, json.load(open(Path(r) / "config.json"))["model"])
    walks = []
    for f in robot:
        rec = F.load_robot(f)
        walks.append((rec["cmd"], F.features(rec, F.segments(rec["cmd"]))))
        print(f"  {rec['name']}: roll rate {walks[-1][1][0]['size']:.0f}, pitch rate {walks[-1][1][0]['size_pitch']:.0f} deg/s, "
              f"swing {walks[-1][1][0]['left'] + walks[-1][1][0]['right']:.0f} deg")

    def cmd(v, lift):
        return np.tile([v, 0.0, 0.0, lift], (400, 1)).astype(float)
    checks = [("walk: R2 off 0.05", cmd(.05, 0)), ("walk: half R2 0.05", cmd(.05, 1)), ("walk: full R2 0.05", cmd(.05, 2)),
              ("walk: full R2 0.10", cmd(.10, 2)), ("other: 1.1 at 0.10", cmd(.10, 0)), ("other: 1.1 at 0.20", cmd(.20, 0))]
    return {"policies": pol, "walks": walks, "checks": checks}


@app.local_entrypoint()
def main(run: str, robot: str, other: str = "pretrained/bittle_crawl", fit: str = "stiffness,damping,paw_t,paw_d,friction,servo",
         fix: str = "", rounds: int = 6, size: int = 960, out: str = "runs/_logs/fit_modal.json", seed: int = 0):
    import time

    import numpy as np
    base = {"stiffness": 3.0, "damping": 0.003, "paw_t": 0.005, "paw_d": 1.0, "friction": 0.8, "servo": 0.0, "kp": 5.0, "gear": 0.0}
    base.update({k: float(v) for k, v in (x.split("=") for x in fix.split(",") if x)})
    names = [n for n in fit.split(",") if n not in {x.split("=")[0] for x in fix.split(",") if x}]
    payload = build_payload(run, robot.split(","), other)
    lo, hi, log = (np.array([RANGES[n][i] for n in names]) for i in range(3))
    lo, hi = np.where(log, np.log(lo), lo), np.where(log, np.log(hi), hi)

    def cand(x):
        return {**base, **{n: float(np.exp(v) if g else v) for n, v, g in zip(names, x, log)}}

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
    final = run_all("check", best)
    for b, i, c in zip(best, order, final):
        s = allr[i]
        print("\n" + ", ".join(f"{k} {v:.4g}" for k, v in b.items()) + f"  -> error {s['total']:.2f}")
        print("   " + ", ".join(f"{k} {s[k]:.2f}" for k in s if k not in ("sizes", "total")))
        print("   walking (roll rate, pitch rate, swing):", s["sizes"])
        print("   check, not fitted:", {k: f"{v[0]}/{v[1]} fell ({v[2]:.0f} deg)" for k, v in c.items()} if "error" not in c else c)
    (ROOT / out).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / out).write_text(json.dumps([{"cand": b, "score": allr[i], "check": c} for b, i, c in zip(best, order, final)], indent=1))
