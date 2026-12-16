#!/usr/bin/env python3
"""Scan the checkpoints of runs to pick the best snapshot (runs can collapse late, so the final
params are not always the best).

    python tools/ckpt_scan.py runs/my_walk_s0 [runs/my_walk_s1 ...] [--seconds 20] [--from 15]
        [--cmds 0.03,0.10,0.20,0.10:2.5,-0.10:0]   (v[:curvature[:drop_cm[:lift_cm]]], v < 0 backward)

One row per checkpoint and command (fixed for the whole rollout); 'err' = achieved vs commanded
speed, '!' also when |err| > 30 %.

Per checkpoint: eval reward (metrics.csv) and a deterministic closed-loop rollout from 2 starts:
speed, front/rear paw lift (z95), swing shares, <=1 foot in the air, rocking range, rear sliding,
heading / sideways drift, servo speed p90, range of motion of the shoulder/hip and knee joints.
Rows marked '!' have a leg pair that barely swings (share < 0.15), stand still or fell.
"""
import argparse
import csv
import glob
import os
import sys
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import jax  # noqa: E402
import numpy as np  # noqa: E402
from brax.io import model as brax_model  # noqa: E402
from brax.training.agents.ppo import networks as ppo_networks  # noqa: E402

from bittle_rl_controller import evaluate  # noqa: E402
from bittle_rl_controller.env import _CONTACT_HEIGHT_THRESHOLD, make_env  # noqa: E402
from bittle_rl_controller.train import make_network_factory  # noqa: E402


def make_batch_rollout(env, make_policy, n, seeds=(0, 1)):
    """jit(params) -> rollouts of all `seeds` in parallel, one compiled lax.scan of n steps
    (compiled once per env, reused for every checkpoint). Same starts as the old per-step loop
    (reset key = seed, action keys from seed + 100); trajectories are cut at the first fall."""
    def one(params, seed):
        policy = make_policy(params, deterministic=True)
        s0 = env.reset(jax.random.PRNGKey(seed))

        def body(carry, _):
            s, key = carry
            key, sub = jax.random.split(key)
            a, _ = policy(s.obs, sub)
            s = env.step(s, a)
            ps = s.pipeline_state
            # joint targets in action units + applied gait parameters and phase shifts
            a_j = s.info["joint_norm"]
            ikp = jax.numpy.concatenate([s.info["ik_params"], s.info["ik_dphi"]])
            return (s, key), (ps.xpos[env._body_id], ps.xquat[env._body_id],
                              ps.site_xpos[env._paw_site_ids], a_j, s.done, ikp)
        _, out = jax.lax.scan(body, (s0, jax.random.PRNGKey(seed + 100)), None, length=n)
        return out

    batched = jax.jit(jax.vmap(one, in_axes=(None, 0)))
    seeds_arr = jax.numpy.array(seeds)

    def run(params):
        pos, quat, paw, act, done, ikp = jax.device_get(batched(params, seeds_arr))
        res = []
        for k in range(len(seeds)):
            d = np.flatnonzero(done[k] > 0)
            end = d[0] + 1 if len(d) else n
            res.append({"pos": pos[k, :end], "quat": quat[k, :end], "paw": paw[k, :end], "act": act[k, :end],
                        "ik": ikp[k, :end], "ik_np": 9})
        return res
    return run


def measures(r, default_deg, range_deg, skip=50, dt=0.02):
    pos, paw, act = r["pos"], r["paw"], r["act"]
    w, x, y, z = r["quat"].T
    roll = np.degrees(np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))
    yaw = np.degrees(np.unwrap(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))))
    up = 1 - 2 * (x * x + y * y)
    c = (paw[:, :, 2] < _CONTACT_HEIGHT_THRESHOLD)[skip:]
    swing = 1.0 - c
    pv = np.linalg.norm(np.diff(paw[:, :, :2], axis=0), axis=-1)[skip - 1:] / dt
    deg = np.asarray(default_deg) + act[skip:] * np.asarray(range_deg)
    cmd_speed = np.abs(np.diff(deg, axis=0)) / dt
    n = len(pos)
    pts = pos[skip::10, :2]                       # path speed, decimated to 0.2 s (curves)
    return {
        "v": (pos[-1, 0] - pos[skip, 0]) / ((n - 1 - skip) * dt),
        "v_path": np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)) / (max(len(pts) - 1, 1) * 10 * dt),
        "yaw_rate": np.radians(yaw[-1] - yaw[skip]) / ((n - 1 - skip) * dt),
        "fell": float(up.min() < 0.3),
        "liftF": np.percentile(paw[skip:, :2, 2], 95) * 1000,
        "liftLB": np.percentile(paw[skip:, 2, 2], 95) * 1000,   # rear legs per side (L/R asymmetry)
        "liftRB": np.percentile(paw[skip:, 3, 2], 95) * 1000,
        "shares": swing.mean(0),
        "one": np.mean(swing.sum(1) <= 1) * 100,
        "roll": np.mean([np.ptp(roll[t:t + 50]) for t in range(skip, n - 49, 50)]),
        "dragLB": pv[c[:, 2], 2].mean() * 100 if c[:, 2].any() else 0.0,   # paw slide in contact [cm/s]
        "dragRB": pv[c[:, 3], 3].mean() * 100 if c[:, 3].any() else 0.0,
        "head": yaw[-1] - yaw[0],
        "side": (pos[-1, 1] - pos[0, 1]) * 100,
        "p90": np.percentile(cmd_speed, 90),
        "rom": np.ptp(deg, 0),
        "ik": r["ik"][skip:].mean(0),                 # mean applied IK gait parameters (ik runs)
        "ik_extra_abs": np.abs(r["ik"][skip:, r["ik_np"]:]).mean(0) if r["ik"].shape[1] > r["ik_np"] else np.zeros(0),
        "ik_np": r["ik_np"],
    }


DEFAULT_CMDS = "0.03:0,0.10:0,0.20:0,0.10:2.5,0.20:-2.5,-0.05:0,-0.10:0,-0.10:2.5"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+")
    p.add_argument("--seconds", type=float, default=20.0)
    p.add_argument("--from", dest="from_m", type=float, default=15.0, help="skip checkpoints below N million")
    p.add_argument("--cmds", default=DEFAULT_CMDS, help="commands: v [m/s][:curvature [1/m][:drop [cm][:lift [cm]]]]")
    args = p.parse_args()

    def parse_levels(text):
        out = []
        for item in text.split(","):
            out.append(tuple(float(v) for v in (item.split(":") + ["0", "0", "0"])[:4]))
        return out
    nsteps = int(args.seconds / 0.02)
    for run in args.runs:
        rewards = {}
        with open(os.path.join(run, "metrics.csv")) as f:
            for row in csv.DictReader(f):
                rewards[int(row["step"])] = float(row["reward"])
        ckpts = sorted(int(os.path.basename(f)[7:-4]) for f in glob.glob(os.path.join(run, "params_*.pkl")))
        ckpts = [c for c in ckpts if c >= args.from_m * 1e6]
        cfg, _, xml = evaluate.load_run(run, ckpts[0])
        levels = parse_levels(args.cmds)
        envs = {lv: make_env(cfg, xml_path=xml, cmd_schedule=[(0.0, *lv)]) for lv in levels}
        env = envs[levels[0]]
        dflt, rng = np.degrees(np.asarray(env._default_angles)), np.degrees(np.asarray(env._joint_range))
        nets = make_network_factory(cfg["network"])(env.observation_size, env.action_size)
        make = ppo_networks.make_inference_fn(nets)
        runners = {lv: make_batch_rollout(e, make, nsteps) for lv, e in envs.items()}
        print(f"\n{run}  ({args.seconds:.0f} s rollouts, 2 starts each)")
        print(f"{'ckpt':>5} {'reward':>7} {'cmd':>6} {'kappa':>5} {'drop':>4} {'lift':>4} {'v':>6} {'err%':>5} {'yaw cmd/act':>12} {'liftF':>5} {'lftLB':>5} {'lftRB':>5} {'roll':>5} {'<=1ft':>5} "
              f"{'drgLB':>5} {'drgRB':>5} {'head':>6} {'side':>6} {'p90':>5}  {'shares LF RF LB RB':<20} ROM sh/el hip/knee")
        for c in ckpts:
            params = brax_model.load_params(os.path.join(run, f"params_{c}.pkl"))
            for lv in levels:
                ms = [measures(r, dflt, rng) for r in runners[lv](params)]
                m = {k: np.mean([mm[k] for mm in ms], axis=0) for k in ms[0]}
                v_cmd, kap, drop, lift = lv
                v_act = (np.sign(v_cmd) * m["v_path"]) if kap else m["v"]   # curve: path speed, signed
                if v_cmd is not None and v_cmd < 0 and not kap:   # backward: signed speed along x
                    v_act = m["v"]
                err = float("nan") if v_cmd is None else 100.0 * (v_act - v_cmd) / abs(v_cmd)
                w_cmd = 0.0 if v_cmd is None else kap * v_cmd
                yaw_s = (f"{np.degrees(w_cmd):+5.1f}/{np.degrees(m['yaw_rate']):+5.1f}" if kap else
                         f"{'0':>5}/{np.degrees(m['yaw_rate']):+5.1f}")
                bad = (m["fell"] > 0 or abs(v_act) < 0.01 or (m["shares"] < 0.15).any() or abs(err) > 30
                       or (kap and abs(m["yaw_rate"] - w_cmd) > 0.3 * abs(w_cmd)))
                rom = m["rom"]
                cmd_s = "   -  " if v_cmd is None else f"{v_cmd:6.3f}"
                err_s = "   - " if v_cmd is None else f"{err:+5.0f}"
                print(f"{c / 1e6:4.0f}M {rewards.get(c, float('nan')):7.1f} {cmd_s} {kap:+5.1f} {drop:4.1f} {lift:4.1f} {v_act:6.3f} {err_s} {yaw_s:>12} {m['liftF']:5.0f} {m['liftLB']:5.0f} {m['liftRB']:5.0f} "
                      f"{m['roll']:5.1f} {m['one']:5.0f} {m['dragLB']:5.1f} {m['dragRB']:5.1f} {m['head']:+6.1f} {m['side']:+6.1f} {m['p90']:5.0f}  "
                      f"{' '.join(f'{s:.2f}' for s in m['shares']):<20} "
                      f"{(rom[0] + rom[2]) / 2:3.0f}/{(rom[1] + rom[3]) / 2:2.0f} {(rom[4] + rom[6]) / 2:3.0f}/{(rom[5] + rom[7]) / 2:2.0f}"
                      + (f"  IK L {' '.join(f'{v:+.1f}' for v in m['ik'][:4])} H {m['ik'][4]:.1f}/{m['ik'][5]:.1f} T {m['ik'][6]:.2f}"
                        )
                      + (f" s {m['ik'][7]:.2f} lam {m['ik'][8]:.2f}" if int(m["ik_np"]) == 9 else "")
                      + (f" | dphi {' '.join(f'{v:+.3f}' for v in m['ik'][int(m['ik_np']):int(m['ik_np']) + 4])} (|mean| {m['ik_extra_abs'].mean():.3f})"
                         if len(m["ik_extra_abs"]) == 4 else "")
                      + f"{'  !' if bad else ''}", flush=True)


if __name__ == "__main__":
    main()
