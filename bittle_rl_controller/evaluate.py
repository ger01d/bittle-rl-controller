"""Evaluate a trained run in the sim: command program, gait report, video, viewer.

    python -m bittle_rl_controller.evaluate --run pretrained/bittle_walk --video walk.mp4
    python -m bittle_rl_controller.evaluate --run runs/my_walk [--ckpt N] [--viewer]
        [--cmd 0.15 [--curv 2.5] | --program HOLD v1 k1 v2 k2 ...] [--drop 2 | --drop 0 1 2 ...]
        [--lift 2 | --lift 0 1 2 ...]
        [--video-size 1280x720] [--side]

Default command program (4 s each): 0.10, 0.20 straight, 0.15 curve left / right, back 0.05,
back 0.10, back 0.10 curve left / right. Curvature kappa [1/m], + = left (radius 1/kappa).
Rebuilds the run's environment on JAX-CPU from the run's snapshot (bittle.xml + config), rolls out
the deterministic policy, prints the tracking per command segment and writes report.json.
"""
import argparse
import json
import os
import time
import warnings

import numpy as np

PROGRAM_DEFAULT = (4.0, 0.10, 0.0, 0.20, 0.0, 0.15, 2.5, 0.15, -2.5, -0.05, 0.0, -0.10, 0.0, -0.10, 2.5, -0.10, -2.5)
BELLY_BELOW_BODY_MM = 22.5     # battery bottom below the body frame (model/bittle.xml)


def load_run(run_dir, ckpt=None):
    with open(os.path.join(run_dir, "config.json")) as f:
        cfg = json.load(f)
    name = f"params_{ckpt}.pkl" if ckpt else "params.pkl"
    params_path = os.path.join(run_dir, name)
    if not os.path.exists(params_path):
        avail = sorted(p for p in os.listdir(run_dir) if p.startswith("params"))
        raise SystemExit(f"{params_path} not found; available: {avail}")
    xml = os.path.join(run_dir, "snapshot", "bittle.xml")
    return cfg, params_path, xml


def program_schedule(hold_s, *pairs, drops=None, lifts=None):
    """Command program [(k * hold_s, v_k, kappa_k[, drop_k[, lift_k]])] (the developer firmware's `G <s> P hold v k ...`)."""
    if len(pairs) % 2:
        raise ValueError("program needs v/kappa pairs")
    sched = [(i * hold_s, float(pairs[2 * i]), float(pairs[2 * i + 1])) for i in range(len(pairs) // 2)]
    if drops is None and lifts is None:
        return sched
    columns = [drops if drops is not None else 0.0] + ([lifts] if lifts is not None else [])
    for name, col in zip(("drops", "lifts"), columns):
        col = [float(d) for d in np.atleast_1d(col)]
        if len(col) not in (1, len(sched)):
            raise ValueError(f"{name}: 1 or {len(sched)} values, got {len(col)}")
        sched = [(*e, col[i % len(col)]) for i, e in enumerate(sched)]
    return sched


def _curv_label(v, w):
    d = "back " if v < 0 else ""
    if abs(w) < 1e-9:
        return d + "straight"
    return d + f"R {abs(v / w):.2f} m {'left' if w * np.sign(v) > 0 else 'right'}"


def rollout(cfg, params_path, xml_path, seed=0, cmd_schedule=None, length=None):
    """One deterministic rollout. cmd_schedule: [(t, vx, kappa), ...] (None = random commands of
    one episode). Returns numpy arrays per control step (q and body_pos include the reset state)."""
    warnings.filterwarnings("ignore", message=".*Brax System.*not actively being maintained.*")
    import jax
    from brax.io import model as brax_model
    from brax.training.agents.ppo import networks as ppo_networks

    from .env import make_env
    from .train import make_network_factory

    env = make_env(cfg, xml_path=xml_path, **({} if cmd_schedule is None else {"cmd_schedule": cmd_schedule}))
    params = brax_model.load_params(params_path)
    networks = make_network_factory(cfg["network"])(env.observation_size, env.action_size)
    inference_fn = ppo_networks.make_inference_fn(networks)(params, deterministic=True)
    if length is None:
        if cmd_schedule is not None:
            hold = cmd_schedule[1][0] - cmd_schedule[0][0] if len(cmd_schedule) > 1 else 10.0
            length = int(round((cmd_schedule[-1][0] + hold) / env.dt))
        else:
            length = cfg["ppo"]["episode_length"]

    def step_fn(carry, _):
        state, rng = carry
        rng, key = jax.random.split(rng)
        obs_in = state.obs["state"]          # what the policy saw for this action
        cmd_in = state.info["cmd"]           # [speed, yaw rate] in that obs
        drop_in = state.info.get("drop", cmd_in[0] * 0.0)   # applied body drop [cm] in that obs
        lift_in = state.info.get("lift", cmd_in[0] * 0.0)   # applied lift [cm] in that obs
        action, _ = inference_fn(state.obs, key)
        state = env.step(state, action)
        ps = state.pipeline_state
        out = (ps.q, ps.qd, ps.xpos[env._body_id], ps.xquat[env._body_id], ps.site_xpos[env._paw_site_ids],
               env.paw_z(ps, state.info), state.reward, obs_in, state.info["joint_norm"], cmd_in, state.info["ik_params"], action, drop_in,
               lift_in)
        return (state, rng), out

    @jax.jit
    def run(rng):
        state = env.reset(rng)
        ps = state.pipeline_state
        _, traj = jax.lax.scan(step_fn, (state, rng), None, length=length)
        return (ps.q, ps.xpos[env._body_id]), traj

    t0 = time.time()
    first, traj = jax.device_get(run(jax.random.PRNGKey(seed)))
    print(f"Rollout ({length} steps, JIT included): {time.time() - t0:.1f} s")
    q, qd, body_pos, body_quat, paw_pos, paw_z, reward, obs, act, cmd2, ik_params, act_raw, drop, lift = traj
    return {
        "env": env,
        "q": np.concatenate([first[0][None], q]),
        "qd": qd,              # (T, nv) after step t (freejoint angular velocity = body-frame gyro)
        "body_pos": np.concatenate([first[1][None], body_pos]),
        "body_quat": body_quat,
        "paw_pos": paw_pos,
        "paw_z": paw_z,        # (T, 4) height of the paw centres above the ground
        "reward": reward,
        "obs": obs,            # (T, 39) policy input of step t
        "cmd": cmd2[:, 0],     # (T,) commanded speed [m/s]
        "cmd_yaw": cmd2[:, 1],  # (T,) commanded yaw rate [rad/s]
        "cmd_schedule": cmd_schedule,
        "act": act,            # (T, 8) joint targets in action units ((deg - default) / range)
        "ik_params": ik_params,  # (T, 9) applied gait parameters
        "act_raw": act_raw,    # (T, 13) deterministic policy output
        "drop": drop,          # (T,) applied body drop [cm]
        "lift": lift,          # (T,) applied lift of the swing [cm]
    }


def gait_report(r):
    """Per-paw stepping, swing share, dragging, heading and commanded joint speed."""
    from . import firmware_model as fm
    from .env import _CONTACT_HEIGHT_THRESHOLD, BOUND_ANG_DEG, JOINT_MAX_DEG, JOINT_MIN_DEG

    env, dt = r["env"], float(r["env"].dt)
    bq = r["body_quat"]
    paw_z = r["paw_z"] if "paw_z" in r else r["paw_pos"][:, :, 2]      # above the ground
    n1 = int(round(1.0 / dt))                                           # steps per second
    contacts = (paw_z < _CONTACT_HEIGHT_THRESHOLD).astype(float)
    rep = {"episode_reward": float(r["reward"].sum()), "paws": {}}
    for i, name in enumerate(("LF", "RF", "LB", "RB")):
        c = contacts[:, i]
        rep["paws"][name] = {"steps": int(((c[1:] - c[:-1]) < -0.5).sum()), "swing_share": float(1.0 - c.mean()),
                             "lift_mm_p95": float(np.percentile(paw_z[n1:, i], 95) * 1000)}
    pv = np.linalg.norm(np.diff(r["paw_pos"][:, :, :2], axis=0), axis=-1) / dt
    cc = contacts[1:] > 0.5
    rep["drag_cm_s"] = [float(pv[cc[:, i], i].mean() * 100) if cc[:, i].any() else 0.0 for i in range(4)]
    w, x, y, z = bq.T
    roll = np.degrees(np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))
    rep["roll_range_deg_per_s"] = float(np.mean([np.ptp(roll[t:t + n1]) for t in range(0, len(roll) - n1 + 1, n1)]))
    tcfg = {"default_angles_deg": np.degrees(np.asarray(env._default_angles, float)),
            "joint_range_deg": np.degrees(np.asarray(env._joint_range, float)), "bound_ang_deg": BOUND_ANG_DEG,
            "joint_min_deg": np.array(JOINT_MIN_DEG, float), "joint_max_deg": np.array(JOINT_MAX_DEG, float)}
    rate = np.abs(np.diff(fm.joint_targets_deg(np.asarray(r["act"]), tcfg), axis=0)) / dt
    rep["joint_speed_p90_deg_s"] = float(np.percentile(rate, 90))
    return rep


def paw_clearance(paw_z, window=85):
    """How far the paws leave the floor [mm], (front, rear): highest point per window (longer than a gait
    cycle) above the paw's own height on the floor, median over windows and legs. paw_z: (T, 4) [m]."""
    floor = np.percentile(paw_z, 10, axis=0)
    starts = range(0, max(1, len(paw_z) - window + 1), 15)
    top = np.array([paw_z[t:t + window].max(0) - floor for t in starts]) * 1000
    return float(np.median(top[:, :2])), float(np.median(top[:, 2:]))


def segment_report(r, settle_s=1.0):
    """Achieved speed and yaw rate per command segment (from settle_s after each switch)."""
    sched = r.get("cmd_schedule")
    if not sched:
        return []
    dt = float(r["env"].dt)
    xy = r["body_pos"][:, :2]
    bq = r["body_quat"]
    yaw = np.unwrap(np.arctan2(2 * (bq[:, 0] * bq[:, 3] + bq[:, 1] * bq[:, 2]), 1 - 2 * (bq[:, 2] ** 2 + bq[:, 3] ** 2)))
    n_steps = len(r["cmd"])
    rows = []
    z = r["body_pos"][:, 2]
    for k, (t0, v_cmd, kappa, *extra) in enumerate(sched):
        drop, lift = (*extra, 0.0, 0.0)[:2]
        t1 = sched[k + 1][0] if k + 1 < len(sched) else n_steps * dt
        i0, i1 = int(round((t0 + settle_s) / dt)), min(int(round(t1 / dt)), n_steps)
        if i1 - i0 < 10:
            continue
        T = (i1 - i0) * dt
        if kappa == 0.0:     # signed displacement along the segment's mean heading
            h = float(np.mean(yaw[i0:i1]))
            v = float(np.dot(xy[i1] - xy[i0], [np.cos(h), np.sin(h)]) / T)
        else:                # path speed (decimated to 0.2 s so the gait's sway does not count)
            pts = xy[i0:i1 + 1:10]
            v = float(np.sign(v_cmd) * np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1))
                      / ((len(pts) - 1) * 10 * dt))
        w = float((yaw[min(i1, len(yaw) - 1)] - yaw[i0]) / T)
        clear = paw_clearance(r["paw_pos"][i0:i1, :, 2])
        rows.append({"drop": drop, "lift": lift, "clearance_front_mm": clear[0], "clearance_rear_mm": clear[1],
                     "belly_mm": float(z[i0:i1].mean() * 1000) - BELLY_BELOW_BODY_MM,
                     "t0": t0, "t1": t1, "cmd": v_cmd, "v": v, "err_pct": 100.0 * (v - v_cmd) / (v_cmd or np.nan),     # + = faster than commanded (also backward)
                     "kappa": kappa, "yaw_cmd": kappa * (v_cmd or 1.0), "yaw": w,
                     "radius": float(v / w) if abs(w) > 1e-4 and abs(v) > 0.005 else float("inf")})
    return rows


def print_report(rep, rows):
    print(f"Episode reward {rep['episode_reward']:.2f}, roll range {rep['roll_range_deg_per_s']:.1f} deg/s window, "
          f"joint speed p90 {rep['joint_speed_p90_deg_s']:.0f} deg/s")
    for name, p in rep["paws"].items():
        print(f"  {name}: {p['steps']:>3d} steps, in the air {p['swing_share'] * 100:3.0f} %, "
              f"paw height p95 {p['lift_mm_p95']:.0f} mm")
    print("  paw sliding while in contact LF/RF/LB/RB " + "/".join(f"{x:.1f}" for x in rep["drag_cm_s"]) + " cm/s")
    if rows:
        print(f"\nCommand tracking (from 1 s after each switch):")
        print("    t [s]       cmd [m/s]   v [m/s]   error   yaw cmd/act [deg/s]   radius cmd/act [m]   drop [cm]  belly [mm]"
              "   lift [cm]  paw clearance front/rear [mm]")
        for s in rows:
            rc = f"{1 / abs(s['kappa']):.2f}" if s["kappa"] else " inf"
            ra = f"{abs(s['radius']):.2f}" if np.isfinite(s["radius"]) and abs(s["radius"]) < 50 else " inf"
            print(f"  {s['t0']:5.1f}-{s['t1']:5.1f}  {s['cmd']:+.4f}    {s['v']:+.4f}   {s['err_pct']:+5.0f} %"
                  f"   {np.degrees(s['yaw_cmd']):+6.1f} / {np.degrees(s['yaw']):+6.1f}        {rc} / {ra}"
                  f"       {s['drop']:4.1f}      {s['belly_mm']:5.1f}       {s['lift']:4.1f}"
                  f"       {s['clearance_front_mm']:4.0f} / {s['clearance_rear_mm']:4.0f}")


def path_plot(r, out_path, size=640):
    """Top-down x-y path of the body (black) and the commanded path (grey dashed), PNG via PIL."""
    from PIL import Image, ImageDraw
    dt = float(r["env"].dt)
    act = r["body_pos"][:, :2]
    psi, p, ref = 0.0, act[0].copy(), [act[0].copy()]
    for v, w in zip(r["cmd"], r["cmd_yaw"]):
        p = p + dt * v * np.array([np.cos(psi), np.sin(psi)])
        psi += w * dt
        ref.append(p.copy())
    ref = np.array(ref)
    allp = np.vstack([act, ref])
    lo, hi = allp.min(0), allp.max(0)
    span = max(hi - lo) * 1.1 + 1e-6
    mid = (lo + hi) / 2

    def px(q):
        return (size / 2 + (q[0] - mid[0]) / span * size, size / 2 - (q[1] - mid[1]) / span * size)
    img = Image.new("RGB", (size, size), "white")
    d = ImageDraw.Draw(img)
    pts = [px(q) for q in ref[::5]]
    for a, b in zip(pts[::2], pts[1::2]):
        d.line([a, b], fill=(150, 150, 150), width=2)
    d.line([px(q) for q in act[::5]], fill=(0, 0, 0), width=3)
    d.ellipse([px(act[0])[0] - 5, px(act[0])[1] - 5, px(act[0])[0] + 5, px(act[0])[1] + 5], fill=(0, 160, 0))
    d.text((8, 8), f"top view, {span:.2f} m across -- black: robot, grey: commanded", fill=(0, 0, 0))
    img.save(out_path)
    print(f"Path plot written: {out_path}")


def _mj_model(xml_path):
    import mujoco
    m = mujoco.MjModel.from_xml_path(xml_path)
    return m, mujoco.MjData(m)


def replay_viewer(xml_path, qs, dt, loops=0):
    """Replay qpos frames in real time in the native MuJoCo viewer (close the window to stop)."""
    import mujoco
    import mujoco.viewer

    m, d = _mj_model(xml_path)
    with mujoco.viewer.launch_passive(m, d) as viewer:
        viewer.cam.distance = 0.45
        n = 0
        while viewer.is_running() and (loops == 0 or n < loops):
            for q in qs:
                if not viewer.is_running():
                    break
                t0 = time.time()
                d.qpos[:] = q
                mujoco.mj_forward(m, d)
                viewer.cam.lookat[:] = d.qpos[:3]
                viewer.sync()
                time.sleep(max(0.0, dt - (time.time() - t0)))
            n += 1
            time.sleep(0.5)


def _caption(frame, text):
    """Burn a text caption into the top-left corner of an RGB frame (PIL)."""
    from PIL import Image, ImageDraw, ImageFont
    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img)
    size = max(14, frame.shape[0] // 24)
    try:
        font = ImageFont.load_default(size=size)
    except TypeError:                      # old Pillow: fixed-size default font
        font = ImageFont.load_default()
    draw.rectangle([0, 0, int(size * 0.62 * len(text)) + 16, size + 14], fill=(0, 0, 0))
    draw.text((8, 6), text, fill=(255, 255, 255), font=font)
    return np.asarray(img)


def render_video(xml_path, qs, dt, out_path, width=640, height=480, captions=None, side=False):
    """mp4 of qpos frames following the robot; captions: optional text per frame. side: low camera
    from the side (shows the body height) instead of the view from above."""
    import imageio
    import mujoco

    m, d = _mj_model(xml_path)
    m.vis.global_.offwidth = max(m.vis.global_.offwidth, width)
    m.vis.global_.offheight = max(m.vis.global_.offheight, height)
    cam = mujoco.MjvCamera()
    cam.distance, cam.elevation, cam.azimuth = 0.7, -55.0, 120.0
    if side:
        cam.distance, cam.elevation, cam.azimuth = 0.45, -8.0, 100.0
    with mujoco.Renderer(m, height, width) as renderer:
        frames = []
        for q in qs:
            d.qpos[:] = q
            mujoco.mj_forward(m, d)
            cam.lookat[:] = [d.qpos[0], d.qpos[1], 0.045] if side else d.qpos[:3]
            renderer.update_scene(d, camera=cam)
            frame = renderer.render()
            if captions is not None:
                frame = _caption(frame, captions[len(frames)])
            frames.append(frame)
    imageio.mimsave(out_path, frames, fps=round(1.0 / dt))
    print(f"Video written: {out_path}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="run directory, e.g. pretrained/bittle_walk or runs/my_walk")
    parser.add_argument("--ckpt", type=int, help="evaluate params_<ckpt>.pkl instead of params.pkl")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--viewer", action="store_true", help="replay in the MuJoCo viewer")
    parser.add_argument("--video", metavar="PATH", help="write an mp4 (+ a top-view path plot PNG)")
    parser.add_argument("--video-size", default="1280x720", metavar="WxH")
    parser.add_argument("--cmd", type=float, metavar="VX", help="fixed speed command [m/s] for 10 s (< 0 backward)")
    parser.add_argument("--curv", type=float, default=0.0, metavar="K", help="with --cmd: curvature [1/m], + = left")
    parser.add_argument("--program", type=float, nargs="+", metavar="HOLD_V_K",
                        help="HOLD [s] then v/kappa pairs (default: " + " ".join(str(v) for v in PROGRAM_DEFAULT) + ")")
    parser.add_argument("--drop", type=float, nargs="+", metavar="CM",
                        help="body height, cm below the walking stance: one value or one per program segment")
    parser.add_argument("--lift", type=float, nargs="+", metavar="CM",
                        help="higher steps, cm above the normal swing: one value or one per program segment")
    parser.add_argument("--side", action="store_true", help="video from the side instead of from above")
    args = parser.parse_args(argv)

    cfg, params_path, xml = load_run(args.run, args.ckpt)
    print(f"Evaluating {params_path}")
    if args.cmd is not None:
        sched = [(0.0, args.cmd, args.curv, (args.drop or [0.0])[0], (args.lift or [0.0])[0])]
    else:
        pr = args.program or PROGRAM_DEFAULT
        if len(pr) < 3 or len(pr[1:]) % 2:
            parser.error("--program takes HOLD then v/kappa pairs")
        sched = program_schedule(pr[0], *pr[1:], drops=args.drop, lifts=args.lift)
    print("Command schedule: " + ", ".join(f"{t:.0f}s {v:+.3f} k{k:+.2f}"
                                           + "".join(f" {n} {x:.1f}" for n, x in zip(("drop", "lift"), d) if x)
                                           for t, v, k, *d in sched))
    r = rollout(cfg, params_path, xml, seed=args.seed, cmd_schedule=sched,
                length=int(round(10.0 * float(cfg["model"].get("control_hz", 50)))) if args.cmd is not None else None)
    rep = gait_report(r)
    rows = segment_report(r)
    print_report(rep, rows)
    rep["params"] = os.path.basename(params_path)
    rep["segments"] = rows
    out = os.path.join(args.run, f"report{'_' + str(args.ckpt) if args.ckpt else ''}.json")
    with open(out, "w") as f:
        json.dump(rep, f, indent=2)
    print(f"\nReport written: {out}")

    dt = float(r["env"].dt)
    if args.video:
        w, h = (int(v) for v in args.video_size.lower().split("x"))
        caps = [f"v {r['cmd'][0]:+.3f} m/s  {_curv_label(r['cmd'][0], r['cmd_yaw'][0])}"] + [
            f"t {i * dt:4.1f}s  v {c:+.3f} m/s  {_curv_label(c, wy)}" for i, (c, wy) in enumerate(zip(r["cmd"], r["cmd_yaw"]))]
        if r["env"]._drop_on:
            caps = [f"{c}  body -{d:.1f} cm" for c, d in zip(caps, [r["drop"][0], *r["drop"]])]
        if r["env"]._lift_on:
            caps = [f"{c}  step +{d:.1f} cm" for c, d in zip(caps, [r["lift"][0], *r["lift"]])]
        render_video(xml, r["q"], dt, args.video, width=w, height=h, captions=caps, side=args.side)
        path_plot(r, os.path.splitext(args.video)[0] + "_path.png")
    if args.viewer:
        replay_viewer(xml, r["q"], dt)


if __name__ == "__main__":
    main()
