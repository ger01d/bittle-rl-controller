"""One candidate of the model fit: taps on the standing robot + walking recordings (no JAX, runs anywhere).

score(payload, candidate) -> errors; check(payload, candidate) -> recordings and falls that were not fitted.
payload is built by modal_train/fit_modal.py (policies, commands, measured features).
"""
import itertools
import os
import subprocess
import tempfile

import mujoco
import numpy as np

import fit_model as F
import tap_test
from bittle_rl_controller import physics

OPTION = '<option timestep="0.004" iterations="4" ls_iterations="8"/>'
EXACT = '<option timestep="0.004" iterations="60" ls_iterations="40" cone="elliptic" impratio="10"/>'   # no creeping paws
SOLVERS = {"exact": EXACT, "train": OPTION}         # payload["solver"]; "train" = the training's own solver (bittle.xml)
_solver = {"line": EXACT}                           # solver of the current payload (set by score / check)
STRAIGHT = [0.0, 90.0] * 4                                                   # = lift_diagonals.EXTENDED
# Measured 2026-12-16/17: swings per second, damping ratio (sideways) / time to calm [ms] (front, above)
SIDE = {"bent": (6.0, 0.08), "straight": (2.7, 0.21)}
CALM = {"front": 140.0, "above": 50.0}
_sims = {}


def gear_play(text):
    """Model text with a free joint behind every servo joint (play of the gears); the range is set later."""
    for name in physics.JOINT_NAMES:
        cls = "servo_upper_joint" if "upper" in name else "servo_lower_joint"
        joint = f'<joint class="{cls}" name="{name}"/>'
        assert text.count(joint) == 1, name
        text = text.replace(joint, joint + f'<joint class="{cls}" name="gear_{name}" range="-1 1" armature="0.00002" '
                                           f'damping="0.0002" frictionloss="0" solreflimit="0.008 1"/>')
    return text


class BlobSimulator(F.Simulator):
    """F.Simulator from an exported policy instead of a run directory."""

    def __init__(self, blob, defs, model, option=EXACT):
        self.dir, self.workers = tempfile.mkdtemp(prefix="fit_"), 1
        self.blob = os.path.join(self.dir, "policy.bin")
        with open(self.blob, "wb") as f:
            f.write(blob)
        mj = os.path.dirname(mujoco.__file__)
        lib = [os.path.join(mj, f) for f in os.listdir(mj) if f.startswith("libmujoco.so")][0]
        self.exe = os.path.join(self.dir, "fit_sim")
        subprocess.run(["g++", "-O2", "-std=c++17", "-DPOLICY_IK", "-DIK_PHASE_SHIFT_ON", "-DIK_GAIT_FAMILY", *defs,
                        f"-I{mj}/include", "-o", self.exe, os.path.join(F.ROOT, "tools", "fit_sim.cpp"), lib,
                        f"-Wl,-rpath,{mj}"], check=True)
        self.all_xml = {}
        for flex, play, knee, gear in itertools.product((0, 1), repeat=4):
            text = physics.build_model_xml({**model, "leg_flex_stiffness": 3.0 * flex, "leg_play_deg": 1.0 * play, "knee_flex_stiffness": 3.0 * knee})
            text = gear_play(text) if gear else text
            assert OPTION in text
            path = os.path.join(self.dir, f"m{flex}{play}{knee}{gear}.xml")
            with open(path, "w") as f:
                f.write(text.replace(OPTION, option))
            self.all_xml[flex, play, knee, gear] = path

    def run(self, jobs):
        gear = int(jobs[0][0].get("gear", 0.0) > 0.05)
        self.xml = {k[:3] + k[4:]: v for k, v in self.all_xml.items() if k[3] == gear}
        return super().run(jobs)


def xml_for(sim, p):
    """Model file of a BlobSimulator for full parameters p (for scripts that run fit_sim themselves)."""
    return sim.all_xml[int(p["stiffness"] > 0), int(p["play"] > 0.02), int(p["knee_stiffness"] > 0), int(p["gear"] > 0.05)]


def simulator(payload, name):
    key = name, _solver["line"]
    if key not in _sims:
        _sims[key] = BlobSimulator(*payload["policies"][name], option=_solver["line"])
    return _sims[key]


def _use_solver(payload):
    _solver["line"] = SOLVERS[payload.get("solver", "exact")]


def robots(cand, n, seed=0):
    """Candidate -> n parameter sets with different servo angle errors of size cand['servo'] [deg]."""
    e = np.random.default_rng(seed).uniform(-1, 1, (n, 8)) * cand.get("servo", 0.0)
    base = {k: v for k, v in cand.items() if k != "servo"}
    return [{**base, **{f"servo_{s}": float(x) for s, x in zip(F.SERVOS, row)}} for row in e]


def standing(cand, straight=False, dt=0.004):
    """Model and data of the robot standing still with the candidate's values, same solver as the walking."""
    cfg = {}
    if cand.get("stiffness", 0) > 0:
        cfg.update(leg_flex_stiffness=cand["stiffness"], leg_flex_damping=cand["damping"])
    if cand.get("knee_stiffness", 0) > 0:
        cfg.update(knee_flex_stiffness=cand["knee_stiffness"], knee_flex_damping=cand["knee_damping"])
    if cand.get("play", 0) > 0.02:
        cfg.update(leg_play_deg=cand["play"])
    text = physics.build_model_xml(cfg)
    assert OPTION in text
    text, gear = text.replace(OPTION, _solver["line"].replace("0.004", str(dt))), cand.get("gear", 0.0)
    m = mujoco.MjModel.from_xml_string(gear_play(text) if gear > 0.05 else text)
    for j in range(m.njnt):
        if m.joint(j).name.startswith("gear_"):
            m.jnt_range[j] = np.radians([-gear / 2, gear / 2])
    m.geom_friction[:, 0], m.geom_solref[:, 0], m.geom_solref[:, 1] = cand.get("friction", 1.0), cand.get("paw_t", 0.005), cand.get("paw_d", 1.0)
    m.actuator_gainprm[:, 0], m.actuator_biasprm[:, 1] = cand.get("kp", 5.0), -cand.get("kp", 5.0)
    d, b = mujoco.MjData(m), m.body("body").id
    for name, key in (("body", "body_g"), ("battery", "battery_g")):            # as in fit_sim.cpp
        if key in cand:
            i = m.body(name).id; s = cand[key] * 0.001 / m.body_mass[i]; m.body_mass[i] *= s; m.body_inertia[i] *= s
    for jn in physics.JOINT_NAMES:
        dof = m.jnt_dofadr[m.joint(jn).id]
        m.dof_armature[dof] *= cand.get("armature", 1.0); m.dof_damping[dof] *= cand.get("sdamp", 1.0)
    m.actuator_forcerange[:] = [-cand.get("force", 0.3), cand.get("force", 0.3)]
    shift = np.array([cand.get("batt", 0.0), cand.get("com", 0.0), cand.get("height", 0.0)]) * 0.001       # as in fit_sim.cpp
    m.body_ipos[b] += shift * float(m.body_mass[1:].sum() / m.body_mass[b])
    mujoco.mj_setConst(m, d)
    mujoco.mj_resetData(m, d)
    if straight:
        physics.set_pose(m, d, dict(zip(physics.JOINT_NAMES, np.radians(STRAIGHT))))
        d.qpos[2] = 0.122
    else:
        physics.set_pose(m, d)
    for _ in range(int(2.0 / dt)):
        mujoco.mj_step(m, d)
    return m, d


def tap(cand, where="side", straight=False, dt=0.004, sign=1.0):
    """Finger tap ("side", "front", "above") on the standing robot -> the same analysis as for the real taps.
    sign -1: a side tap from the other side (Bittle was tapped from both sides)."""
    m, d = standing(cand, straight, dt)
    b, rows = m.body("body").id, []
    unit = {"side": [0.0, -sign, 0.0], "front": [-1.0, 0.0, 0.0], "above": [0.0, 0.0, -2.0]}[where]
    size = 2.5 if where == "side" else 2.0                      # turns the body about as fast as the finger did
    for i in range(int(2.0 / dt)):
        t = i * dt - 0.2
        f = size * np.sin(np.pi * t / 0.02) if 0 <= t < 0.02 else 0.0
        d.qfrc_applied[:] = 0
        if f:
            mujoco.mj_applyFT(m, d, f * np.array(unit), np.zeros(3), d.xpos[b] + [0, 0, 0.005 * (where != "above")], b, d.qfrc_applied)
        mujoco.mj_step(m, d)
        if i % max(1, round(0.004 / dt)) == 0:
            rows.append([1, i * dt * 1e6, *np.degrees(d.qvel[3:6]), 0, 0, 1 + d.qacc[2] / 9.81])
    rows = np.array(rows)
    unstable = any(d.warning[int(w)].number for w in (mujoco.mjtWarning.mjWARN_BADQPOS, mujoco.mjtWarning.mjWARN_BADQVEL, mujoco.mjtWarning.mjWARN_BADQACC))
    if unstable or not np.isfinite(rows).all() or d.xmat[b, 8] < 0.8:        # MuJoCo restarts an unstable simulation by itself
        return None
    if where != "above":      # the simulated tap's direction is known: a leaning body can drift slowly about the other axis
        rows[:, 3 if where == "side" else 2] = 0.0
    return (tap_test.vertical if where == "above" else tap_test.analyse)(rows)[0]


def score(payload, cand):
    _use_solver(payload)
    out, taps = {}, {"front": tap(cand, "front"), "above": tap(cand, "above")}
    for sg in (1.0, -1.0):          # from both sides, as on Bittle (matters with a sideways shifted centre of gravity)
        taps["side", "bent", sg], taps["side", "straight", sg] = tap(cand, sign=sg), tap(cand, straight=True, sign=sg)
    if taps["front"] is None or taps["above"] is None or taps["side", "bent", 1.0] is None:
        return {"total": 999.0}
    out["taps"] = {}
    for leg, (hz0, zeta0) in SIDE.items():
        rhythm, damp = [], []
        for sg in (1.0, -1.0):
            r = taps["side", leg, sg]
            hz, zeta = (np.nan, 1.0) if r is None else (r["hz"], r["zeta"])
            out["taps"][leg + ("" if sg > 0 else " other side")] = [float(hz), float(zeta), float(r["peak"]) if r else np.nan]
            rhythm.append(min((np.log(hz / hz0) / 0.15) ** 2, 25.0) if np.isfinite(hz) else 25.0)
            damp.append(min((np.log(max(zeta, 0.005) / zeta0) / 0.4) ** 2, 25.0))
        out[f"side {leg} rhythm"], out[f"side {leg} damping"] = float(np.mean(rhythm)), float(np.mean(damp))
    for where, calm in CALM.items():                                        # stiff: must not be softer than measured
        out["taps"][where] = float(taps[where]["calm_ms"])
        out[f"{where} stiff"] = min(max(0.0, taps[where]["calm_ms"] / calm - 1.5) ** 2, 25.0)
    for k in [k for k in out if "straight" in k]:                          # Bittle never walks on straight legs
        out[k] *= 0.5
    tap_terms = [k for k in out if k != "taps"]
    pars, terms, sizes, weights = robots(cand, 4), [], [], []
    for walk in payload["walks"]:
        cmd, target = walk[:2]
        sim = simulator(payload, walk[2] if len(walk) > 2 else "walk")      # the gait that was recorded
        segs = F.segments(cmd)
        for i, r in enumerate(sim.run([(p, cmd, i) for i, p in enumerate(pars)])):
            for f, g in zip(target, F.features(r, segs)):
                d = F.distance(f, g)
                swing = ((f["left"] + f["right"]) - (g["left"] + g["right"])) / 4.0
                d["swing"] = float(min(swing ** 2, 25.0)) if np.isfinite(swing) else 25.0
                terms.append({k: d[k] for k in ("roll size", "pitch size", "roll shape", "pitch shape", "swing")})
                weights.append(walk[3] if len(walk) > 3 else 1.0)
                sizes.append((g["size"], g["size_pitch"], g["left"] + g["right"]))
    for k in terms[0]:
        out[k] = float(np.average([t[k] for t in terms], weights=weights))
    out["sizes"] = np.array(sizes).reshape(len(payload["walks"]), -1, 3).mean(1).round(1).tolist()
    out["total"] = float(2.0 * sum(out[k] for k in terms[0]) + sum(out[k] for k in tap_terms))     # 7 runs, 8 tap values
    return out


def check(payload, cand, n=12):
    """Recordings with policies, not fitted: falls, largest tilt, roll rate."""
    _use_solver(payload)
    out = {}
    for name, policy, cmd, filt in payload["checks"]:
        r = simulator(payload, policy).run([({**p, "filter": filt}, cmd, i) for i, p in enumerate(robots(cand, n, 1))])
        w = np.nan_to_num([np.abs(x["true_roll"]).max() for x in r], nan=999.0)
        out[name] = (int((w > 60).sum()), n, float(np.median(w)), float(np.degrees(np.nanmedian([np.std(x["wx"][F.SETTLE:]) for x in r]))))
    return out
