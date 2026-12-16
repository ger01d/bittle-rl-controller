"""One candidate of the model fit: taps on the standing robot + walking recordings (no JAX, runs anywhere).

score(payload, candidate) -> errors; check(payload, candidate) -> falls of policies that were not fitted.
payload is built by modal_train/fit_modal.py (policies, commands, measured features).
"""
import os
import re
import subprocess
import tempfile

import mujoco
import numpy as np

import fit_model as F
import tap_test
from bittle_rl_controller import physics

OPTION = '<option timestep="0.004" iterations="4" ls_iterations="8"/>'
EXACT = '<option timestep="0.004" iterations="60" ls_iterations="40" cone="elliptic" impratio="10"/>'   # no creeping paws
TAP_HZ, TAP_ZETA, FRONT_CALM_MS = 6.0, 0.08, 150.0      # measured 2026-12-16: 5.1-6.9, 0.05-0.11, 140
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

    def __init__(self, blob, defs, model):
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
        self.xml, self.flex_gear = {}, {}
        for flex, gear in ((0, 0), (1, 0), (0, 1), (1, 1)):
            text = physics.build_model_xml({**model, "leg_flex_stiffness": 3.0 * flex})
            text = gear_play(text) if gear else text
            assert OPTION in text
            path = os.path.join(self.dir, f"m{flex}{gear}.xml")
            with open(path, "w") as f:
                f.write(text.replace(OPTION, EXACT))
            self.flex_gear[flex, gear] = path

    def run(self, jobs):
        gear = int(jobs[0][0].get("gear", 0.0) > 0.05)
        self.xml = {(f, p): self.flex_gear[f, gear] for f in (0, 1) for p in (0, 1)}
        return super().run(jobs)


def simulator(payload, name):
    if name not in _sims:
        _sims[name] = BlobSimulator(*payload["policies"][name])
    return _sims[name]


def robots(cand, n, seed=0):
    """Candidate -> n parameter sets with different servo angle errors of size cand['servo'] [deg]."""
    e = np.random.default_rng(seed).uniform(-1, 1, (n, 8)) * cand.get("servo", 0.0)
    base = {k: v for k, v in cand.items() if k != "servo"}
    return [{**base, **{f"servo_{s}": float(x) for s, x in zip(F.SERVOS, row)}} for row in e]


def tap(cand, front):
    """Finger tap on the standing robot in the same simulation as the walking -> tap_test.analyse."""
    k, c = cand["stiffness"], cand["damping"]
    text = physics.build_model_xml({"leg_flex_stiffness": k, "leg_flex_damping": c} if k > 0 else {}).replace(OPTION, EXACT)
    gear = cand.get("gear", 0.0)
    m = mujoco.MjModel.from_xml_string(gear_play(text) if gear > 0.05 else text)
    for j in range(m.njnt):
        if m.joint(j).name.startswith("gear_"):
            m.jnt_range[j] = np.radians([-gear / 2, gear / 2])
    m.geom_friction[:, 0], m.geom_solref[:, 0], m.geom_solref[:, 1] = cand["friction"], cand["paw_t"], cand["paw_d"]
    m.actuator_gainprm[:, 0], m.actuator_biasprm[:, 1] = cand.get("kp", 5.0), -cand.get("kp", 5.0)
    d, b, dt = mujoco.MjData(m), m.body("body").id, m.opt.timestep
    physics.set_pose(m, d)
    for _ in range(int(1.5 / dt)):
        mujoco.mj_step(m, d)
    rows = []
    for i in range(int(1.5 / dt)):
        t = i * dt - 0.2
        f = 2.0 * np.sin(np.pi * t / 0.02) if 0 <= t < 0.02 else 0.0
        d.qfrc_applied[:] = 0
        if f:
            force = np.array([-f, 0.0, 0.0] if front else [0.0, -f, 0.0])
            mujoco.mj_applyFT(m, d, force, np.zeros(3), d.xpos[b] + [0, 0, 0.005], b, d.qfrc_applied)
        mujoco.mj_step(m, d)
        rows.append([1, i * dt * 1e6, *np.degrees(d.qvel[3:6]), 0, 0, 1])
    rows = np.array(rows)
    return tap_test.analyse(rows)[0] if np.isfinite(rows).all() else None


def score(payload, cand):
    out = {}
    side, front = tap(cand, False), tap(cand, True)
    if side is None or front is None:
        return {"total": 999.0}
    hz = side["hz"] if np.isfinite(side["hz"]) else 40.0
    out["tap_hz"], out["tap_zeta"], out["front_calm_ms"] = hz, side["zeta"], front["calm_ms"]
    out["tap rhythm"] = min((np.log(hz / TAP_HZ) / 0.1) ** 2, 25.0)
    out["tap damping"] = min((np.log(max(side["zeta"], 0.005) / TAP_ZETA) / 0.4) ** 2, 25.0)
    out["front stiff"] = min(max(0.0, front["calm_ms"] / FRONT_CALM_MS - 1.5) ** 2, 25.0)
    sim, pars, terms, sizes = simulator(payload, "walk"), robots(cand, 4), [], []
    for cmd, target in payload["walks"]:
        segs = F.segments(cmd)
        for s, r in enumerate(sim.run([(p, cmd, i) for i, p in enumerate(pars)])):
            for f, g in zip(target, F.features(r, segs)):
                d = F.distance(f, g)
                swing = ((f["left"] + f["right"]) - (g["left"] + g["right"])) / 4.0
                d["swing"] = float(min(swing ** 2, 25.0)) if np.isfinite(swing) else 25.0
                terms.append({k: d[k] for k in ("roll size", "pitch size", "roll shape", "pitch shape", "swing")})
                sizes.append((g["size"], g["size_pitch"], g["left"] + g["right"]))
    for k in terms[0]:
        out[k] = float(np.mean([t[k] for t in terms]))
    out["sizes"] = np.array(sizes).reshape(len(payload["walks"]), -1, 3).mean(1).round(1).tolist()
    out["total"] = float(sum(out[k] for k in (*terms[0], "tap rhythm", "tap damping", "front stiff")))
    return out


def check(payload, cand, n=12):
    out = {}
    for name, cmd in payload["checks"]:
        r = simulator(payload, name.split(":")[0]).run([(p, cmd, i) for i, p in enumerate(robots(cand, n, 1))])
        w = np.nan_to_num([np.abs(x["true_roll"]).max() for x in r], nan=999.0)
        out[name] = (int((w > 60).sum()), n, float(np.median(w)))
    return out
