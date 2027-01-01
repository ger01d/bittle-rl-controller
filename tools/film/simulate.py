"""Step 1: 64 robots at one point of the training -> stage_<i>.npz.

The policy acts as in the training, with its random variations, on ground of every difficulty. For the film all walk forward, and
a robot only gets new ground after a fall. In the training it is back on its feet in the same moment; here the original MuJoCo
lets it tumble (with a solid back) and it stays down for a while. Then its tile sinks and comes back with the next try.
"""
import glob
import os
import re

import numpy as np

from .scene import GROUND, ROBOTS, STAGE, SUBSTEPS, Ground

STEPS = STAGE * SUBSTEPS
COMMAND = {"p_spin": 0.0, "p_back": 0.0, "p_straight": 0.7, "curv_max": 0.6, "vx_range": [0.06, 0.18]}
TUMBLE, LIE, SINK, RISE = 70, 25, 20, 20     # after a fall [control steps]
DEPTH = 0.34                                 # a tile sinks this far [m]


def checkpoints(run):
    """Training steps of the checkpoints in a run folder."""
    return sorted(int(re.search(r"params_(\d+)\.pkl$", f).group(1)) for f in glob.glob(os.path.join(run, "params_*.pkl")))


def rollout(run, step):
    """step: a checkpoint, 0 = random weights. Returns arrays (STEPS, robots, ...)."""
    import jax
    from brax.envs import training
    from brax.io import model as brax_model
    from brax.training.agents.ppo import networks as ppo_networks

    from bittle_rl_controller import evaluate
    from bittle_rl_controller.env import make_env
    from bittle_rl_controller.train import make_network_factory

    cfg, _, xml = evaluate.load_run(run)
    cfg["terrain"] = dict(cfg["terrain"], curriculum=False)
    cfg["command"] = dict(cfg["command"], **COMMAND)
    env = make_env(cfg, xml_path=xml)
    networks = make_network_factory(cfg["network"])(env.observation_size, env.action_size)
    params = brax_model.load_params(os.path.join(run, f"params_{step or checkpoints(run)[-1]}.pkl"))[:2]
    if step == 0:
        params = (params[0], networks.policy_network.init(jax.random.PRNGKey(2)))
    policy = ppo_networks.make_inference_fn(networks)(params, deterministic=False)
    env = training.wrap(env, episode_length=10 ** 6, action_repeat=1)

    def one_step(state, key):
        state = env.step(state, policy(state.obs, key)[0])
        ps = state.pipeline_state
        return state, {"q": ps.q[:, :15], "qd": ps.qd[:, :14], "fallen": state.metrics["fallen"],
                       **{n: state.info["ground"][n] for n in GROUND}}

    chunk = 50
    run_chunk = jax.jit(lambda s, k: jax.lax.scan(one_step, s, jax.random.split(k, chunk)))
    state, out = jax.jit(env.reset)(jax.random.split(jax.random.PRNGKey(11), ROBOTS)), []
    for i in range(STEPS // chunk):
        state, o = run_chunk(state, jax.random.fold_in(jax.random.PRNGKey(3), i))
        out.append(jax.device_get(o))
    return {n: np.concatenate([o[n] for o in out]) for n in out[0]}


class Tumble:
    """A falling robot in the original MuJoCo, on its own ground as a height field."""
    N, HALF = 201, 0.5                       # points and half width [m] of the height field

    def __init__(self, xml_path, ground):
        import mujoco
        self.mj, self.ground = mujoco, ground
        xml = open(xml_path).read().replace(
            "</asset>", f'<hfield name="hf" nrow="{self.N}" ncol="{self.N}" size="{self.HALF} {self.HALF} 1 .1"/></asset>', 1)
        xml = xml.replace("<worldbody>", '<worldbody><geom name="hf" type="hfield" hfield="hf" friction="0.696 0.005 0.0001" '
                          'contype="61" conaffinity="2"/>', 1)
        m = self.m = mujoco.MjModel.from_xml_string(xml)
        self.hf = m.geom("hf").id
        m.geom_sameframe[self.hf] = 0        # else MuJoCo ignores the moved position
        for g in range(m.ngeom):
            name = m.geom(g).name
            if m.geom_bodyid[g] == 0 and g != self.hf:
                m.geom_contype[g] = m.geom_conaffinity[g] = 0
            elif name in ("body_box", "battery_box") or name.startswith("servo"):
                m.geom_contype[g], m.geom_conaffinity[g] = 2, 1
        for g in range(m.ngeom):             # the coarse search looks at the bodies
            m.body_contype[m.geom_bodyid[g]] |= m.geom_contype[g]
            m.body_conaffinity[m.geom_bodyid[g]] |= m.geom_conaffinity[g]
        self.d = mujoco.MjData(m)
        self.X, self.Y = np.meshgrid(*[np.linspace(-self.HALF, self.HALF, self.N)] * 2)

    def run(self, q, qd, g, steps):
        m, d = self.m, self.d
        z = self.ground.height(g, self.X + q[0], self.Y + q[1])
        m.hfield_data[:] = (z - z.min()).ravel()
        m.geom_pos[self.hf] = [q[0], q[1], z.min()]
        self.mj.mj_resetData(m, d)
        d.qpos[:15], d.qvel[:14], d.ctrl[:] = q, qd, q[7:15]
        out = []
        for _ in range(steps):
            self.mj.mj_step(m, d, nstep=10)
            out.append(d.qpos[:15].copy())
        return np.array(out)


def with_falls(raw, tumble):
    """Puts the falls into the recording. Adds fell (a fall starts) and sink (height of the tile [m])."""
    keep = ("q",) + GROUND
    out = {n: np.zeros_like(raw[n]) for n in keep}
    out["fell"], out["sink"] = np.zeros((STEPS, ROBOTS), bool), np.zeros((STEPS, ROBOTS), np.float32)
    down = TUMBLE + LIE + SINK
    for k in range(ROBOTS):
        o = t = 0                            # o: step of the film, t: of the recording
        while o < STEPS:
            if raw["fallen"][t, k] > 0 and t > 0:
                g = {n: raw[n][t - 1, k] for n in GROUND}
                q = tumble.run(raw["q"][t - 1, k].astype(float), raw["qd"][t - 1, k].astype(float), g, down)
                out["fell"][o, k] = True
                after = min(t + 2, STEPS - 1)
                for i in range(min(down + RISE, STEPS - o)):
                    for n in GROUND:
                        out[n][o + i, k] = g[n] if i < down else raw[n][after, k]
                    out["q"][o + i, k] = q[i] if i < down else raw["q"][after, k]
                    gone = max(0.0, (i - TUMBLE - LIE + 1) / SINK) if i < down else 1 - (i - down + 1) / RISE
                    out["sink"][o + i, k] = -DEPTH * gone ** 2
                o, t = o + down + RISE, t + 2
                t = min(t, STEPS - 1)
                continue
            for n in keep:
                out[n][o, k] = raw[n][t, k]
            o, t = o + 1, min(t + 1, STEPS - 1)
    return out


def stage(run, step, path):
    from bittle_rl_controller import evaluate
    cfg, _, xml = evaluate.load_run(run)
    data = with_falls(rollout(run, step), Tumble(xml, Ground(cfg["terrain"])))
    np.savez(path, step=step, **data)
    print(f"{path}: {step:,} training steps, {int(data['fell'].sum())} falls", flush=True)
