"""Reference traces of the env with the pretrained policy (tests/test_baseline_trace.py; the same
code recorded tests/data/baseline_trace.npz with the development code the policy was trained on)."""
import jax
import jax.numpy as jp
import numpy as np


def traces(env_random, env_sched, net_factory, params, n=400):
    from brax.envs.wrappers import training as wrappers
    from brax.training.agents.ppo import networks as ppo_networks

    nets = net_factory(env_random.observation_size, env_random.action_size)
    pol = ppo_networks.make_inference_fn(nets)(params, deterministic=True)
    out = {}

    def run_wrapped(policy_mode, seed):
        wenv = wrappers.wrap(env_random, episode_length=250, action_repeat=1)
        s0 = wenv.reset(jax.random.split(jax.random.PRNGKey(seed), 2))

        def body(carry, _):
            s, key = carry
            key, k = jax.random.split(key)
            if policy_mode == "policy":
                a, _ = pol(s.obs, k)
            else:
                a = jax.random.uniform(k, (2, env_random.action_size), minval=-1.0, maxval=1.0)
            s = wenv.step(s, a)
            return (s, key), (s.obs["state"], s.obs["privileged_state"], s.reward, s.done)
        _, tr = jax.lax.scan(body, (s0, jax.random.PRNGKey(seed + 100)), None, length=n)
        return (s0.obs["state"], s0.obs["privileged_state"]), tr

    def run_sched(seed):
        s0 = env_sched.reset(jax.random.PRNGKey(seed))

        def body(carry, _):
            s, key = carry
            key, k = jax.random.split(key)
            a, _ = pol(s.obs, k)
            s = env_sched.step(s, a)
            return (s, key), (s.obs["state"], s.obs["privileged_state"], s.reward, s.done)
        _, tr = jax.lax.scan(body, (s0, jax.random.PRNGKey(seed + 100)), None, length=n)
        return (s0.obs["state"], s0.obs["privileged_state"]), tr

    for name, fn in (("policy", lambda: run_wrapped("policy", 0)), ("random", lambda: run_wrapped("random", 1)),
                     ("sched", lambda: run_sched(2))):
        (o0, p0), (o, p, r, d) = jax.device_get(jax.jit(fn)())
        out.update({f"{name}_obs0": o0, f"{name}_priv0": p0, f"{name}_obs": o, f"{name}_priv": p,
                    f"{name}_reward": r, f"{name}_done": d})
    return {k: np.asarray(v) for k, v in out.items()}


SCHEDULE = [(0.0, 0.20, 0.0), (1.5, 0.15, 2.5), (3.0, -0.10, 0.0), (4.5, -0.10, -2.5), (6.0, 0.05, -2.5)]
