"""Headless PPO training (Brax PPO on MuJoCo MJX; use a GPU for full runs).

    python -m bittle_rl_controller.train --config configs/bittle_walk.yaml --run-name my_walk [--set ppo.seed=1]

Writes runs/<run-name>/:
    config.json        resolved config + library versions
    snapshot/          the effective robot model (bittle.xml) and env.py as trained
    metrics.csv        one row per eval
    params_<step>.pkl  checkpoint at every eval (brax.io.model.save_params)
    params.pkl         final params (after an early stop: the best checkpoint)
    early_stop.json    only when the run was stopped early (collapse), see config `early_stop`
    train.log          everything printed to stdout
"""
import argparse
import csv
import json
import os
import shutil
import sys
import time
import warnings

from . import config as config_lib

PKG_DIR = os.path.dirname(os.path.abspath(__file__))

METRIC_ORDER = ["reward", "vel_tracking", "yaw_track", "heading", "orientation", "slew", "ik_smooth",
                "forward_vel", "up_z", "fallen"]
METRIC_DISPLAY = {"reward": "reward", "vel_tracking": "vel_t", "yaw_track": "ytrk", "heading": "head",
                  "orientation": "roll", "slew": "slew", "ik_smooth": "iksm", "forward_vel": "fwd_v",
                  "up_z": "up_z", "fallen": "fall"}


class _Tee:
    """Mirror stdout into train.log so a downloaded run carries its own console output."""

    def __init__(self, path):
        self._file = open(path, "a", buffering=1)
        self._stdout = sys.stdout

    def write(self, text):
        self._stdout.write(text)
        self._file.write(text)

    def flush(self):
        self._stdout.flush()
        self._file.flush()


def _versions():
    out = {"python": sys.version.split()[0]}
    for name in ("jax", "jaxlib", "brax", "flax", "mujoco", "mujoco_mjx"):
        try:
            mod = __import__(name)
            out[name] = getattr(mod, "__version__", "?")
        except ImportError:
            out[name] = None
    return out


def _fixed_std_policy(layers, activation, obs_size, act_size, preprocess):
    """Policy network with one learned noise parameter per action ("std_param") instead of act_size extra outputs.
    It returns [means, noise parameters] like brax's own policy MLP, so the tanh-normal distribution, the PPO loss
    and the symmetry loss work unchanged. Parameter 0 = the noise brax's policy starts with (softplus(0) + 0.001)."""
    import flax.linen as nn
    import jax
    import jax.numpy as jp
    from brax.training import networks as brax_networks

    class Policy(nn.Module):
        @nn.compact
        def __call__(self, x):
            for k, width in enumerate((*layers, act_size)):          # layer names as in brax's MLP (export.py)
                x = nn.Dense(width, name=f"hidden_{k}", kernel_init=jax.nn.initializers.lecun_uniform())(x)
                if k < len(layers):
                    x = activation(x)
            std = self.param("std_param", nn.initializers.zeros, (act_size,))
            return jp.concatenate([x, jp.broadcast_to(std, x.shape)], axis=-1)

    module = Policy()
    size = obs_size["state"]
    size = size if isinstance(size, int) else size[-1]

    def apply(processor_params, params, obs):
        return module.apply(params, preprocess(obs["state"], brax_networks.normalizer_select(processor_params, "state")))
    return brax_networks.FeedForwardNetwork(init=lambda key: module.init(key, jp.zeros((1, size))), apply=apply)


def make_network_factory(net_cfg):
    """Policy / value MLPs (policy sees obs['state'], value sees obs['privileged_state'])."""
    import flax.linen as nn
    from brax.training import types
    from brax.training.agents.ppo import networks as ppo_networks

    activations = {"leaky_relu": nn.leaky_relu, "swish": nn.swish, "relu": nn.relu, "tanh": nn.tanh}
    act_fn = activations[net_cfg["activation"]]

    def factory(obs_size, act_size, preprocess_observations_fn=None):
        kwargs = {}
        if preprocess_observations_fn is not None:
            kwargs["preprocess_observations_fn"] = preprocess_observations_fn
        nets = ppo_networks.make_ppo_networks(
            obs_size, act_size,
            policy_hidden_layer_sizes=tuple(net_cfg["policy_layers"]),
            value_hidden_layer_sizes=tuple(net_cfg["value_layers"]),
            policy_obs_key="state", value_obs_key="privileged_state",
            activation=act_fn,
            **kwargs,
        )
        if net_cfg.get("state_dependent_std", True):      # runs before this setting: True
            return nets
        preprocess = preprocess_observations_fn or types.identity_observation_preprocessor
        return nets.replace(policy_network=_fixed_std_policy(tuple(net_cfg["policy_layers"]), act_fn, obs_size, act_size,
                                                             preprocess))

    return factory


class _EarlyStop(Exception):
    """Raised from progress_fn to end a collapsed run (checkpoints are already saved by then)."""


def should_stop(rewards, drop, min_best):
    """Early-stop rule on the eval reward history: the latest eval is more than `drop` below the
    best so far, and the best has reached `min_best` (the noisy start never triggers)."""
    if len(rewards) < 2:
        return False
    best = max(rewards[:-1])
    return best >= min_best and rewards[-1] < best - drop


def train(cfg, run_dir):
    warnings.filterwarnings("ignore", message=".*Brax System.*not actively being maintained.*")
    from brax.io import model as brax_model
    from brax.training.agents.ppo import train as ppo_lib

    from .env import MODEL_XML, make_env

    os.makedirs(run_dir, exist_ok=True)
    sys.stdout = _Tee(os.path.join(run_dir, "train.log"))

    # Record exactly what is being trained.
    snap = os.path.join(run_dir, "snapshot")
    os.makedirs(snap, exist_ok=True)
    # The effective robot model of this config (config `model` section; defaults = bittle.xml as
    # is). Training, export, evaluation and the tools all use this snapshot file.
    from .physics import build_model_xml
    snap_xml = os.path.join(snap, "bittle.xml")
    with open(snap_xml, "w") as f:
        f.write(build_model_xml(cfg.get("model"), MODEL_XML, terrain=bool(cfg.get("terrain", {}).get("enabled")),
                                walls=bool(cfg.get("terrain", {}).get("walls"))))
    shutil.copy2(os.path.join(PKG_DIR, "env.py"), os.path.join(snap, "env.py"))
    record = dict(cfg, versions=_versions())
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(record, f, indent=2, sort_keys=True)

    env = make_env(cfg, xml_path=snap_xml)

    metrics_path = os.path.join(run_dir, "metrics.csv")
    t_start = time.time()
    state = {"header": False, "evals": []}   # evals: (step, eval reward)
    es_cfg = cfg.get("early_stop", {})
    es_on = bool(es_cfg.get("enabled", False))
    es_drop, es_min = float(es_cfg.get("drop", 10.0)), float(es_cfg.get("min_best", 3.0))

    def heartbeat(num_steps, metrics):
        """Training-env progress between evals (brax `episode/*` metrics), one line each."""
        elapsed = time.time() - t_start
        get = lambda k: float(metrics.get(f"episode/{k}", float("nan")))  # noqa: E731
        # Episode sums, same convention as the eval table (sum_reward = episode return).
        dur = max(get("length") * env.dt, 1e-6)
        print(f"  [train] {int(num_steps):>9d} steps {elapsed:>6.0f}s  {get('sps'):>7.0f} steps/s  "
              f"return {get('sum_reward'):8.3f}  vel_t {get('vel_tracking'):6.3f}  ytrk {get('yaw_track'):6.3f}  "
              f"head {get('heading'):6.3f}  roll {get('orientation'):6.3f}  slew {get('slew'):6.3f}  "
              f"ep_len {get('length'):6.1f}  fallen {get('fallen'):5.2f}  "
              f"verr {get('vel_err') / dur:.4f} m/s  yawerr {57.3 * get('yaw_err') / dur:.1f} deg", flush=True)
        row = {"step": int(num_steps), "time_s": round(elapsed, 1)}
        row.update({k.split("/", 1)[1]: float(v) for k, v in metrics.items()})
        path = os.path.join(run_dir, "train_metrics.csv")
        new_file = not os.path.exists(path)
        with open(path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            if new_file:
                writer.writeheader()
            writer.writerow(row)

    def progress(num_steps, metrics):
        if num_steps <= 0:
            return
        if not any(k.startswith("eval/") for k in metrics):
            if any(k.startswith("episode/") for k in metrics):
                heartbeat(num_steps, metrics)
            return
        elapsed = time.time() - t_start
        if not state["header"]:
            print(f"{'Step':>9s}{'time_s':>8s}" + "".join(f"{METRIC_DISPLAY[m]:>9s}" for m in METRIC_ORDER))
            state["header"] = True
        row = f"{int(num_steps):>9d}{elapsed:>8.0f}"
        csv_row = {"step": int(num_steps), "time_s": round(elapsed, 1)}
        for name in METRIC_ORDER:
            key = f"eval/episode_{name}"
            if key in metrics:
                val = float(metrics[key])
                row += f"{val:>9.3f}"
                csv_row[name] = val
            else:
                row += f"{'N/A':>9s}"
        if "eval/episode_vel_err" in metrics:   # mean |v - cmd| over the eval episodes
            dur = max(float(metrics.get("eval/avg_episode_length", 1.0)) * env.dt, 1e-6)
            row += f"   verr {float(metrics['eval/episode_vel_err']) / dur:.4f} m/s"
        if "training/sym_loss" in metrics:          # mirror-symmetry loss (bittle_rl_controller/symmetry.py)
            row += f"   sym_loss {float(metrics['training/sym_loss']):.4f}"
            row += f"  policy_loss {float(metrics.get('training/policy_loss', float('nan'))):.4f}"
        if "training/learning_rate" in metrics:     # ppo.learning_rate_schedule: ADAPTIVE_KL
            row += f"   lr {float(metrics['training/learning_rate']):.2e}"
            row += f"  kl {float(metrics.get('training/kl_mean', float('nan'))):.4f}"
        print(row, flush=True)
        new_file = not os.path.exists(metrics_path)
        with open(metrics_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["step", "time_s"] + METRIC_ORDER)
            if new_file:
                writer.writeheader()
            writer.writerow(csv_row)
        if "eval/episode_reward" in metrics:
            state["evals"].append((int(num_steps), float(metrics["eval/episode_reward"])))
            if es_on and should_stop([r for _, r in state["evals"]], es_drop, es_min):
                raise _EarlyStop()

    def save_checkpoint(current_step, make_policy, params):
        if current_step > 0:
            brax_model.save_params(os.path.join(run_dir, f"params_{int(current_step)}.pkl"), params)

    eval_env = None                    # evals on the whole range of difficulties, not on the curriculum's present one
    if cfg.get("terrain", {}).get("enabled") and cfg["terrain"].get("curriculum"):
        eval_env = make_env(dict(cfg, terrain=dict(cfg["terrain"], curriculum=False)), xml_path=snap_xml)
    ppo = dict(cfg["ppo"])
    print(f"Run dir: {run_dir}")
    print(f"Training {ppo['num_timesteps']:,} steps on {ppo['num_envs']} envs...")
    print(f"Reward config: {cfg['reward']}", flush=True)
    print(f"Command: {cfg['command']}  -> obs {env.observation_size}", flush=True)
    print(f"Early stop: {'drop ' + format(es_drop, 'g') + ' / min_best ' + format(es_min, 'g') if es_on else 'off'}",
          flush=True)

    from . import symmetry
    sym_w = float(cfg.get("symmetry", {}).get("weight", 0.0))
    if sym_w > 0:
        symmetry.install(sym_w, env.action_size, symmetry.env_maps(env))
        print(f"Mirror-symmetry loss on (weight {sym_w})", flush=True)
    try:
        _, params, _ = ppo_lib.train(
            environment=env,
            eval_env=eval_env,
            network_factory=make_network_factory(cfg["network"]),
            progress_fn=progress,
            policy_params_fn=save_checkpoint,
            **ppo,
        )
    except _EarlyStop:
        step, reward = state["evals"][-1]
        best_step, best = max(state["evals"][:-1], key=lambda e: e[1])
        print(f"\nEARLY STOP at {step:,}: eval reward {reward:.1f} (best {best:.1f} @ {best_step:,}, "
              f"drop > {es_drop:g}). params.pkl = params_{best_step}.pkl", flush=True)
        with open(os.path.join(run_dir, "early_stop.json"), "w") as f:
            json.dump({"stopped_at": step, "reward": reward, "best_step": best_step, "best_reward": best,
                       "drop": es_drop, "min_best": es_min}, f, indent=2)
        params = brax_model.load_params(os.path.join(run_dir, f"params_{best_step}.pkl"))
    finally:
        symmetry.uninstall()

    brax_model.save_params(os.path.join(run_dir, "params.pkl"), params)
    total = time.time() - t_start
    steps_done = state["evals"][-1][0] if state["evals"] else ppo["num_timesteps"]
    with open(os.path.join(run_dir, "timing.json"), "w") as f:
        json.dump({"wall_clock_s": round(total, 1),
                   "steps": steps_done,
                   "s_per_million_steps": round(total / (max(steps_done, 1) / 1e6), 1)}, f, indent=2)
    print(f"\nTraining complete in {total / 60:.1f} min. Params: {run_dir}/params.pkl", flush=True)
    sys.stdout = sys.stdout._stdout
    return params


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", help="YAML config (may use `extends:`); default = the baseline")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--out", default="runs", help="parent directory for run dirs")
    parser.add_argument("--set", dest="overrides", action="append", default=[],
                        metavar="KEY=VALUE", help="override, e.g. ppo.num_timesteps=1000000")
    args = parser.parse_args(argv)

    cfg = config_lib.build(args.config, args.overrides)
    cfg["run_name"] = args.run_name
    run_dir = os.path.join(args.out, args.run_name)
    if os.path.exists(os.path.join(run_dir, "params.pkl")):
        raise SystemExit(f"{run_dir} already holds a finished run; pick another --run-name")
    train(cfg, run_dir)


if __name__ == "__main__":
    main()
