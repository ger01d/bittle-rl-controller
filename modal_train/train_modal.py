"""Train on a Modal cloud GPU (modal.com) from the local command line.

    modal run modal_train/train_modal.py --config configs/bittle_walk.yaml --run-name my_walk
    modal run modal_train/train_modal.py --config configs/bittle_walk.yaml --run-name t1 --gpu A100 \
        --overrides "ppo.num_timesteps=1000000;ppo.num_evals=2"

Output streams live into the terminal. When the run finishes, its directory is copied into
runs/<run-name>/ locally; it is also kept on the Modal volume `bittle-rl-controller-runs`.

Long runs: add `--detach` after `modal run` so the job keeps going if this terminal closes,
then fetch the results later with
    modal volume get bittle-rl-controller-runs <run-name> runs/

Evaluate locally afterwards:  python -m bittle_rl_controller.evaluate --run runs/<run-name> --viewer
"""
import io
import os
import sys
import tarfile
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent      # the bittle_rl_controller project folder
REMOTE_ROOT = "/root/bittle_rl_controller"
RUNS_MOUNT = "/runs"

app = modal.App("bittle-rl-controller")

# Same pinned versions as requirements.txt, so trained params load locally.
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install_from_requirements(str(ROOT / "modal_train" / "requirements.txt"))
    .add_local_dir(str(ROOT / "bittle_rl_controller"), f"{REMOTE_ROOT}/bittle_rl_controller",
                   ignore=["__pycache__", "*.pyc"])
    .add_local_dir(str(ROOT / "configs"), f"{REMOTE_ROOT}/configs")
)

runs_volume = modal.Volume.from_name("bittle-rl-controller-runs", create_if_missing=True)


@app.function(image=image, gpu="L40S", volumes={RUNS_MOUNT: runs_volume},
              timeout=6 * 3600)
def train_remote(config: str, run_name: str, overrides: list) -> bytes:
    """Runs on the Modal GPU: train into the volume, return the run dir as a tar.gz."""
    import subprocess

    t0 = time.time()
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    print(f"[modal] GPU: {gpu or 'none'}", flush=True)

    import jax
    print(f"[modal] jax {jax.__version__}, devices: {jax.devices()}", flush=True)
    if jax.default_backend() != "gpu":
        raise RuntimeError("JAX did not pick up the GPU -- check jax[cuda12] in modal_train/requirements.txt")

    os.chdir(REMOTE_ROOT)
    sys.path.insert(0, REMOTE_ROOT)
    from bittle_rl_controller import train

    args = ["--config", config, "--run-name", run_name, "--out", RUNS_MOUNT]
    for item in overrides:
        args += ["--set", item]
    print(f"[modal] train {' '.join(args)}", flush=True)
    try:
        train.main(args)
    finally:
        runs_volume.commit()    # keep checkpoints/logs on the volume, also after a crash
        print(f"[modal] volume committed after {time.time() - t0:.0f}s", flush=True)

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        tar.add(os.path.join(RUNS_MOUNT, run_name), arcname=run_name)
    return buf.getvalue()


@app.local_entrypoint()
def main(config: str, run_name: str, gpu: str = "L40S", overrides: str = ""):
    # Default L40S (~165k steps/s, about as fast as an A100 and cheaper). --gpu A100 also works.
    sys.path.insert(0, str(ROOT))
    from bittle_rl_controller import config as config_lib

    run_dir = ROOT / "runs" / run_name
    if run_dir.exists():
        raise SystemExit(f"{run_dir} exists already; pick another --run-name")
    items = [s.strip() for s in overrides.split(";") if s.strip()]
    # Fail on config typos before paying for a GPU.
    cfg = config_lib.build(str(ROOT / config), items)
    print(f"Config OK: {cfg['description']} | {cfg['ppo']['num_timesteps']:,} steps, "
          f"{cfg['ppo']['num_envs']} envs, gpu={gpu}, overrides={items}")

    t0 = time.time()
    data = train_remote.with_options(gpu=gpu).remote(config, run_name, items)
    (ROOT / "runs").mkdir(exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        tar.extractall(ROOT / "runs", filter="data")
    print(f"Results: {run_dir}   (total {(time.time() - t0) / 60:.1f} min)")

    # Evaluate + render a video right away (default command program, see evaluate.py).
    from bittle_rl_controller import evaluate
    video = run_dir / "gait_720p.mp4"
    try:
        evaluate.main(["--run", str(run_dir), "--video", str(video), "--video-size", "1280x720"])
    except Exception as exc:  # results are safe on disk; rendering problems must not hide that
        print(f"!! local evaluation/render failed: {exc}")
