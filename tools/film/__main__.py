"""Film of a training: the robots at several of its stages, to the horizon.

    python -m tools.film --run runs/my_run --out runs/film                       # the whole film, anime look
    python -m tools.film --run runs/my_run --out runs/check --look plain --pictures 0:150      # quick check

--run is a training folder with its checkpoints (params_<step>.pkl), trained on rough ground (terrain.walls). Every step leaves
its files in --out and skips those that are there, so a stopped film goes on where it was. Needs ffmpeg, OpenCV and Pillow, and
for drawing without a screen OSMesa (apt: libosmesa6).
"""
import argparse
import os
import shutil
import subprocess
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("MUJOCO_GL", "osmesa")

from .scene import FPS, STAGE, film_length  # noqa: E402


def default_steps(run):
    """Untrained, then the checkpoints nearest to 8, 25, 50 and 100 % of the training."""
    from .simulate import checkpoints
    c = checkpoints(run)
    if not c:
        raise SystemExit(f"no checkpoints params_<step>.pkl in {run}")
    return [0] + sorted({min(c, key=lambda s: abs(s - f * c[-1])) for f in (0.08, 0.25, 0.5, 1.0)})


def name(step):
    return "Untrained" if step == 0 else f"{step / 1e6:.0f} million steps"


def work(args, job, first, last):
    """One part of a step, in its own process."""
    stages = [os.path.join(args.out, f"stage_{s}.npz") for s in args.steps]
    if job == "simulate":
        from . import simulate
        simulate.stage(args.run, args.steps[first], stages[first])
    elif job == "draw":
        from bittle_rl_controller import evaluate

        from . import draw
        from .scene import Ground
        cfg, _, xml = evaluate.load_run(args.run)
        names = [name(s) for s in args.steps]
        if args.name:
            names[-1] += f": {args.name}"
        note = f"{cfg['ppo']['num_envs']:,} train at once. 64 simulated here, repeated"
        draw.pictures(stages, names, xml, Ground(cfg["terrain"]), args.frames, range(first, last), args.look, args.title, args.font,
                      note)
    else:
        from . import finish
        finish.pictures(args.frames, stages, os.path.join(args.out, "final"), range(first, last))


def in_parallel(job, parts, jobs):
    """Runs the parts as processes of their own (MuJoCo's pictures and JAX do not share one well)."""
    from concurrent.futures import ThreadPoolExecutor
    env = dict(os.environ, OMP_NUM_THREADS="1")

    def run(part):
        command = [sys.executable, "-m", "tools.film", *sys.argv[1:], "--worker", job, *map(str, part)]
        return subprocess.run(command, env=env).returncode
    with ThreadPoolExecutor(jobs) as pool:
        if any(pool.map(run, parts)):
            raise SystemExit(f"{job} failed, see above")


def encode(pattern, first, count, path):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", str(FPS), "-start_number", str(first), "-i", pattern,
                    "-frames:v", str(count), "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p", "-c:v", "libx264",
                    "-crf", "20", "-maxrate", "20M", "-bufsize", "40M", "-colorspace", "bt709", "-color_primaries", "bt709",
                    "-color_trc", "bt709", "-movflags", "+faststart", path], check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="training folder with checkpoints")
    p.add_argument("--out", required=True, help="folder for the film and all its parts")
    p.add_argument("--steps", type=lambda s: [int(v) for v in s.split(",")], help="stages as checkpoint steps, 0 = untrained")
    p.add_argument("--look", choices=("anime", "plain"), default="anime", help="plain: fast, without sun, streams and waves")
    p.add_argument("--pictures", help="only these drawn pictures, first:last (25 per second, 200 per stage)")
    p.add_argument("--title", default="Bittle learns to walk")
    p.add_argument("--name", default="", help="name of the policy, shown at the last stage")
    p.add_argument("--font", help="TrueType font, for example Bangers from Google Fonts")
    p.add_argument("--jobs", type=int, default=max(1, min(4, os.cpu_count() or 1)))
    p.add_argument("--worker", nargs=3, help=argparse.SUPPRESS)
    args = p.parse_args()
    args.steps = args.steps or default_steps(args.run)
    args.frames = os.path.join(args.out, f"frames_{args.look}")
    if args.worker:
        return work(args, args.worker[0], int(args.worker[1]), int(args.worker[2]))
    if not shutil.which("ffmpeg"):
        raise SystemExit("ffmpeg is missing")

    n = len(args.steps) * STAGE
    first, last = [int(v) for v in args.pictures.split(":")] if args.pictures else (0, n)
    os.makedirs(args.frames, exist_ok=True)
    os.makedirs(os.path.join(args.out, "final"), exist_ok=True)
    needed = [i for i, s in enumerate(args.steps) if i in range(first // STAGE, (last - 1) // STAGE + 1)
              and not os.path.exists(os.path.join(args.out, f"stage_{s}.npz"))]
    in_parallel("simulate", [(i, i + 1) for i in needed], min(2, args.jobs))
    part = max(1, min(25, (last - first + args.jobs - 1) // args.jobs))
    in_parallel("draw", [(k, min(k + part, last)) for k in range(first, last, part)], args.jobs)
    film = os.path.join(args.out, f"film_{args.look}.mp4")
    if args.look == "plain" or args.pictures:       # a part of the film: as drawn
        encode(os.path.join(args.frames, "f_%04d.jpg"), first, last - first, film)
    else:
        m = film_length(n)
        in_parallel("finish", [(k, min(k + 40, m)) for k in range(0, m, 40)], args.jobs)
        encode(os.path.join(args.out, "final", "s_%04d.jpg"), 0, m, film)
    print("done:", film)


if __name__ == "__main__":
    main()
