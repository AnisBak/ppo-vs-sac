"""
Run the experiment grid as a restartable job queue with fixed concurrency.

Grid (Part 1 design):
  main      PPO and SAC x {HalfCheetah, Hopper, Walker2d} x seeds 1-5           (30 runs)
  ablation  SAC fixed alpha=0.2 x {HalfCheetah, Hopper} x seeds 1-3             ( 6 runs)
Split (revised after benchmarking: SAC costs ~12.5 h per run on the laptop vs ~3.8 h on a Colab T4):
  --where laptop : all PPO, SAC seeds 1-2             (21 runs)
  --where colab  : SAC seeds 3-5, ablation            (15 runs; run via colab/run_sac.ipynb)
  --where all    : everything on this machine (fallback if Colab is unavailable)

Finished runs (done.json present) are skipped, so the queue can simply be
re-launched after a crash. SAC runs on the laptop use --resume with their
replay-buffer snapshots kept in %LOCALAPPDATA% (not in the OneDrive folder).
While jobs run, Windows is asked not to sleep.

Usage:
    python -m scripts.run_queue --where laptop --workers 4
    python -m scripts.run_queue --where laptop --dry-run
"""
import argparse
import os
import subprocess
import sys
import time

from common.seeding import ENVS

PY = sys.executable
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOCAL_RESUME = os.path.join(os.environ.get("LOCALAPPDATA", os.path.expanduser("~")), "ppo-vs-sac", "resume")


def run_dir(algo, env, seed, tag=""):
    return os.path.join(ROOT, "results", algo, f"{env}_seed{seed}{tag}")


def build_jobs(where: str, total_steps: int):
    jobs = []

    def add(algo, env, seed, tag="", extra=()):
        name = f"{algo}_{env}_seed{seed}{tag}"
        args = [PY, "-m", f"{algo}.train", "--env", env, "--seed", str(seed), "--total-steps", str(total_steps)]
        if tag:
            args += ["--tag", tag]
        if algo == "sac":
            args += ["--resume", "--ckpt-dir", os.path.join(LOCAL_RESUME, name)]
        jobs.append({"name": name, "args": args + list(extra), "dir": run_dir(algo, env, seed, tag)})

    sac_seeds = {"laptop": [1, 2], "colab": [3, 4, 5], "all": [1, 2, 3, 4, 5]}[where]
    if where in ("laptop", "all"):
        for seed in range(1, 6):                       # PPO first: cheap, gives early results
            for env in ENVS:
                add("ppo", env, seed)
    for seed in sac_seeds:                             # SAC seed-major, so 3-seed results complete first
        for env in ENVS:
            add("sac", env, seed)
    if where in ("colab", "all"):
        for seed in (1, 2, 3):
            for env in ("HalfCheetah-v5", "Hopper-v5"):
                add("sac", env, seed, tag="_alpha0.2", extra=["--fixed-alpha", "0.2"])
    return jobs


def keep_awake(on: bool) -> None:
    if os.name != "nt":
        return
    import ctypes
    ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
    ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--where", choices=["laptop", "colab", "all"], default="laptop")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--total-steps", type=int, default=1_000_000)
    p.add_argument("--only", default="", help="substring filter on job names, e.g. 'ppo' or 'Hopper'")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()

    jobs = [j for j in build_jobs(a.where, a.total_steps) if a.only in j["name"]]
    todo = [j for j in jobs if not os.path.exists(os.path.join(j["dir"], "done.json"))]
    print(f"{len(jobs)} jobs, {len(jobs) - len(todo)} already done, {len(todo)} to run, {a.workers} workers")
    if a.dry_run:
        for j in todo:
            print("  ", j["name"])
        return

    os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    running, failed, t0 = [], [], time.time()
    keep_awake(True)
    try:
        while todo or running:
            while todo and len(running) < a.workers:
                j = todo.pop(0)
                out = open(os.path.join(ROOT, "logs", j["name"] + ".log"), "a")
                j["proc"] = subprocess.Popen(j["args"], cwd=ROOT, stdout=out, stderr=subprocess.STDOUT, env=env)
                j["out"], j["start"] = out, time.time()
                running.append(j)
                print(f"[{time.strftime('%H:%M:%S')}] start {j['name']}", flush=True)
            time.sleep(5)
            for j in running[:]:
                rc = j["proc"].poll()
                if rc is None:
                    continue
                j["out"].close()
                running.remove(j)
                mins = (time.time() - j["start"]) / 60
                status = "done" if rc == 0 else f"FAILED (exit {rc})"
                if rc != 0:
                    failed.append(j["name"])
                print(f"[{time.strftime('%H:%M:%S')}] {status} {j['name']} in {mins:.1f} min "
                      f"({len(todo)} queued, {len(running)} running)", flush=True)
    except KeyboardInterrupt:
        print("Interrupted: stopping running jobs (SAC runs resume from their last checkpoint).")
        for j in running:
            j["proc"].terminate()
    finally:
        keep_awake(False)
    print(f"Queue finished in {(time.time() - t0) / 3600:.2f} h. Failed: {failed or 'none'}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
