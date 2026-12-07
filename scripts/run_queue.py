"""
Run the experiment grid as a restartable, time-budgeted job queue with fixed concurrency.

Grid (Part 1 design):
  main      PPO and SAC x {HalfCheetah, Hopper, Walker2d} x seeds 1-5    (30 runs)
  ablation  SAC fixed alpha=0.2 x {HalfCheetah, Hopper} x seeds 1-3      ( 6 runs)
  validation  our SAC vs Stable-Baselines3 SAC, HalfCheetah, 200k steps, 2 seeds each

Presets (--where):
  kaggle_cpu : compute benchmark (PPO vs SAC, same machine) + all 15 PPO runs
  kaggle_gpu : validation, then SAC seeds 1-5, then the ablation (one ordered queue)
  laptop     : PPO + SAC seeds 1-2 (original local split, kept for reference)
  all        : everything on one machine

Behaviour
  * Jobs whose run directory has done.json are skipped, so the queue can be re-launched freely.
  * Every job runs with --resume; resume state lives under --resume-root.
  * --budget-hours: when the budget is nearly used up, a stop file is created; trainers save their
    resume state and exit with code 3 ("paused"). The next session continues them.
  * queue_state.json summarises finished / paused / failed / pending jobs.

Usage:
    python -m scripts.run_queue --where kaggle_gpu --workers 4 --device cuda \
        --results-root /kaggle/working/results --resume-root /kaggle/working/resume --budget-hours 11.3
"""
import argparse
import json
import os
import subprocess
import sys
import time

from common.seeding import ENVS
from common.stopping import STOPPED_EXIT_CODE

PY = sys.executable
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_RESUME = os.path.join(os.environ.get("LOCALAPPDATA", os.path.expanduser("~")), "ppo-vs-sac", "resume")
STOP_GRACE_S = 600   # time allowed for jobs to save resume state after the stop file appears


def build_jobs(where: str, total_steps: int, results_root: str, resume_root: str, device: str):
    jobs = []

    def train_job(algo, env, seed, tag="", extra=(), steps=None, results=None):
        results = results or os.path.join(results_root, algo)
        name = f"{algo}_{env}_seed{seed}{tag}" + ("" if results == os.path.join(results_root, algo)
                                                    else "_" + os.path.basename(results))
        args = [PY, "-m", f"{algo}.train", "--env", env, "--seed", str(seed),
                "--total-steps", str(steps or total_steps), "--results-dir", results,
                "--resume", "--ckpt-dir", os.path.join(resume_root, name), "--device", device]
        if tag:
            args += ["--tag", tag]
        jobs.append({"name": name, "args": args + list(extra), "stoppable": True,
                     "done": os.path.join(results, f"{env}_seed{seed}{tag}", "done.json")})

    def validation_jobs():
        val = os.path.join(results_root, "validation")
        for seed in (1, 2):
            train_job("sac", "HalfCheetah-v5", seed, steps=200_000, results=os.path.join(val, "ours"))
            jobs.append({"name": f"sb3_HalfCheetah-v5_seed{seed}", "stoppable": False,
                         "args": [PY, "-m", "scripts.validate_sb3", "--seed", str(seed), "--steps", "200000",
                                  "--out", val, "--device", device],
                         "done": os.path.join(val, "sb3", f"HalfCheetah-v5_seed{seed}", "done.json")})

    def ppo_all():
        for seed in range(1, 6):
            for env in ENVS:
                train_job("ppo", env, seed)

    def sac_main(seeds):
        for seed in seeds:                 # seed-major: a complete 3-seed set exists early
            for env in ENVS:
                train_job("sac", env, seed)

    def ablation():
        for seed in (1, 2, 3):
            for env in ("HalfCheetah-v5", "Hopper-v5"):
                train_job("sac", env, seed, tag="_alpha0.2", extra=["--fixed-alpha", "0.2"])

    if where == "kaggle_cpu":
        jobs.append({"name": "benchmark_speed", "stoppable": False,
                     "args": [PY, "-m", "scripts.benchmark_speed", "--workers", "4",
                              "--out", os.path.join(results_root, "benchmark_speed_kaggle_cpu.json")],
                     "done": os.path.join(results_root, "benchmark_speed_kaggle_cpu.json"), "exclusive": True})
        ppo_all()
    elif where == "kaggle_gpu":
        validation_jobs()
        sac_main([1, 2, 3, 4, 5])
        ablation()
    elif where == "laptop":
        ppo_all()
        sac_main([1, 2])
    elif where == "all":
        ppo_all()
        sac_main([1, 2, 3, 4, 5])
        ablation()
    return jobs


def keep_awake(on: bool) -> None:
    if os.name != "nt":
        return
    import ctypes
    ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
    ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--where", choices=["kaggle_cpu", "kaggle_gpu", "laptop", "all"], default="laptop")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--total-steps", type=int, default=1_000_000)
    p.add_argument("--results-root", default=os.path.join(ROOT, "results"))
    p.add_argument("--resume-root", default=DEFAULT_RESUME)
    p.add_argument("--device", default="cpu")
    p.add_argument("--gpus", type=int, default=1, help="spread jobs over this many GPUs (CUDA_VISIBLE_DEVICES)")
    p.add_argument("--budget-hours", type=float, default=None, help="stop (resumably) after this many hours")
    p.add_argument("--log-dir", default=None, help="per-job logs (default: <results-root>/../logs)")
    p.add_argument("--only", default="", help="substring filter on job names")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()

    results_root = os.path.abspath(a.results_root)
    log_dir = a.log_dir or os.path.join(os.path.dirname(results_root), "logs")
    stop_file = os.path.join(a.resume_root, "STOP")
    jobs = [j for j in build_jobs(a.where, a.total_steps, results_root, a.resume_root, a.device)
            if a.only in j["name"]]
    for j in jobs:
        if j["stoppable"]:
            j["args"] += ["--stop-file", stop_file]
    todo = [j for j in jobs if not os.path.exists(j["done"])]
    print(f"{len(jobs)} jobs, {len(jobs) - len(todo)} already done, {len(todo)} to run, {a.workers} workers"
          + (f", budget {a.budget_hours} h" if a.budget_hours else ""), flush=True)
    if a.dry_run:
        for j in todo:
            print("  ", j["name"])
        return

    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(a.resume_root, exist_ok=True)
    if os.path.exists(stop_file):
        os.remove(stop_file)
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    running, status, t0 = [], {}, time.time()
    deadline = t0 + a.budget_hours * 3600 if a.budget_hours else None
    stopping, stop_t = False, None
    keep_awake(True)

    def launch(j):
        job_env = dict(env)
        if a.device == "cuda" and a.gpus > 1:          # round-robin over the GPUs in use
            busy = [r.get("gpu") for r in running]
            j["gpu"] = min(range(a.gpus), key=lambda g: busy.count(g))
            job_env["CUDA_VISIBLE_DEVICES"] = str(j["gpu"])
        out = open(os.path.join(log_dir, j["name"] + ".log"), "a")
        j["proc"] = subprocess.Popen(j["args"], cwd=ROOT, stdout=out, stderr=subprocess.STDOUT, env=job_env)
        j["out"], j["start"] = out, time.time()
        running.append(j)
        print(f"[{time.strftime('%H:%M:%S')}] start {j['name']}" + (f" on GPU {j['gpu']}" if "gpu" in j else ""),
              flush=True)

    try:
        while (todo and not stopping) or running:
            if deadline and not stopping and time.time() >= deadline:
                stopping, stop_t = True, time.time()
                open(stop_file, "w").close()
                print(f"[{time.strftime('%H:%M:%S')}] budget reached: asking {len(running)} jobs to save and stop",
                      flush=True)
            exclusive_running = any(j.get("exclusive") for j in running)
            while todo and not stopping and not exclusive_running and len(running) < a.workers:
                if todo[0].get("exclusive") and running:
                    break                                   # wait until the machine is idle
                j = todo.pop(0)
                launch(j)
                exclusive_running = bool(j.get("exclusive"))
            time.sleep(5)
            if stopping and time.time() - stop_t > STOP_GRACE_S:
                for j in running:                           # non-stoppable jobs or stragglers
                    j["proc"].kill()
            for j in running[:]:
                rc = j["proc"].poll()
                if rc is None:
                    continue
                j["out"].close()
                running.remove(j)
                mins = (time.time() - j["start"]) / 60
                st = "done" if rc == 0 and os.path.exists(j["done"]) else \
                     "paused" if rc == STOPPED_EXIT_CODE else f"failed (exit {rc})"
                status[j["name"]] = st
                print(f"[{time.strftime('%H:%M:%S')}] {st} {j['name']} in {mins:.1f} min "
                      f"({len(todo)} queued, {len(running)} running)", flush=True)
    except KeyboardInterrupt:
        print("Interrupted: asking running jobs to save and stop.")
        open(stop_file, "w").close()
        for j in running:
            try:
                j["proc"].wait(timeout=STOP_GRACE_S)
            except subprocess.TimeoutExpired:
                j["proc"].kill()
    finally:
        keep_awake(False)
        if os.path.exists(stop_file):
            os.remove(stop_file)

    for j in todo:
        status.setdefault(j["name"], "pending")
    summary = {"where": a.where, "hours": round((time.time() - t0) / 3600, 2),
               "finished": sorted(n for n, s in status.items() if s == "done") +
                           sorted(j["name"] for j in jobs if os.path.exists(j["done"]) and j["name"] not in status),
               "paused": sorted(n for n, s in status.items() if s == "paused"),
               "failed": sorted(n for n, s in status.items() if s.startswith("failed")),
               "pending": sorted(n for n, s in status.items() if s == "pending")}
    with open(os.path.join(os.path.dirname(results_root), f"queue_state_{a.where}.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({k: (len(v) if isinstance(v, list) else v) for k, v in summary.items()}))
    sys.exit(1 if summary["failed"] else 0)


if __name__ == "__main__":
    main()
