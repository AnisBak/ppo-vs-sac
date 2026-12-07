"""
Validation of the from-scratch SAC against Stable-Baselines3 SAC (Raffin et al., 2021).

Runs SB3 SAC with matched hyperparameters (2x256 ReLU, lr 3e-4, batch 256,
tau 0.005, gamma 0.99, 1M buffer, 5,000 random warm-up steps, auto entropy)
on HalfCheetah-v5, evaluated with exactly the same protocol as our runs
(common/evaluation.py: 10 deterministic episodes every 10k steps).
Our SAC is launched with `python -m sac.train ... --results-dir results/validation/ours`.

Usage (both in parallel, 2 seeds each = 4 processes):
    python -m scripts.validate_sb3 --launch-all --steps 200000
    python -m scripts.validate_sb3 --report
"""
import argparse
import os
import subprocess
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENV = "HalfCheetah-v5"
OUT = os.path.join(ROOT, "results", "validation")


def run_sb3(seed: int, steps: int, out_root: str = OUT, device: str = "cpu"):
    import torch
    from stable_baselines3 import SAC
    from stable_baselines3.common.callbacks import BaseCallback

    from common.env_utils import make_env
    from common.evaluation import Evaluator
    from common.logger import RunLogger, Timer

    torch.set_num_threads(1)
    out_dir = os.path.join(out_root, "sb3", f"{ENV}_seed{seed}")
    log = RunLogger(out_dir, [])
    evaluator, timer = Evaluator(ENV, normalize_obs=False, clip_action=False), Timer()

    class EvalCB(BaseCallback):
        def _on_step(self) -> bool:
            if self.num_timesteps % 10_000 == 0:
                timer.pause()
                r = evaluator(lambda o: self.model.predict(o, deterministic=True)[0])
                timer.resume()
                m = log.log_eval(self.num_timesteps, timer.wall, timer.train, r)
                print(f"SB3 seed {seed} step {self.num_timesteps}: eval {m:.1f}", flush=True)
            return True

    env = make_env(ENV, seed=seed, normalize_obs=False, scale_reward=False, clip_action=False)
    model = SAC("MlpPolicy", env, learning_rate=3e-4, buffer_size=1_000_000, learning_starts=5_000,
                batch_size=256, tau=0.005, gamma=0.99, train_freq=1, gradient_steps=1, ent_coef="auto",
                policy_kwargs={"net_arch": [256, 256]}, seed=seed, device=device, verbose=0)
    log.log_eval(0, 0.0, 0.0, evaluator(lambda o: model.predict(o, deterministic=True)[0]))
    model.learn(total_timesteps=steps, callback=EvalCB())
    log.close()
    with open(os.path.join(out_dir, "done.json"), "w") as f:
        f.write('{"global_step": %d, "device": "%s"}' % (steps, device))


def report(out_root: str = OUT):
    rows = []
    for impl in ("ours", "sb3"):
        d = os.path.join(out_root, impl)
        if not os.path.isdir(d):
            continue
        for run in sorted(os.listdir(d)):
            f = os.path.join(d, run, "eval.csv")
            if os.path.exists(f):
                e = pd.read_csv(f)
                rows.append({"impl": impl, "run": run, "last_step": int(e.global_step.iloc[-1]),
                             "final_eval": e.eval_mean.iloc[-1], "max_eval": e.eval_mean.max(),
                             "train_min": e.train_time_s.iloc[-1] / 60})
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    for impl in ("ours", "sb3"):
        sub = df[df.impl == impl]
        if len(sub):
            print(f"{impl}: final eval mean {sub.final_eval.mean():.0f} (range {sub.final_eval.min():.0f}"
                  f"-{sub.final_eval.max():.0f})")
    df.to_csv(os.path.join(out_root, "validation_summary.csv"), index=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=None, help="run one SB3 seed in this process")
    p.add_argument("--steps", type=int, default=200_000)
    p.add_argument("--launch-all", action="store_true", help="launch SB3 + ours, 2 seeds each, in parallel")
    p.add_argument("--report", action="store_true")
    p.add_argument("--out", default=OUT, help="validation results root")
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    if a.report:
        return report(a.out)
    if a.seed is not None:
        return run_sb3(a.seed, a.steps, a.out, a.device)
    if a.launch_all:
        os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)
        env = {**os.environ, "PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": "1"}
        procs = []
        for seed in (1, 2):
            cmds = {f"val_sb3_seed{seed}": [sys.executable, "-m", "scripts.validate_sb3", "--seed", str(seed),
                                            "--steps", str(a.steps)],
                    f"val_ours_seed{seed}": [sys.executable, "-m", "sac.train", "--env", ENV, "--seed", str(seed),
                                             "--total-steps", str(a.steps),
                                             "--results-dir", os.path.join(OUT, "ours")]}
            for name, cmd in cmds.items():
                procs.append(subprocess.Popen(cmd, cwd=ROOT, env=env, stderr=subprocess.STDOUT,
                                              stdout=open(os.path.join(ROOT, "logs", name + ".log"), "w")))
        codes = [pr.wait() for pr in procs]
        print("exit codes:", codes)
        report()


if __name__ == "__main__":
    main()
