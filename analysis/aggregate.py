"""
Load every run's eval.csv / train.csv into tidy DataFrames.

Run directories: results/<algo>/<env>_seed<k>[<tag>]/
Variant label:   "PPO", "SAC" (auto alpha) or "SAC (alpha=0.2)" for the ablation.
Only finished runs (done.json) are included unless include_partial=True.
"""
import glob
import json
import os
import re

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
RUN_RE = re.compile(r"^(?P<env>[A-Za-z0-9]+-v\d+)_seed(?P<seed>\d+)(?P<tag>.*)$")


def variant_label(algo: str, tag: str) -> str:
    if algo == "ppo":
        return "PPO" + (f" ({tag.strip('_')})" if tag else "")
    if tag.startswith("_alpha"):
        return f"SAC (alpha={tag[len('_alpha'):]})"
    return "SAC" + (f" ({tag.strip('_')})" if tag else "")


def list_runs(include_partial: bool = False, results_dir: str = RESULTS) -> list[dict]:
    runs = []
    for algo in ("ppo", "sac"):
        for d in sorted(glob.glob(os.path.join(results_dir, algo, "*"))):
            m = RUN_RE.match(os.path.basename(d))
            if not m or not os.path.exists(os.path.join(d, "eval.csv")):
                continue
            done = os.path.exists(os.path.join(d, "done.json"))
            if not done and not include_partial:
                continue
            info = json.load(open(os.path.join(d, "done.json"))) if done else {}
            cfg = json.load(open(os.path.join(d, "config.json"))) if os.path.exists(os.path.join(d, "config.json")) else {}
            runs.append({"algo": algo, "env": m["env"], "seed": int(m["seed"]), "tag": m["tag"],
                         "variant": variant_label(algo, m["tag"]), "dir": d, "done": done,
                         "device": info.get("device", cfg.get("device", "cpu")),
                         "train_time_s": info.get("train_time_s"), "wall_time_s": info.get("wall_time_s")})
    return runs


def load_eval(include_partial: bool = False, results_dir: str = RESULTS) -> pd.DataFrame:
    frames = []
    for r in list_runs(include_partial, results_dir):
        e = pd.read_csv(os.path.join(r["dir"], "eval.csv"))
        for k in ("algo", "env", "seed", "tag", "variant", "device"):
            e[k] = r[k]
        frames.append(e)
    if not frames:
        raise FileNotFoundError(f"no runs with eval.csv under {results_dir}")
    df = pd.concat(frames, ignore_index=True)
    return df.rename(columns={"eval_mean": "return"})


def load_train(variant_filter: str | None = None, results_dir: str = RESULTS) -> pd.DataFrame:
    frames = []
    for r in list_runs(False, results_dir):
        if variant_filter and r["variant"] != variant_filter:
            continue
        t = pd.read_csv(os.path.join(r["dir"], "train.csv"))
        for k in ("algo", "env", "seed", "variant"):
            t[k] = r[k]
        frames.append(t)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def load_random_baseline(results_dir: str = RESULTS) -> dict:
    p = os.path.join(results_dir, "random_baseline.json")
    return {k: v["mean"] for k, v in json.load(open(p)).items()} if os.path.exists(p) else {}
