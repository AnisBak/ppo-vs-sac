"""
Metrics from the Part 1 experimental design.

  final        mean of the last 5 evaluations of a run
  auc_norm     normalised area under the evaluation curve:
               mean over evaluation points of (R - R_random) / (R_best - R_random),
               where R_best is the best evaluation seen in any run on that env
  steps_to_thr first evaluation step at which return >= threshold (NaN if never)
  success      steps_to_thr is not NaN
  return_per_cpu_h   final return / training CPU-hours (training time excludes evaluation)
  drops        number of evaluations falling > 30 % (of the range above random) below the running max
Primary aggregate: interquartile mean (IQM) with 95 % stratified bootstrap CIs
(the rliable method of Agarwal et al., 2021).
Secondary: per-environment Welch's t-tests on final return.
"""
import numpy as np
import pandas as pd
from scipy import stats as sps

from common.seeding import THRESHOLDS

DROP_FRAC = 0.30


def _steps_to_threshold(g: pd.DataFrame, thr: float) -> float:
    hit = g[g["return"] >= thr]
    return float(hit.global_step.iloc[0]) if len(hit) else float("nan")


def _drops(r: np.ndarray, rand: float) -> int:
    running_max, count, in_drop = -np.inf, 0, False
    for x in r:
        running_max = max(running_max, x)
        drop = (running_max - x) > DROP_FRAC * max(running_max - rand, 1e-9)
        if drop and not in_drop:
            count += 1
        in_drop = drop
    return count


def per_run_metrics(ev: pd.DataFrame, random_ret: dict) -> pd.DataFrame:
    best = ev.groupby("env")["return"].max().to_dict()
    rows = []
    for (variant, env, seed), g in ev.groupby(["variant", "env", "seed"]):
        g = g.sort_values("global_step")
        rand = random_ret.get(env, 0.0)
        r = g["return"].to_numpy()
        thr = THRESHOLDS.get(env, np.inf)
        train_h = g.train_time_s.iloc[-1] / 3600
        final = float(np.mean(r[-5:]))
        rows.append({
            "variant": variant, "algo": g.algo.iloc[0], "env": env, "seed": seed, "device": g.device.iloc[0],
            "final": final,
            "auc_norm": float(np.mean((r - rand) / max(best[env] - rand, 1e-9))),
            "ret_300k": float(np.interp(300_000, g.global_step, r)),
            "steps_to_thr": _steps_to_threshold(g, thr),
            "train_hours": train_h,
            "hours_to_thr": float(g.train_time_s[g["return"] >= thr].iloc[0] / 3600) if (r >= thr).any() else np.nan,
            "return_per_cpu_h": final / train_h if train_h > 0 else np.nan,
            "drops": _drops(r, rand),
            "last_step": int(g.global_step.iloc[-1]),
        })
    out = pd.DataFrame(rows)
    out["success"] = ~out.steps_to_thr.isna()
    return out


def iqm(x) -> float:
    return float(sps.trim_mean(np.asarray(x, dtype=float), 0.25))


def bootstrap_iqm_ci(x, reps: int = 5000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    boots = [iqm(rng.choice(x, size=len(x), replace=True)) for _ in range(reps)]
    return float(np.quantile(boots, alpha / 2)), float(np.quantile(boots, 1 - alpha / 2))


def stratified_bootstrap_iqm(scores: np.ndarray, reps: int = 5000, seed: int = 0, alpha: float = 0.05):
    """Aggregate IQM with a stratified bootstrap CI, as in Agarwal et al. (2021) / rliable.

    ``scores`` has shape (num_runs, num_tasks). Each bootstrap replicate resamples runs with
    replacement *independently within each task* (stratified), then takes the IQM over all
    run x task scores. (Re-implemented because rliable 1.2 is incompatible with arch >= 8,
    the only arch versions with Python 3.14 wheels.)
    """
    rng = np.random.default_rng(seed)
    n_runs, n_tasks = scores.shape
    point = iqm(scores.ravel())
    boots = np.empty(reps)
    for b in range(reps):
        idx = rng.integers(0, n_runs, size=(n_runs, n_tasks))
        boots[b] = iqm(np.take_along_axis(scores, idx, axis=0).ravel())
    return point, float(np.quantile(boots, alpha / 2)), float(np.quantile(boots, 1 - alpha / 2))


def aggregate_iqm(metrics: pd.DataFrame, envs: list[str], variants: list[str], col: str = "final",
                  random_ret: dict | None = None, reps: int = 5000):
    """IQM of normalised scores across envs with stratified bootstrap 95% CIs.

    Scores are normalised per env as (R - R_random) / (R_best - R_random) so tasks share a scale.
    Returns {variant: (iqm, lo, hi)}. Runs are truncated to the common number of seeds per env.
    """
    random_ret = random_ret or {}
    best = metrics.groupby("env")[col].max().to_dict()
    out = {}
    for v in variants:
        sub = metrics[metrics.variant == v]
        cols = []
        for env in envs:
            s = sub[sub.env == env].sort_values("seed")[col].to_numpy()
            rand = random_ret.get(env, 0.0)
            cols.append((s - rand) / max(best.get(env, 1.0) - rand, 1e-9))
        n = min(len(c) for c in cols) if cols else 0
        if n:
            out[v] = stratified_bootstrap_iqm(np.stack([c[:n] for c in cols], axis=1), reps)
    return out


def welch(a, b) -> tuple[float, float]:
    t, p = sps.ttest_ind(np.asarray(a, float), np.asarray(b, float), equal_var=False)
    return float(t), float(p)
