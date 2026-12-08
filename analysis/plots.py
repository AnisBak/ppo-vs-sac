"""
All result figures (written to figures/). Regenerate from results/ alone:

    python -m analysis.plots
"""
import os

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis.aggregate import ROOT, load_eval, load_random_baseline, load_train
from analysis.stats import aggregate_iqm, per_run_metrics
from common.seeding import ENVS, THRESHOLDS

FIG = os.path.join(ROOT, "figures")
COLORS = {"PPO": "#1f77b4", "SAC": "#d62728", "SAC (alpha=0.2)": "#ff7f0e"}
plt.rcParams.update({"font.size": 13, "axes.titlesize": 15, "axes.labelsize": 13, "legend.fontsize": 12,
                     "axes.spines.top": False, "axes.spines.right": False})


def _ci_band(ax, g: pd.DataFrame, x: str, label: str, color: str, grid=None):
    """Mean across seeds with a 95 % bootstrap CI band, on a common x grid."""
    seeds = sorted(g.seed.unique())
    if grid is None:
        grid = np.sort(g[x].unique())
    curves = np.stack([np.interp(grid, s[x], s["return"], right=np.nan)
                       for _, s in ((k, g[g.seed == k].sort_values(x)) for k in seeds)])
    mean = np.nanmean(curves, 0)
    rng = np.random.default_rng(0)
    boots = np.stack([np.nanmean(curves[rng.integers(0, len(seeds), len(seeds))], 0) for _ in range(1000)])
    lo, hi = np.nanpercentile(boots, 2.5, 0), np.nanpercentile(boots, 97.5, 0)
    ax.plot(grid, mean, color=color, lw=2, label=f"{label} (n={len(seeds)})")
    ax.fill_between(grid, lo, hi, color=color, alpha=0.2)


def learning_curves(ev, rand, x="global_step", fname="learning_curves_steps.png", variants=("PPO", "SAC")):
    fig, axes = plt.subplots(1, len(ENVS), figsize=(18, 5))
    for ax, env in zip(axes, ENVS):
        sub = ev[ev.env == env]
        if x == "hours":
            grid = np.linspace(0, sub[x].max(), 200)
        else:
            grid = None
        for v in variants:
            g = sub[sub.variant == v]
            if len(g):
                _ci_band(ax, g, x, v, COLORS.get(v, "gray"), grid)
        if env in rand:
            ax.axhline(rand[env], color="gray", ls=":", lw=1.5, label="random policy")
        ax.axhline(THRESHOLDS[env], color="green", ls="--", lw=1, label=f"threshold {THRESHOLDS[env]:.0f}")
        ax.set_title(env)
        ax.set_xlabel("environment steps" if x == "global_step" else "training wall-clock hours (excl. eval)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("evaluation return (10 episodes)")
    axes[0].legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, fname), dpi=150)
    plt.close(fig)


def per_seed(ev, rand):
    fig, axes = plt.subplots(1, len(ENVS), figsize=(18, 5))
    for ax, env in zip(axes, ENVS):
        for v in ("PPO", "SAC"):
            for seed, g in ev[(ev.env == env) & (ev.variant == v)].groupby("seed"):
                ax.plot(g.global_step, g["return"], color=COLORS[v], alpha=0.6, lw=1.2,
                        label=v if seed == 1 else None)
        ax.set_title(f"{env}: individual seeds")
        ax.set_xlabel("environment steps")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("evaluation return")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "per_seed_curves.png"), dpi=150)
    plt.close(fig)


def iqm_bars(m, rand):
    variants = [v for v in ("PPO", "SAC") if v in m.variant.unique()]
    fig, axes = plt.subplots(1, len(ENVS) + 1, figsize=(20, 4.8))
    from analysis.stats import bootstrap_iqm_ci, iqm
    for ax, env in zip(axes, ENVS):
        for i, v in enumerate(variants):
            x = m[(m.env == env) & (m.variant == v)].final
            if len(x) == 0:
                continue
            c, (lo, hi) = iqm(x), bootstrap_iqm_ci(x)
            ax.bar(i, c, color=COLORS[v], alpha=0.85)
            ax.errorbar(i, c, yerr=[[c - lo], [hi - c]], color="k", capsize=6, lw=2)
            ax.scatter(np.full(len(x), i) + np.linspace(-0.15, 0.15, len(x)), x, color="k", s=14, zorder=3)
        ax.set_xticks(range(len(variants)), variants)
        ax.set_title(env)
        ax.grid(alpha=0.3, axis="y")
    axes[0].set_ylabel("final return: IQM, 95% CI, seeds")
    agg = aggregate_iqm(m, ENVS, variants, "final", rand)
    ax = axes[-1]
    for i, v in enumerate(variants):
        if v in agg:
            c, lo, hi = agg[v]
            ax.bar(i, c, color=COLORS[v], alpha=0.85)
            ax.errorbar(i, c, yerr=[[c - lo], [hi - c]], color="k", capsize=6, lw=2)
    ax.set_xticks(range(len(variants)), variants)
    ax.set_title("All envs (normalised IQM)")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "iqm_final_return.png"), dpi=150)
    plt.close(fig)


def ablation(ev):
    envs = ["HalfCheetah-v5", "Hopper-v5"]
    sub = ev[(ev.variant.isin(["SAC", "SAC (alpha=0.2)"])) & (ev.seed <= 3) & ev.env.isin(envs)]
    if sub.variant.nunique() < 2:
        return
    tr = load_train()
    tr = tr[(tr.variant == "SAC") & tr.env.isin(envs) & (tr.seed <= 3)]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for ax, env in zip(axes, envs):
        for v in ("SAC", "SAC (alpha=0.2)"):
            g = sub[(sub.env == env) & (sub.variant == v)]
            if len(g):
                _ci_band(ax, g, "global_step", "SAC (auto alpha)" if v == "SAC" else v, COLORS[v])
        ax.set_title(f"{env}: entropy ablation")
        ax.set_xlabel("environment steps")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("evaluation return")
    axes[0].legend()
    ax = axes[2]
    for env, ls in zip(envs, ("-", "--")):
        for seed, g in tr[tr.env == env].groupby("seed"):
            ax.plot(g.global_step, g.alpha, ls=ls, color=COLORS["SAC"], alpha=0.7,
                    label=env if seed == 1 else None)
    ax.axhline(0.2, color=COLORS["SAC (alpha=0.2)"], ls=":", label="fixed alpha = 0.2")
    ax.set_yscale("log")
    ax.set_title("Learned temperature alpha")
    ax.set_xlabel("environment steps")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "entropy_ablation.png"), dpi=150)
    plt.close(fig)


def compute_and_validation():
    """Left: same-machine CPU cost per 1M steps (H2). Right: our SAC vs Stable-Baselines3 SAC at 200k steps."""
    import json
    bp = os.path.join(ROOT, "results", "benchmark_speed_kaggle_cpu.json")
    val = os.path.join(ROOT, "results", "validation")
    if not (os.path.exists(bp) and os.path.isdir(val)):
        return
    bench = json.load(open(bp))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5))
    hrs = [bench["ppo"]["hours_per_1M_steps"], bench["sac"]["hours_per_1M_steps"]]
    bars = a1.bar(["PPO", "SAC"], hrs, color=[COLORS["PPO"], COLORS["SAC"]])
    for b, h in zip(bars, hrs):
        a1.text(b.get_x() + b.get_width() / 2, h + 0.2, f"{h:.2f} h", ha="center")
    a1.set_ylabel("CPU hours per 1M environment steps")
    a1.set_title(f"Training cost, same Kaggle CPU ({bench['workers']} parallel jobs): "
                 f"SAC {bench['sac_over_ppo']:.1f}x", fontsize=13)
    a1.grid(alpha=0.3, axis="y")
    for impl, color in (("ours", COLORS["SAC"]), ("sb3", "black")):
        for i, run in enumerate(sorted(os.listdir(os.path.join(val, impl)))):
            d = pd.read_csv(os.path.join(val, impl, run, "eval.csv"))
            a2.plot(d.global_step, d.eval_mean, color=color, ls="-" if i == 0 else "--", lw=2,
                    label=f"{'our SAC' if impl == 'ours' else 'Stable-Baselines3 SAC'}, seed {i + 1}")
    a2.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1e3:.0f}k"))
    a2.set_title("Validation: HalfCheetah-v5, 200k steps", fontsize=13)
    a2.set_xlabel("environment steps")
    a2.set_ylabel("evaluation return (10 episodes)")
    a2.legend()
    a2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "compute_and_validation.png"), dpi=150)
    plt.close(fig)


def main():
    os.makedirs(FIG, exist_ok=True)
    ev = load_eval()
    ev["hours"] = ev.train_time_s / 3600
    rand = load_random_baseline()
    m = per_run_metrics(ev, rand)
    main_ev = ev[ev.variant.isin(["PPO", "SAC"])]
    learning_curves(main_ev, rand)
    compute_and_validation()   # cost comparison uses the same-machine CPU benchmark (SAC trained on GPU)
    per_seed(main_ev, rand)
    iqm_bars(m[m.variant.isin(["PPO", "SAC"])], rand)
    ablation(ev)
    print("figures written to", FIG)


if __name__ == "__main__":
    main()
