"""
Result tables (figures/*.csv + figures/*.md) and the H1-H4 verdicts.

    python -m analysis.tables
"""
import json
import os

import numpy as np
import pandas as pd

from analysis.aggregate import ROOT, load_eval, load_random_baseline
from analysis.stats import bootstrap_iqm_ci, iqm, per_run_metrics, welch
from common.seeding import ENVS

FIG = os.path.join(ROOT, "figures")


def fmt_ci(x):
    c, (lo, hi) = iqm(x), bootstrap_iqm_ci(x)
    return f"{c:,.0f} [{lo:,.0f}, {hi:,.0f}]"


def main_table(m):
    rows = []
    for env in ENVS:
        for v in ("PPO", "SAC"):
            g = m[(m.env == env) & (m.variant == v)]
            if not len(g):
                continue
            rows.append({"env": env, "algo": v, "seeds": len(g),
                         "final IQM [95% CI]": fmt_ci(g.final),
                         "return @300k (mean)": f"{g.ret_300k.mean():,.0f}",
                         "norm. AUC": f"{g.auc_norm.mean():.2f}",
                         "success rate": f"{g.success.mean():.0%}",
                         "steps to threshold (median)": "-" if g.success.sum() == 0 else
                         f"{np.nanmedian(g.steps_to_thr) / 1e3:,.0f}k",
                         "across-seed std": f"{g.final.std(ddof=1):,.0f}" if len(g) > 1 else "-",
                         "large drops (mean)": f"{g.drops.mean():.1f}"})
    return pd.DataFrame(rows)


def compute_table(m, bench):
    cpu = m[(m.device == "cpu") & m.variant.isin(["PPO", "SAC"])]
    rows = []
    for env in ENVS:
        for v in ("PPO", "SAC"):
            g = cpu[(cpu.env == env) & (cpu.variant == v)]
            if not len(g):
                continue
            rows.append({"env": env, "algo": v, "laptop runs": len(g),
                         "train hours / run": f"{g.train_hours.mean():.2f}",
                         "final return / CPU-hour": f"{g.return_per_cpu_h.mean():,.0f}",
                         "hours to threshold (median)": "-" if g.hours_to_thr.isna().all() else
                         f"{np.nanmedian(g.hours_to_thr):.2f}"})
    df = pd.DataFrame(rows)
    if bench:
        df.attrs["benchmark"] = (f"Benchmark [{bench.get('source', '')}] ({bench['workers']} concurrent workers): PPO "
                                 f"{bench['ppo']['hours_per_1M_steps']:.2f} h / 1M steps, SAC "
                                 f"{bench['sac']['hours_per_1M_steps']:.2f} h / 1M steps "
                                 f"({bench['sac_over_ppo']:.1f}x)")
    return df


def hypotheses(m, bench):
    out = []
    # H1: SAC > PPO at 300k and 1M on every env; largest gap on HalfCheetah.
    gaps, ok = {}, True
    for env in ENVS:
        p, s = m[(m.env == env) & (m.variant == "PPO")], m[(m.env == env) & (m.variant == "SAC")]
        if not (len(p) and len(s)):
            ok = None
            continue
        t, pv = welch(s.final, p.final)
        lo_s, _ = bootstrap_iqm_ci(s.final)
        _, hi_p = bootstrap_iqm_ci(p.final)
        win = iqm(s.final) > iqm(p.final) and iqm(s.ret_300k) > iqm(p.ret_300k)
        ok = ok and win
        gaps[env] = (iqm(s.final) - iqm(p.final)) / max(abs(iqm(p.final)), 1)
        out.append({"hypothesis": "H1", "env": env,
                    "evidence": f"final IQM SAC {iqm(s.final):,.0f} vs PPO {iqm(p.final):,.0f}; "
                                f"@300k {iqm(s.ret_300k):,.0f} vs {iqm(p.ret_300k):,.0f}; "
                                f"CIs {'separate' if lo_s > hi_p else 'overlap'}; Welch p={pv:.3g}",
                    "verdict": "supported" if win else "not supported"})
    if gaps:
        biggest = max(gaps, key=gaps.get)
        out.append({"hypothesis": "H1", "env": "all",
                    "evidence": f"largest relative gap on {biggest} ({gaps[biggest]:+.0%})",
                    "verdict": ("supported" if ok and biggest == "HalfCheetah-v5" else
                                "partly supported" if ok else "not supported")})
    # H2: PPO >= 4x cheaper per 1M steps; gap narrows/reverses per CPU-hour.
    cpu = m[m.device == "cpu"]
    ratio = None
    if bench:
        ratio = bench["sac_over_ppo"]
    elif len(cpu[cpu.variant == "SAC"]) and len(cpu[cpu.variant == "PPO"]):
        ratio = cpu[cpu.variant == "SAC"].train_hours.mean() / cpu[cpu.variant == "PPO"].train_hours.mean()
    if ratio is not None:
        def sac_per_h(env):
            s = cpu[(cpu.env == env) & (cpu.variant == "SAC")]
            if len(s):
                return s.return_per_cpu_h.mean()
            # SAC trained on GPU: convert with the same-machine CPU benchmark (hours per 1M steps)
            g = m[(m.env == env) & (m.variant == "SAC")]
            return g.final.mean() / bench["sac"]["hours_per_1M_steps"] if bench and len(g) else np.nan
        per_h = {env: (sac_per_h(env), cpu[(cpu.env == env) & (cpu.variant == "PPO")].return_per_cpu_h.mean())
                 for env in ENVS}
        narrower = [env for env, (s, p) in per_h.items() if np.isfinite(s) and np.isfinite(p) and s <= p]
        out.append({"hypothesis": "H2", "env": "all",
                    "evidence": f"SAC costs {ratio:.1f}x more time per step; PPO has higher return per "
                                f"CPU-hour on {', '.join(narrower) or 'no env'}",
                    "verdict": "supported" if ratio >= 4 and narrower else
                               "partly supported" if ratio >= 4 else "not supported"})
    # H3: PPO lower across-seed variance on Hopper and Walker2d.
    for env in ("Hopper-v5", "Walker2d-v5"):
        p, s = m[(m.env == env) & (m.variant == "PPO")], m[(m.env == env) & (m.variant == "SAC")]
        if len(p) > 1 and len(s) > 1:
            cv_p, cv_s = p.final.std() / abs(p.final.mean()), s.final.std() / abs(s.final.mean())
            out.append({"hypothesis": "H3", "env": env,
                        "evidence": f"std PPO {p.final.std():,.0f} vs SAC {s.final.std():,.0f} "
                                    f"(CV {cv_p:.2f} vs {cv_s:.2f}); drops PPO {p.drops.mean():.1f} vs SAC {s.drops.mean():.1f}",
                        "verdict": "supported" if cv_p < cv_s else "not supported"})
    # H4: auto alpha matches or beats fixed alpha=0.2.
    for env in ("HalfCheetah-v5", "Hopper-v5"):
        a = m[(m.env == env) & (m.variant == "SAC") & (m.seed <= 3)]
        f = m[(m.env == env) & (m.variant == "SAC (alpha=0.2)")]
        if len(a) and len(f):
            t, pv = welch(a.final, f.final) if len(a) > 1 and len(f) > 1 else (np.nan, np.nan)
            better_or_equal = a.final.mean() >= f.final.mean() or pv > 0.05
            out.append({"hypothesis": "H4", "env": env,
                        "evidence": f"auto {a.final.mean():,.0f} vs fixed {f.final.mean():,.0f} "
                                    f"(n=3 each, Welch p={pv:.3g})",
                        "verdict": "supported" if better_or_equal else "not supported"})
    return pd.DataFrame(out)


def save(df, name):
    df.to_csv(os.path.join(FIG, name + ".csv"), index=False)
    with open(os.path.join(FIG, name + ".md"), "w", encoding="utf-8") as f:
        f.write(df.to_markdown(index=False) if hasattr(df, "to_markdown") else df.to_string(index=False))
        if df.attrs.get("benchmark"):
            f.write("\n\n" + df.attrs["benchmark"] + "\n")
    print(f"\n== {name} ==\n{df.to_string(index=False)}")
    if df.attrs.get("benchmark"):
        print(df.attrs["benchmark"])


def main():
    os.makedirs(FIG, exist_ok=True)
    ev = load_eval()
    rand = load_random_baseline()
    m = per_run_metrics(ev, rand)
    m.to_csv(os.path.join(FIG, "per_run_metrics.csv"), index=False)
    # Compute evidence for H2: same-machine CPU benchmark from the Kaggle CPU session (laptop as fallback).
    bench = None
    for name in ("benchmark_speed_kaggle_cpu.json", "benchmark_speed_laptop.json"):
        bp = os.path.join(ROOT, "results", name)
        if os.path.exists(bp):
            bench = {**json.load(open(bp)), "source": name}
            break
    save(main_table(m), "table_main_results")
    save(compute_table(m, bench), "table_compute")
    save(hypotheses(m, bench), "table_hypotheses")
    if rand:
        print("\nrandom baseline:", {k: round(v, 1) for k, v in rand.items()})


if __name__ == "__main__":
    main()
