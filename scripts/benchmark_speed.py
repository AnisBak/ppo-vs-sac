"""
Compute-cost benchmark: training speed of PPO and SAC under the same load as the
main experiment (N concurrent single-threaded processes on this machine).

Each worker trains for a short fixed number of steps with evaluation disabled
and reports steady-state seconds per 1,000 env steps. The SAC measurement
starts after learning_starts so it includes one gradient update per step.

Usage:
    python -m scripts.benchmark_speed --workers 4      -> results/benchmark_speed.json
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import time

WORKER = r"""
import sys, time, json, torch
torch.set_num_threads(1)
algo, env_id, steps = sys.argv[1], sys.argv[2], int(sys.argv[3])
from common.env_utils import make_env
if algo == "sac":
    from sac.config import SACConfig
    from sac.sac import SACAgent
    from sac.replay_buffer import ReplayBuffer
    cfg = SACConfig()
    env = make_env(env_id, normalize_obs=False, scale_reward=False, clip_action=False)
    od, ad = env.observation_space.shape[0], env.action_space.shape[0]
    agent, buf = SACAgent(od, ad, cfg), ReplayBuffer(100_000, od, ad)
    obs, _ = env.reset(seed=0)
    for _ in range(1_000):                      # warm buffer with random actions
        a = env.action_space.sample(); n, r, te, tr, _ = env.step(a); buf.add(obs, a, r, n, te)
        obs = env.reset()[0] if te or tr else n
    t0 = time.perf_counter()
    for _ in range(steps):
        a = agent.act(obs); n, r, te, tr, _ = env.step(a); buf.add(obs, a, r, n, te)
        obs = env.reset()[0] if te or tr else n
        agent.update(buf.sample(cfg.batch_size))
    dt = time.perf_counter() - t0
else:
    from ppo.config import PPOConfig
    from ppo.networks import ActorCritic
    from ppo.ppo import PPOAgent
    from ppo.buffer import RolloutBuffer
    cfg = PPOConfig()
    env = make_env(env_id, cfg.gamma, 0)
    od, ad = env.observation_space.shape[0], env.action_space.shape[0]
    model = ActorCritic(od, ad, cfg.hidden_size); agent = PPOAgent(model, cfg)
    buf = RolloutBuffer(cfg.num_steps, od, ad)
    obs, _ = env.reset(seed=0)
    n_roll = max(1, steps // cfg.num_steps)
    t0 = time.perf_counter()
    for _ in range(n_roll):
        buf.reset()
        for _ in range(cfg.num_steps):
            with torch.no_grad():
                a, lp, _, v = model.get_action_and_value(torch.as_tensor(obs).unsqueeze(0))
            n, r, te, tr, _ = env.step(a.squeeze(0).numpy())
            buf.add(obs, a.squeeze(0).numpy(), lp.item(), r, float(te or tr), v.item())
            obs = env.reset()[0] if te or tr else n
        buf.compute_gae(0.0, 0.0, cfg.gamma, cfg.gae_lambda)
        agent.update(buf.get_tensors())
    steps = n_roll * cfg.num_steps
    dt = time.perf_counter() - t0
print(json.dumps({"algo": algo, "env": env_id, "steps": steps, "sec_per_1k": 1000 * dt / steps}))
"""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--env", default="HalfCheetah-v5")
    p.add_argument("--sac-steps", type=int, default=3_000)
    p.add_argument("--ppo-steps", type=int, default=20_480)
    p.add_argument("--out", default=None, help="output JSON (default: results/benchmark_speed.json)")
    a = p.parse_args()
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    results = {"workers": a.workers, "env": a.env, "machine": platform.processor()}
    for algo, steps in (("ppo", a.ppo_steps), ("sac", a.sac_steps)):
        procs = [subprocess.Popen([sys.executable, "-c", WORKER, algo, a.env, str(steps)], cwd=root, env=env,
                                  stdout=subprocess.PIPE, text=True) for _ in range(a.workers)]
        outs = [json.loads(pr.communicate()[0].strip().splitlines()[-1]) for pr in procs]
        s = sum(o["sec_per_1k"] for o in outs) / len(outs)
        results[algo] = {"sec_per_1k_steps": s, "hours_per_1M_steps": s * 1000 / 3600,
                         "per_worker": [o["sec_per_1k"] for o in outs]}
        print(f"{algo.upper()}: {s:.2f} s / 1k steps  ->  {s * 1000 / 3600:.2f} h per 1M steps "
              f"({a.workers} concurrent workers)", flush=True)
    results["sac_over_ppo"] = results["sac"]["sec_per_1k_steps"] / results["ppo"]["sec_per_1k_steps"]
    print(f"SAC / PPO cost ratio: {results['sac_over_ppo']:.1f}x")
    out = a.out or os.path.join(root, "results", "benchmark_speed.json")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
