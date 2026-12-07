"""
SAC training loop with the shared evaluation/logging protocol.

  steps 1..learning_starts : uniform-random actions (fills the replay buffer)
  afterwards               : a ~ pi(.|s), store transition, one gradient update per env step
Every 10,000 steps the deterministic policy tanh(mu(s)) is evaluated for 10
episodes on a separate environment.

Resumable runs (used on Colab): with --resume, a full training state (networks,
optimisers, log-alpha, replay buffer, RNG states, counters) is written to
--ckpt-dir every --resume-every steps and reloaded on restart. The env itself
cannot be snapshotted, so a resumed run starts a fresh episode; the partial
episode in progress at checkpoint time is dropped (it is never in eval.csv).

Usage:
    python -m sac.train --env Hopper-v5 --seed 1
    python -m sac.train --env Hopper-v5 --seed 1 --fixed-alpha 0.2 --tag _alpha0.2
    python -m sac.train --env Hopper-v5 --seed 4 --device cuda --resume --ckpt-dir /content/drive/...
"""
import argparse
import json
import os

import numpy as np
import torch

from common.env_utils import make_env
from common.evaluation import Evaluator
from common.logger import RunLogger, Timer, truncate_csv_after
from common.stopping import STOPPED_EXIT_CODE, StopSignal
from common.seeding import DEMO_CKPTS, EVAL_EVERY, ckpt_name, rng_state, set_rng_state, set_seed
from sac.config import SACConfig
from sac.replay_buffer import ReplayBuffer
from sac.sac import SACAgent

TRAIN_FIELDS = ["critic_loss", "actor_loss", "alpha_loss", "alpha", "entropy", "q_mean", "mean_return_last10"]
LOG_EVERY = 1_000


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--env", default=SACConfig.env_id)
    p.add_argument("--total-steps", type=int, default=SACConfig.total_timesteps)
    p.add_argument("--seed", type=int, default=SACConfig.seed)
    p.add_argument("--results-dir", default=SACConfig.results_dir)
    p.add_argument("--fixed-alpha", type=float, default=None, help="disable autotuning, use this alpha")
    p.add_argument("--learning-starts", type=int, default=SACConfig.learning_starts)
    p.add_argument("--eval-every", type=int, default=EVAL_EVERY)
    p.add_argument("--tag", default="")
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--threads", type=int, default=1, help="torch CPU threads")
    p.add_argument("--resume", action="store_true", help="save/load full training state")
    p.add_argument("--ckpt-dir", default=None, help="where resume state lives (default: <run>/resume)")
    p.add_argument("--resume-every", type=int, default=50_000)
    p.add_argument("--stop-file", default=None, help="if this file appears, save resume state and exit (code 3)")
    a = p.parse_args()
    cfg = SACConfig(env_id=a.env, total_timesteps=a.total_steps, seed=a.seed, results_dir=a.results_dir,
                    learning_starts=a.learning_starts)
    if a.fixed_alpha is not None:
        cfg.autotune, cfg.alpha = False, a.fixed_alpha
    return cfg, a


def save_policy(path, agent, obs_dim, act_dim, cfg, step):
    torch.save({"algo": "sac", "actor": agent.actor.state_dict(), "obs_dim": obs_dim, "act_dim": act_dim,
                "config": cfg.to_dict(), "global_step": step, "alpha": float(agent.alpha)}, path)


def save_resume(ckpt_dir, agent, buffer, state):
    """Write to temp files then rename, so a disconnect mid-save never corrupts the last good state."""
    os.makedirs(ckpt_dir, exist_ok=True)
    buffer.save(os.path.join(ckpt_dir, "buffer_tmp.npz"))
    torch.save({"agent": agent.state_dict(), **state}, os.path.join(ckpt_dir, "state_tmp.pt"))
    os.replace(os.path.join(ckpt_dir, "buffer_tmp.npz"), os.path.join(ckpt_dir, "buffer.npz"))
    os.replace(os.path.join(ckpt_dir, "state_tmp.pt"), os.path.join(ckpt_dir, "state.pt"))


def main():
    cfg, a = parse_args()
    set_seed(cfg.seed)
    torch.set_num_threads(a.threads)
    device = a.device if (a.device == "cpu" or torch.cuda.is_available()) else "cpu"
    if device != a.device:
        print("CUDA not available, falling back to CPU", flush=True)
    out_dir = os.path.join(cfg.results_dir, f"{cfg.env_id}_seed{cfg.seed}{a.tag}")
    ckpt_dir = a.ckpt_dir or os.path.join(out_dir, "resume")
    os.makedirs(out_dir, exist_ok=True)
    if os.path.exists(os.path.join(out_dir, "done.json")):
        print(f"{out_dir} already finished (done.json exists); nothing to do.", flush=True)
        return

    env = make_env(cfg.env_id, cfg.gamma, cfg.seed, training=True, normalize_obs=False, scale_reward=False,
                   clip_action=False)   # tanh policy is already bounded; keep the true action box
    obs_dim, act_dim = env.observation_space.shape[0], env.action_space.shape[0]
    agent = SACAgent(obs_dim, act_dim, cfg, device, env.action_space.low, env.action_space.high)
    buffer = ReplayBuffer(cfg.buffer_size, obs_dim, act_dim, seed=cfg.seed)
    evaluator = Evaluator(cfg.env_id, normalize_obs=False, clip_action=False)
    assert np.isfinite(env.action_space.low).all(), "SAC needs a bounded action space"

    # ---- Resume ----
    start_step, recent_returns, timer = 0, [], Timer()
    resuming = a.resume and os.path.exists(os.path.join(ckpt_dir, "state.pt"))
    if resuming:
        st = torch.load(os.path.join(ckpt_dir, "state.pt"), weights_only=False, map_location=device)
        agent.load_state_dict(st["agent"])
        buffer.load(os.path.join(ckpt_dir, "buffer.npz"))
        set_rng_state(st["rng"])
        start_step, recent_returns = st["global_step"], st["recent_returns"]
        timer = Timer(offset=st["train_time_s"], wall_offset=st["wall_time_s"])
        for name in ("eval.csv", "train.csv", "episodes.csv"):
            truncate_csv_after(os.path.join(out_dir, name), start_step)
        print(f"Resumed from step {start_step} ({len(buffer)} transitions in buffer)", flush=True)
    else:
        with open(os.path.join(out_dir, "config.json"), "w") as f:
            json.dump({**cfg.to_dict(), "algo": "sac", "tag": a.tag, "device": device}, f, indent=2)

    log = RunLogger(out_dir, TRAIN_FIELDS, append=resuming)
    print(f"SAC {cfg.env_id} seed {cfg.seed} on {device}: obs_dim={obs_dim}, act_dim={act_dim}, "
          f"autotune={cfg.autotune}, alpha0={cfg.alpha}", flush=True)

    def evaluate(step):
        timer.pause()
        returns = evaluator(lambda o: agent.act(o, deterministic=True))
        timer.resume()
        return log.log_eval(step, timer.wall, timer.train, returns)

    last_eval = evaluate(0) if not resuming else float("nan")
    obs, _ = env.reset(seed=cfg.seed + start_step)
    stats_acc, n_acc = None, 0
    stopper = StopSignal(a.stop_file)

    def snapshot(step):
        timer.pause()
        save_resume(ckpt_dir, agent, buffer, {"global_step": step, "rng": rng_state(),
                                              "recent_returns": recent_returns,
                                              "train_time_s": timer.train, "wall_time_s": timer.wall})
        timer.resume()

    for global_step in range(start_step + 1, cfg.total_timesteps + 1):
        # ---- Act ----
        if global_step <= cfg.learning_starts:
            action = env.action_space.sample()
        else:
            action = agent.act(obs)
        next_obs, reward, terminated, truncated, info = env.step(action)
        buffer.add(obs, action, reward, next_obs, terminated)   # truncation keeps terminated=0 -> bootstrap
        obs = next_obs
        if terminated or truncated:
            ep_ret = float(info["episode"]["r"])
            log.episodes.write({"global_step": global_step, "episode_return": ep_ret,
                                "episode_length": int(info["episode"]["l"])})
            recent_returns = (recent_returns + [ep_ret])[-10:]
            obs, _ = env.reset()

        # ---- Learn ----
        if global_step > cfg.learning_starts:
            for _ in range(cfg.updates_per_step):
                s = agent.update(buffer.sample(cfg.batch_size, agent.device))
                stats_acc = s if stats_acc is None else {k: stats_acc[k] + s[k] for k in s}
                n_acc += 1

        # ---- Log (tensors are only synced here, to keep GPU runs fast) ----
        if global_step % LOG_EVERY == 0:
            row = {k: float(v) / n_acc for k, v in stats_acc.items()} if stats_acc else {}
            stats_acc, n_acc = None, 0
            sps = int((global_step - start_step) / max(timer.train - (timer.offset), 1e-9))
            mean10 = float(np.mean(recent_returns)) if recent_returns else float("nan")
            log.train.write({"global_step": global_step, "wall_time_s": round(timer.wall, 2), "sps": sps,
                             **row, "mean_return_last10": mean10})
            if global_step % (10 * LOG_EVERY) == 0:
                print(f"step {global_step:8d} | train ret(10) {mean10:8.1f} | eval {last_eval:8.1f} | "
                      f"alpha {row.get('alpha', float('nan')):.4f} ent {row.get('entropy', float('nan')):+.2f} "
                      f"q {row.get('q_mean', float('nan')):8.1f} | {sps} sps", flush=True)

        if global_step % a.eval_every == 0:
            last_eval = evaluate(global_step)
        if global_step in DEMO_CKPTS:
            save_policy(os.path.join(out_dir, ckpt_name(global_step)), agent, obs_dim, act_dim, cfg, global_step)
        if a.resume and global_step % a.resume_every == 0 and global_step < cfg.total_timesteps:
            snapshot(global_step)
        if global_step % LOG_EVERY == 0 and global_step < cfg.total_timesteps and stopper.requested():
            if a.resume:
                snapshot(global_step)
            log.close()
            evaluator.close()
            env.close()
            print(f"Stop requested: saved resume state at step {global_step}; exiting.", flush=True)
            raise SystemExit(STOPPED_EXIT_CODE)

    final_step = cfg.total_timesteps
    if final_step % a.eval_every != 0:
        evaluate(final_step)
    save_policy(os.path.join(out_dir, "final.pt"), agent, obs_dim, act_dim, cfg, final_step)
    with open(os.path.join(out_dir, "done.json"), "w") as f:
        json.dump({"global_step": final_step, "wall_time_s": timer.wall, "train_time_s": timer.train,
                   "device": device}, f)
    log.close()
    evaluator.close()
    env.close()
    if a.resume:   # the run is complete; the (large) resume state is no longer needed
        for name in ("state.pt", "buffer.npz"):
            if os.path.exists(os.path.join(ckpt_dir, name)):
                os.remove(os.path.join(ckpt_dir, name))
    print(f"Done in {timer.wall / 60:.1f} min (train {timer.train / 60:.1f} min). Results in {out_dir}",
          flush=True)


if __name__ == "__main__":
    main()
