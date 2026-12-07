"""
PPO training loop (ported from Week 6) with the shared evaluation/logging protocol.

One iteration = one PPO update:
  1. Collect `num_steps` transitions with the current policy (rollout).
  2. Compute GAE advantages and value targets.
  3. Optimise the clipped surrogate objective for `update_epochs` epochs.
  4. Log diagnostics.
Every 10,000 env steps the current policy is evaluated for 10 deterministic
episodes on a separate environment (common/evaluation.py).

Resumable runs: with --resume, the training state (model, optimiser, obs/reward
normaliser statistics, RNG, counters) is saved at update boundaries every
--resume-every updates and when a stop is requested (SIGTERM or --stop-file).
A resumed run starts a fresh episode (the env itself cannot be snapshotted).

Usage:
    python -m ppo.train --env Hopper-v5 --seed 1
    python -m ppo.train --env Hopper-v5 --seed 1 --resume --ckpt-dir /kaggle/working/resume/ppo_Hopper-v5_seed1
"""
import argparse
import json
import os

import numpy as np
import torch

from common.env_utils import ObsNormalizer, RewardScaler, find_wrapper, make_env
from common.evaluation import Evaluator
from common.logger import RunLogger, Timer, truncate_csv_after
from common.seeding import DEMO_CKPTS, EVAL_EVERY, ckpt_name, rng_state, set_rng_state, set_seed
from common.stopping import STOPPED_EXIT_CODE, StopSignal
from ppo.buffer import RolloutBuffer
from ppo.config import PPOConfig
from ppo.networks import ActorCritic
from ppo.ppo import PPOAgent

TRAIN_FIELDS = ["update", "lr", "policy_loss", "value_loss", "entropy", "approx_kl", "clip_frac",
                "explained_var", "action_std", "mean_return_last10"]


def parse_args() -> PPOConfig:
    p = argparse.ArgumentParser()
    p.add_argument("--env", default=PPOConfig.env_id)
    p.add_argument("--total-steps", type=int, default=PPOConfig.total_timesteps)
    p.add_argument("--seed", type=int, default=PPOConfig.seed)
    p.add_argument("--results-dir", default=PPOConfig.results_dir)
    p.add_argument("--eval-every", type=int, default=EVAL_EVERY)
    p.add_argument("--tag", default="", help="suffix for the run directory")
    p.add_argument("--device", default="cpu", help="accepted for queue compatibility; PPO always runs on CPU")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--ckpt-dir", default=None, help="resume state location (default: <run>/resume)")
    p.add_argument("--resume-every", type=int, default=25, help="updates between resume snapshots")
    p.add_argument("--stop-file", default=None)
    a = p.parse_args()
    cfg = PPOConfig(env_id=a.env, total_timesteps=a.total_steps, seed=a.seed, results_dir=a.results_dir)
    cfg.tag, cfg.eval_every = a.tag, a.eval_every
    return cfg, a


def save_ckpt(path, model, env, obs_dim, act_dim, cfg, step):
    obs_norm = find_wrapper(env, ObsNormalizer)
    torch.save({"algo": "ppo", "model": model.state_dict(), "obs_rms": obs_norm.rms.state_dict(),
                "obs_dim": obs_dim, "act_dim": act_dim, "config": cfg.to_dict(), "global_step": step},
               path)


def main():
    cfg, a = parse_args()
    set_seed(cfg.seed)
    torch.set_num_threads(1)  # small MLPs run fastest single-threaded on CPU
    out_dir = os.path.join(cfg.results_dir, f"{cfg.env_id}_seed{cfg.seed}{cfg.tag}")
    os.makedirs(out_dir, exist_ok=True)
    if os.path.exists(os.path.join(out_dir, "done.json")):
        print(f"{out_dir} already finished (done.json exists); nothing to do.", flush=True)
        return
    ckpt_dir = a.ckpt_dir or os.path.join(out_dir, "resume")
    state_path = os.path.join(ckpt_dir, "state.pt")
    resuming = a.resume and os.path.exists(state_path)
    if not resuming:
        with open(os.path.join(out_dir, "config.json"), "w") as f:
            json.dump({**cfg.to_dict(), "algo": "ppo", "tag": cfg.tag, "device": "cpu"}, f, indent=2)

    env = make_env(cfg.env_id, cfg.gamma, cfg.seed, cfg.obs_clip, cfg.reward_clip, training=True)
    obs_dim, act_dim = env.observation_space.shape[0], env.action_space.shape[0]
    model = ActorCritic(obs_dim, act_dim, cfg.hidden_size)
    agent = PPOAgent(model, cfg)
    buffer = RolloutBuffer(cfg.num_steps, obs_dim, act_dim)
    evaluator = Evaluator(cfg.env_id, normalize_obs=True)
    obs_norm = find_wrapper(env, ObsNormalizer)
    rew_scaler = find_wrapper(env, RewardScaler)
    stopper = StopSignal(a.stop_file)

    start_update, global_step, recent_returns, timer = 1, 0, [], Timer()
    if resuming:
        st = torch.load(state_path, weights_only=False)
        model.load_state_dict(st["model"])
        agent.optimizer.load_state_dict(st["optimizer"])
        obs_norm.rms.load_state_dict(st["obs_rms"])
        rew_scaler.rms.load_state_dict(st["rew_rms"])
        set_rng_state(st["rng"])
        start_update, global_step = st["update"] + 1, st["global_step"]
        recent_returns = st["recent_returns"]
        timer = Timer(offset=st["train_time_s"], wall_offset=st["wall_time_s"])
        for name in ("eval.csv", "train.csv", "episodes.csv"):
            truncate_csv_after(os.path.join(out_dir, name), global_step)
        print(f"Resumed from update {st['update']} (step {global_step})", flush=True)
    log = RunLogger(out_dir, TRAIN_FIELDS, append=resuming)

    def snapshot(update, step):
        timer.pause()
        os.makedirs(ckpt_dir, exist_ok=True)
        tmp = state_path + ".tmp"
        torch.save({"model": model.state_dict(), "optimizer": agent.optimizer.state_dict(),
                    "obs_rms": obs_norm.rms.state_dict(), "rew_rms": rew_scaler.rms.state_dict(),
                    "rng": rng_state(), "update": update, "global_step": step,
                    "recent_returns": recent_returns[-10:],
                    "train_time_s": timer.train, "wall_time_s": timer.wall}, tmp)
        os.replace(tmp, state_path)
        timer.resume()
    print(f"PPO {cfg.env_id} seed {cfg.seed}: obs_dim={obs_dim}, act_dim={act_dim}, updates={cfg.num_updates}",
          flush=True)

    def policy_fn(o):
        return model.act_deterministic(torch.as_tensor(o).unsqueeze(0)).squeeze(0).numpy()

    def evaluate(step):
        timer.pause()
        returns = evaluator(policy_fn, obs_norm.rms.state_dict())
        timer.resume()
        return log.log_eval(step, timer.wall, timer.train, returns)

    obs, _ = env.reset(seed=cfg.seed + global_step)
    done = 0.0
    last_eval = evaluate(0) if not resuming else float("nan")

    for update in range(start_update, cfg.num_updates + 1):
        lr = agent.set_lr(1.0 - (update - 1) / cfg.num_updates)

        # ---------------- 1. Rollout ----------------
        buffer.reset()
        for _ in range(cfg.num_steps):
            global_step += 1
            obs_t = torch.as_tensor(obs).unsqueeze(0)
            with torch.no_grad():
                action, logp, _, value = model.get_action_and_value(obs_t)
            action_np = action.squeeze(0).numpy()
            next_obs, reward, terminated, truncated, info = env.step(action_np)

            # Time-limit truncation: bootstrap from V(final state) instead of treating it as terminal.
            if truncated and not terminated:
                with torch.no_grad():
                    final_v = model.get_value(torch.as_tensor(next_obs).unsqueeze(0)).item()
                reward += cfg.gamma * final_v

            buffer.add(obs, action_np, logp.item(), reward, done, value.item())

            if terminated or truncated:
                ep_ret, ep_len = float(info["episode"]["r"]), int(info["episode"]["l"])
                log.episodes.write({"global_step": global_step, "episode_return": ep_ret,
                                    "episode_length": ep_len})
                recent_returns.append(ep_ret)
                next_obs, _ = env.reset()
                done = 1.0
            else:
                done = 0.0
            obs = next_obs

            # The policy is fixed during a rollout, so evaluating mid-rollout is exact.
            if global_step % cfg.eval_every == 0:
                last_eval = evaluate(global_step)
            if global_step in DEMO_CKPTS:
                save_ckpt(os.path.join(out_dir, ckpt_name(global_step)), model, env, obs_dim, act_dim,
                          cfg, global_step)

        # ---------------- 2. GAE ----------------
        with torch.no_grad():
            last_value = model.get_value(torch.as_tensor(obs).unsqueeze(0)).item()
        buffer.compute_gae(last_value, done, cfg.gamma, cfg.gae_lambda)

        # ---------------- 3. PPO update ----------------
        stats = agent.update(buffer.get_tensors())

        # ---------------- 4. Logging ----------------
        sps = int(global_step / max(timer.train, 1e-9))
        mean10 = float(np.mean(recent_returns[-10:])) if recent_returns else float("nan")
        log.train.write({"global_step": global_step, "wall_time_s": round(timer.wall, 2), "sps": sps,
                         "update": update, "lr": lr, **stats,
                         "action_std": float(model.actor_logstd.exp().mean().item()),
                         "mean_return_last10": mean10})
        if a.resume and update % a.resume_every == 0 and update < cfg.num_updates:
            snapshot(update, global_step)
        if update < cfg.num_updates and stopper.requested():
            if a.resume:
                snapshot(update, global_step)
            log.close()
            evaluator.close()
            env.close()
            print(f"Stop requested: saved resume state at update {update} (step {global_step}); exiting.",
                  flush=True)
            raise SystemExit(STOPPED_EXIT_CODE)
        if update % 10 == 0 or update == 1:
            print(f"upd {update:4d}/{cfg.num_updates} step {global_step:8d} | train ret(10) {mean10:8.1f} | "
                  f"eval {last_eval:8.1f} | kl {stats['approx_kl']:.4f} ev {stats['explained_var']:.3f} | "
                  f"{sps} sps", flush=True)

    if global_step % cfg.eval_every != 0:
        evaluate(global_step)
    save_ckpt(os.path.join(out_dir, "final.pt"), model, env, obs_dim, act_dim, cfg, global_step)
    with open(os.path.join(out_dir, "done.json"), "w") as f:
        json.dump({"global_step": global_step, "wall_time_s": timer.wall, "train_time_s": timer.train,
                   "device": "cpu"}, f)
    log.close()
    evaluator.close()
    env.close()
    if os.path.exists(state_path):
        os.remove(state_path)
    print(f"Done in {timer.wall / 60:.1f} min (train {timer.train / 60:.1f} min). Results in {out_dir}",
          flush=True)


if __name__ == "__main__":
    main()
