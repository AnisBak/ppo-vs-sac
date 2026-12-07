"""
Deterministic policy evaluation on a separate environment.

Both algorithms are evaluated identically: a fresh environment with raw
(unscaled) rewards, the policy's deterministic action (Gaussian mean for PPO,
tanh(mean) for SAC), and 10 episodes from fixed reset seeds. For PPO the
training observation-normalisation statistics are copied in and frozen so the
policy sees exactly the inputs it was trained on.
"""
from typing import Callable

import numpy as np

from common.env_utils import ObsNormalizer, find_wrapper, make_env


def run_episodes(env, policy_fn: Callable, n: int, seed: int) -> list[float]:
    """Run ``n`` episodes and return the undiscounted raw return of each."""
    returns = []
    for i in range(n):
        obs, _ = env.reset(seed=seed + i)
        done, ep_ret = False, 0.0
        while not done:
            obs, r, term, trunc, _ = env.step(policy_fn(obs))
            ep_ret += float(r)
            done = term or trunc
        returns.append(ep_ret)
    return returns


class Evaluator:
    """Holds one evaluation env per run so it is not rebuilt every 10k steps."""

    def __init__(self, env_id: str, normalize_obs: bool, seed: int = 10_000, n_episodes: int = 10,
                 clip_action: bool = True):
        self.env = make_env(env_id, seed=seed, training=False, normalize_obs=normalize_obs,
                            scale_reward=False, clip_action=clip_action)
        self.normalize_obs = normalize_obs
        self.seed, self.n = seed, n_episodes

    def __call__(self, policy_fn: Callable, obs_rms_state: dict | None = None) -> list[float]:
        if self.normalize_obs:
            if obs_rms_state is None:
                raise ValueError("obs_rms_state is required when normalize_obs=True")
            find_wrapper(self.env, ObsNormalizer).rms.load_state_dict(obs_rms_state)
        return run_episodes(self.env, policy_fn, self.n, self.seed)

    def close(self):
        self.env.close()


def random_policy_returns(env_id: str, n: int = 10, seed: int = 10_000) -> list[float]:
    env = make_env(env_id, seed=seed, training=False, normalize_obs=False, scale_reward=False,
                   clip_action=False)   # uniform samples from the true [-1, 1] box
    out = run_episodes(env, lambda o: env.action_space.sample(), n, seed)
    env.close()
    return out


def summarize(returns: list[float]) -> tuple[float, float]:
    return float(np.mean(returns)), float(np.std(returns))
