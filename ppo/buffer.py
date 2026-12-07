"""
Rollout storage and Generalized Advantage Estimation (GAE).

GAE (Schulman et al., 2016) estimates the advantage as an exponentially
weighted sum of one-step TD errors:

    delta_t = r_t + gamma * V(s_{t+1}) * (1 - done_{t+1}) - V(s_t)
    A_t     = delta_t + gamma * lambda * (1 - done_{t+1}) * A_{t+1}

lambda = 0 gives the low-variance / high-bias TD(0) advantage;
lambda = 1 gives the high-variance / unbiased Monte-Carlo advantage.
Value targets ("returns") are A_t + V(s_t).

Time-limit truncation: when an episode ends because of the time limit (not a
true terminal state) we bootstrap with V(final_obs) by folding
gamma * V(final_obs) into the reward, so the agent is not taught that
reaching step 1000 is a "death".
"""
import numpy as np
import torch


class RolloutBuffer:
    def __init__(self, num_steps: int, obs_dim: int, act_dim: int):
        self.num_steps = num_steps
        self.obs = np.zeros((num_steps, obs_dim), dtype=np.float32)
        self.actions = np.zeros((num_steps, act_dim), dtype=np.float32)
        self.logprobs = np.zeros(num_steps, dtype=np.float32)
        self.rewards = np.zeros(num_steps, dtype=np.float32)
        self.dones = np.zeros(num_steps, dtype=np.float32)   # 1 if s_t is the first state of a new episode
        self.values = np.zeros(num_steps, dtype=np.float32)
        self.advantages = np.zeros(num_steps, dtype=np.float32)
        self.returns = np.zeros(num_steps, dtype=np.float32)
        self.ptr = 0

    def add(self, obs, action, logprob, reward, done, value):
        i = self.ptr
        self.obs[i], self.actions[i], self.logprobs[i] = obs, action, logprob
        self.rewards[i], self.dones[i], self.values[i] = reward, done, value
        self.ptr += 1

    def compute_gae(self, last_value: float, last_done: float, gamma: float, lam: float) -> None:
        """Backward GAE recursion over the stored rollout."""
        last_gae = 0.0
        for t in reversed(range(self.num_steps)):
            if t == self.num_steps - 1:
                next_nonterminal = 1.0 - last_done
                next_value = last_value
            else:
                next_nonterminal = 1.0 - self.dones[t + 1]
                next_value = self.values[t + 1]
            delta = self.rewards[t] + gamma * next_value * next_nonterminal - self.values[t]
            last_gae = delta + gamma * lam * next_nonterminal * last_gae
            self.advantages[t] = last_gae
        self.returns = self.advantages + self.values

    def get_tensors(self, device="cpu") -> dict:
        to_t = lambda x: torch.as_tensor(x, device=device)
        return {
            "obs": to_t(self.obs), "actions": to_t(self.actions), "logprobs": to_t(self.logprobs),
            "advantages": to_t(self.advantages), "returns": to_t(self.returns), "values": to_t(self.values),
        }

    def reset(self):
        self.ptr = 0
