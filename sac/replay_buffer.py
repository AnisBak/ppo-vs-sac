"""
Uniform experience replay (preallocated NumPy ring buffer).

Only the *terminated* flag is stored. A time-limit truncation is not a real
terminal state, so its transition keeps terminated=0 and the target
bootstraps from Q(s', a'), the off-policy equivalent of the truncation
bootstrapping in the PPO code.
"""
import numpy as np
import torch


class ReplayBuffer:
    def __init__(self, capacity: int, obs_dim: int, act_dim: int, seed: int = 0):
        self.capacity = capacity
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, act_dim), dtype=np.float32)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.terminated = np.zeros(capacity, dtype=np.float32)
        self.ptr, self.size = 0, 0
        self.rng = np.random.default_rng(seed)

    def add(self, obs, action, reward, next_obs, terminated) -> None:
        i = self.ptr
        self.obs[i], self.actions[i], self.rewards[i] = obs, action, reward
        self.next_obs[i], self.terminated[i] = next_obs, float(terminated)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, device="cpu") -> dict:
        idx = self.rng.integers(0, self.size, size=batch_size)
        to_t = lambda x: torch.as_tensor(x[idx], device=device)
        return {"obs": to_t(self.obs), "actions": to_t(self.actions), "rewards": to_t(self.rewards),
                "next_obs": to_t(self.next_obs), "terminated": to_t(self.terminated)}

    def __len__(self) -> int:
        return self.size

    # ---- (de)serialisation for resumable runs ----
    def save(self, path: str) -> None:
        n = self.size
        # Uncompressed: float data barely compresses, and saving is much faster.
        np.savez(path, obs=self.obs[:n], next_obs=self.next_obs[:n], actions=self.actions[:n],
                 rewards=self.rewards[:n], terminated=self.terminated[:n], ptr=self.ptr, size=self.size,
                 rng=np.array([self.rng.bit_generator.state], dtype=object))

    def load(self, path: str) -> None:
        d = np.load(path, allow_pickle=True)
        n = int(d["size"])
        self.obs[:n], self.next_obs[:n], self.actions[:n] = d["obs"], d["next_obs"], d["actions"]
        self.rewards[:n], self.terminated[:n] = d["rewards"], d["terminated"]
        self.ptr, self.size = int(d["ptr"]), n
        self.rng.bit_generator.state = d["rng"][0]
