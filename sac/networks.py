"""
SAC networks.

Actor:   s -> MLP(256, ReLU, 256, ReLU) -> (mu, log_sigma)
         u ~ N(mu, sigma^2) (reparameterised),  a = tanh(u)
         log pi(a|s) = log N(u; mu, sigma) - sum_i log(1 - tanh(u_i)^2)
         The Jacobian term uses the stable identity
             log(1 - tanh(u)^2) = 2 * (log 2 - u - softplus(-2u)).
Critic:  two independent Q-networks  (s, a) -> MLP(256, ReLU, 256, ReLU) -> Q(s, a)
         (clipped double-Q; Fujimoto et al., 2018).

MuJoCo action bounds are [-1, 1], so tanh output needs no rescaling; a scale/bias
is still applied for generality.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

LOG_STD_MIN, LOG_STD_MAX = -20.0, 2.0


def mlp(in_dim: int, out_dim: int, hidden: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(),
                         nn.Linear(hidden, hidden), nn.ReLU(),
                         nn.Linear(hidden, out_dim))


def tanh_log_det_jacobian(u: torch.Tensor) -> torch.Tensor:
    """sum_i log(1 - tanh(u_i)^2), computed without catastrophic cancellation."""
    return (2.0 * (math.log(2.0) - u - F.softplus(-2.0 * u))).sum(-1)


class Actor(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 256,
                 act_low: float | torch.Tensor = -1.0, act_high: float | torch.Tensor = 1.0):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(obs_dim, hidden), nn.ReLU(),
                                   nn.Linear(hidden, hidden), nn.ReLU())
        self.mu = nn.Linear(hidden, act_dim)
        self.log_std = nn.Linear(hidden, act_dim)
        low, high = torch.as_tensor(act_low, dtype=torch.float32), torch.as_tensor(act_high, dtype=torch.float32)
        self.register_buffer("act_scale", ((high - low) / 2.0).expand(act_dim).clone())
        self.register_buffer("act_bias", ((high + low) / 2.0).expand(act_dim).clone())

    def forward(self, obs: torch.Tensor):
        h = self.trunk(obs)
        log_std = self.log_std(h).clamp(LOG_STD_MIN, LOG_STD_MAX)
        return self.mu(h), log_std

    def sample(self, obs: torch.Tensor):
        """Reparameterised sample. Returns (action, log_prob, deterministic_action)."""
        mu, log_std = self(obs)
        std = log_std.exp()
        u = mu + std * torch.randn_like(mu)
        # log N(u; mu, std), summed over action dims
        log_prob = (-0.5 * ((u - mu) / std) ** 2 - log_std - 0.5 * math.log(2 * math.pi)).sum(-1)
        log_prob = log_prob - tanh_log_det_jacobian(u) - torch.log(self.act_scale).sum()
        action = torch.tanh(u) * self.act_scale + self.act_bias
        return action, log_prob, torch.tanh(mu) * self.act_scale + self.act_bias

    @torch.no_grad()
    def act_deterministic(self, obs: torch.Tensor) -> torch.Tensor:
        mu, _ = self(obs)
        return torch.tanh(mu) * self.act_scale + self.act_bias


class TwinQ(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 256):
        super().__init__()
        self.q1 = mlp(obs_dim + act_dim, 1, hidden)
        self.q2 = mlp(obs_dim + act_dim, 1, hidden)

    def forward(self, obs: torch.Tensor, act: torch.Tensor):
        x = torch.cat([obs, act], dim=-1)
        return self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)
