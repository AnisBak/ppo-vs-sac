"""
Actor-critic neural networks.

Actor  (policy):  s -> MLP(64, tanh, 64, tanh) -> mu(s);  a ~ N(mu(s), diag(sigma^2))
                  log(sigma) is a learnable, state-independent parameter vector.
Critic (value):   s -> MLP(64, tanh, 64, tanh) -> V(s)   (scalar)

The actor and critic do NOT share layers; separate networks avoid the
value loss interfering with policy features, which works well on MuJoCo.
"""
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal


def layer_init(layer: nn.Linear, std: float = np.sqrt(2), bias_const: float = 0.0) -> nn.Linear:
    """Orthogonal weight init (Saxe et al., 2013) with constant bias."""
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 64):
        super().__init__()
        # Critic: final layer gain 1.0
        self.critic = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden)), nn.Tanh(),
            layer_init(nn.Linear(hidden, hidden)), nn.Tanh(),
            layer_init(nn.Linear(hidden, 1), std=1.0),
        )
        # Actor mean: small final-layer gain (0.01) so initial actions are near zero
        # and the initial policy is close to uniform exploration around 0.
        self.actor_mean = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden)), nn.Tanh(),
            layer_init(nn.Linear(hidden, hidden)), nn.Tanh(),
            layer_init(nn.Linear(hidden, act_dim), std=0.01),
        )
        # State-independent log standard deviation (initial sigma = 1)
        self.actor_logstd = nn.Parameter(torch.zeros(1, act_dim))

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs).squeeze(-1)

    def get_dist(self, obs: torch.Tensor) -> Normal:
        mean = self.actor_mean(obs)
        std = self.actor_logstd.expand_as(mean).exp()
        return Normal(mean, std)

    def get_action_and_value(self, obs: torch.Tensor, action: torch.Tensor | None = None):
        """Sample (or evaluate) an action.

        Returns: action, log pi(a|s) summed over action dims, entropy, V(s)
        """
        dist = self.get_dist(obs)
        if action is None:
            action = dist.sample()
        logprob = dist.log_prob(action).sum(-1)   # independent dims -> sum log-probs
        entropy = dist.entropy().sum(-1)
        return action, logprob, entropy, self.get_value(obs)

    @torch.no_grad()
    def act_deterministic(self, obs: torch.Tensor) -> torch.Tensor:
        """Mean action, used for evaluation."""
        return self.actor_mean(obs)
