"""
Soft Actor-Critic update (Haarnoja et al., 2018b).

Critic target (clipped double-Q, soft value of s'):
    a' ~ pi(.|s'),   y = r + gamma * (1 - terminated) * ( min_j Qbar_j(s', a') - alpha * log pi(a'|s') )
    L_Q = mean_j  E[(Q_j(s, a) - y)^2]
Actor (reparameterised):
    L_pi = E[ alpha * log pi(a~|s) - min_j Q_j(s, a~) ]
Temperature (dual gradient descent toward a target entropy H* = -|A|):
    L_alpha = E[ -log_alpha * (log pi(a~|s) + H*) ]
Targets:  Qbar <- tau * Q + (1 - tau) * Qbar    after every update.
"""
import copy

import torch
import torch.nn.functional as F

from sac.config import SACConfig
from sac.networks import Actor, TwinQ


@torch.no_grad()
def polyak_update(net: torch.nn.Module, target: torch.nn.Module, tau: float) -> None:
    for p, tp in zip(net.parameters(), target.parameters()):
        tp.mul_(1.0 - tau).add_(p, alpha=tau)


class SACAgent:
    def __init__(self, obs_dim: int, act_dim: int, cfg: SACConfig, device="cpu", act_low=-1.0, act_high=1.0):
        self.cfg, self.device = cfg, torch.device(device)
        self.actor = Actor(obs_dim, act_dim, cfg.hidden_size, act_low, act_high).to(self.device)
        self.critic = TwinQ(obs_dim, act_dim, cfg.hidden_size).to(self.device)
        self.critic_target = copy.deepcopy(self.critic).requires_grad_(False)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.learning_rate)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=cfg.learning_rate)
        self.target_entropy = -cfg.target_entropy_scale * act_dim
        self.log_alpha = torch.tensor(float(torch.log(torch.tensor(cfg.alpha))), device=self.device,
                                      requires_grad=cfg.autotune)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=cfg.learning_rate) if cfg.autotune else None

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp().detach()

    @torch.no_grad()
    def act(self, obs, deterministic: bool = False):
        o = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        a = self.actor.act_deterministic(o) if deterministic else self.actor.sample(o)[0]
        return a.squeeze(0).cpu().numpy()

    def update(self, b: dict) -> dict:
        cfg, alpha = self.cfg, self.alpha

        # ---- Critic ----
        with torch.no_grad():
            next_a, next_logp, _ = self.actor.sample(b["next_obs"])
            tq1, tq2 = self.critic_target(b["next_obs"], next_a)
            soft_v = torch.min(tq1, tq2) - alpha * next_logp
            y = b["rewards"] + cfg.gamma * (1.0 - b["terminated"]) * soft_v
        q1, q2 = self.critic(b["obs"], b["actions"])
        critic_loss = F.mse_loss(q1, y) + F.mse_loss(q2, y)
        self.critic_opt.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_opt.step()

        # ---- Actor (critic frozen so its gradients are not accumulated) ----
        self.critic.requires_grad_(False)
        a, logp, _ = self.actor.sample(b["obs"])
        qa1, qa2 = self.critic(b["obs"], a)
        actor_loss = (alpha * logp - torch.min(qa1, qa2)).mean()
        self.actor_opt.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_opt.step()
        self.critic.requires_grad_(True)

        # ---- Temperature ----
        alpha_loss = torch.zeros((), device=self.device)
        if cfg.autotune:
            alpha_loss = -(self.log_alpha * (logp.detach() + self.target_entropy)).mean()
            self.alpha_opt.zero_grad(set_to_none=True)
            alpha_loss.backward()
            self.alpha_opt.step()

        # ---- Target networks ----
        polyak_update(self.critic, self.critic_target, cfg.tau)

        return {"critic_loss": critic_loss.detach(), "actor_loss": actor_loss.detach(),
                "alpha_loss": alpha_loss.detach(), "alpha": alpha, "entropy": -logp.detach().mean(),
                "q_mean": torch.min(q1, q2).detach().mean()}

    # ---- checkpointing ----
    def state_dict(self) -> dict:
        return {"actor": self.actor.state_dict(), "critic": self.critic.state_dict(),
                "critic_target": self.critic_target.state_dict(), "actor_opt": self.actor_opt.state_dict(),
                "critic_opt": self.critic_opt.state_dict(), "log_alpha": self.log_alpha.detach().cpu(),
                "alpha_opt": self.alpha_opt.state_dict() if self.alpha_opt else None}

    def load_state_dict(self, d: dict) -> None:
        self.actor.load_state_dict(d["actor"])
        self.critic.load_state_dict(d["critic"])
        self.critic_target.load_state_dict(d["critic_target"])
        self.actor_opt.load_state_dict(d["actor_opt"])
        self.critic_opt.load_state_dict(d["critic_opt"])
        with torch.no_grad():
            self.log_alpha.copy_(d["log_alpha"].to(self.device))
        if self.alpha_opt and d["alpha_opt"]:
            self.alpha_opt.load_state_dict(d["alpha_opt"])
