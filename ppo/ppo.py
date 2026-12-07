"""
PPO update step (clipped surrogate objective).

For each minibatch we compute the probability ratio

    r_t(theta) = pi_theta(a_t|s_t) / pi_theta_old(a_t|s_t) = exp(logp_new - logp_old)

and maximise the clipped surrogate objective

    L^CLIP = E[ min( r_t * A_t,  clip(r_t, 1-eps, 1+eps) * A_t ) ]

The min/clip removes any incentive to move r_t outside [1-eps, 1+eps], which
bounds how far the policy can change in one update and makes it safe to reuse
each rollout for several epochs. The full loss minimised is

    loss = -L^CLIP + c_v * L^VF - c_e * H[pi]
"""
import numpy as np
import torch
import torch.nn as nn

from ppo.config import PPOConfig
from ppo.networks import ActorCritic


class PPOAgent:
    def __init__(self, model: ActorCritic, cfg: PPOConfig):
        self.model = model
        self.cfg = cfg
        self.optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate, eps=cfg.adam_eps)

    def set_lr(self, frac_remaining: float) -> float:
        lr = self.cfg.learning_rate * frac_remaining if self.cfg.anneal_lr else self.cfg.learning_rate
        for g in self.optimizer.param_groups:
            g["lr"] = lr
        return lr

    def update(self, batch: dict) -> dict:
        cfg = self.cfg
        n = batch["obs"].shape[0]
        idx = np.arange(n)
        stats = {k: [] for k in ["policy_loss", "value_loss", "entropy", "approx_kl", "clip_frac"]}

        for epoch in range(cfg.update_epochs):
            np.random.shuffle(idx)                       # new random minibatches each epoch
            for start in range(0, n, cfg.minibatch_size):
                mb = idx[start:start + cfg.minibatch_size]

                _, new_logp, entropy, new_value = self.model.get_action_and_value(
                    batch["obs"][mb], batch["actions"][mb])
                log_ratio = new_logp - batch["logprobs"][mb]
                ratio = log_ratio.exp()

                with torch.no_grad():
                    # Low-variance KL estimator (Schulman, 2020): E[(r-1) - log r]
                    approx_kl = ((ratio - 1) - log_ratio).mean().item()
                    clip_frac = ((ratio - 1.0).abs() > cfg.clip_coef).float().mean().item()

                adv = batch["advantages"][mb]
                if cfg.norm_adv:                         # advantage normalisation
                    adv = (adv - adv.mean()) / (adv.std() + 1e-8)

                # ---- Clipped surrogate policy loss ----
                pg_loss1 = -adv * ratio
                pg_loss2 = -adv * torch.clamp(ratio, 1 - cfg.clip_coef, 1 + cfg.clip_coef)
                policy_loss = torch.max(pg_loss1, pg_loss2).mean()

                # ---- Value loss (optionally clipped around old predictions) ----
                ret = batch["returns"][mb]
                if cfg.clip_vloss:
                    v_clipped = batch["values"][mb] + torch.clamp(
                        new_value - batch["values"][mb], -cfg.clip_coef, cfg.clip_coef)
                    value_loss = 0.5 * torch.max((new_value - ret) ** 2, (v_clipped - ret) ** 2).mean()
                else:
                    value_loss = 0.5 * ((new_value - ret) ** 2).mean()

                entropy_mean = entropy.mean()
                loss = policy_loss + cfg.vf_coef * value_loss - cfg.ent_coef * entropy_mean

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), cfg.max_grad_norm)
                self.optimizer.step()

                stats["policy_loss"].append(policy_loss.item())
                stats["value_loss"].append(value_loss.item())
                stats["entropy"].append(entropy_mean.item())
                stats["approx_kl"].append(approx_kl)
                stats["clip_frac"].append(clip_frac)

            if cfg.target_kl is not None and np.mean(stats["approx_kl"][-(n // cfg.minibatch_size):]) > cfg.target_kl:
                break

        out = {k: float(np.mean(v)) for k, v in stats.items()}
        # Explained variance of the value function on this rollout (1 = perfect, <=0 = useless)
        y_pred, y_true = batch["values"].numpy(), batch["returns"].numpy()
        var_y = np.var(y_true)
        out["explained_var"] = float("nan") if var_y == 0 else float(1 - np.var(y_true - y_pred) / var_y)
        return out
