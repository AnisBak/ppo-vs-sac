"""
Hyperparameter configuration for PPO.

All tunable settings live in one dataclass so that experiments are reproducible
and the values reported in the lab report match exactly what was run.
Defaults follow the widely used MuJoCo settings from Schulman et al. (2017)
and the "37 implementation details of PPO" study (Huang et al., 2022).
"""
from dataclasses import dataclass, asdict


@dataclass
class PPOConfig:
    # ---- Environment ----
    env_id: str = "HalfCheetah-v5"      # MuJoCo continuous-control task
    seed: int = 1
    total_timesteps: int = 1_000_000    # environment steps used for training

    # ---- Rollout / batching ----
    num_steps: int = 2048               # steps collected per policy update (rollout length)
    minibatch_size: int = 64            # samples per gradient step
    update_epochs: int = 10             # passes over each rollout (K epochs)

    # ---- Optimisation ----
    learning_rate: float = 3e-4
    anneal_lr: bool = True              # linearly decay LR to 0 over training
    max_grad_norm: float = 0.5          # global gradient-norm clipping
    adam_eps: float = 1e-5

    # ---- Returns / advantages ----
    gamma: float = 0.99                 # discount factor
    gae_lambda: float = 0.95            # GAE bias-variance trade-off

    # ---- PPO loss ----
    clip_coef: float = 0.2              # epsilon in the clipped surrogate objective
    clip_vloss: bool = True             # also clip value-function updates
    ent_coef: float = 0.0               # entropy bonus weight
    vf_coef: float = 0.5                # value-loss weight
    norm_adv: bool = True               # normalise advantages per minibatch
    target_kl: float | None = None      # optional early stop of epochs if KL too large

    # ---- Network ----
    hidden_size: int = 64

    # ---- Normalisation wrappers ----
    obs_clip: float = 10.0
    reward_clip: float = 10.0

    # ---- Output ----
    results_dir: str = "results/ppo"

    @property
    def num_updates(self) -> int:
        return self.total_timesteps // self.num_steps

    def to_dict(self) -> dict:
        return asdict(self)
