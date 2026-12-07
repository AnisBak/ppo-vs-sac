"""
Hyperparameters for Soft Actor-Critic, following Haarnoja et al. (2018b) Table 1
(the values Stable-Baselines3 also uses for MuJoCo). No per-task tuning.
"""
from dataclasses import asdict, dataclass


@dataclass
class SACConfig:
    # ---- Environment ----
    env_id: str = "HalfCheetah-v5"
    seed: int = 1
    total_timesteps: int = 1_000_000

    # ---- Replay / updates ----
    buffer_size: int = 1_000_000
    batch_size: int = 256
    learning_starts: int = 5_000        # uniform-random actions before learning begins
    updates_per_step: int = 1

    # ---- Optimisation ----
    learning_rate: float = 3e-4         # actor, critics and temperature
    gamma: float = 0.99
    tau: float = 0.005                  # Polyak averaging coefficient for target critics

    # ---- Entropy temperature ----
    autotune: bool = True               # learn alpha toward the target entropy
    alpha: float = 0.2                  # initial alpha (autotune) or fixed alpha
    target_entropy_scale: float = 1.0   # target entropy = -scale * |A|

    # ---- Network ----
    hidden_size: int = 256

    # ---- Output ----
    results_dir: str = "results/sac"

    def to_dict(self) -> dict:
        return asdict(self)
