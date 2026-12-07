import random

import numpy as np
import torch

ENVS = ["HalfCheetah-v5", "Hopper-v5", "Walker2d-v5"]
# Success thresholds from the Part 1 experimental design.
THRESHOLDS = {"HalfCheetah-v5": 3000.0, "Hopper-v5": 2500.0, "Walker2d-v5": 2500.0}
EVAL_EVERY = 10_000
DEMO_CKPTS = (100_000, 300_000, 1_000_000)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def rng_state() -> dict:
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def set_rng_state(s: dict) -> None:
    random.setstate(s["python"])
    np.random.set_state(s["numpy"])
    torch.set_rng_state(s["torch"])
    if s.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s["cuda"])


def ckpt_name(step: int) -> str:
    return "ckpt_1M.pt" if step == 1_000_000 else f"ckpt_{step // 1000}k.pt"
