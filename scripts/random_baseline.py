"""Random-policy lower baseline: 10 episodes per environment -> results/random_baseline.json."""
import json
import os

import numpy as np

from common.evaluation import random_policy_returns
from common.seeding import ENVS


def main():
    out = {}
    for env_id in ENVS:
        r = random_policy_returns(env_id, n=10)
        out[env_id] = {"mean": float(np.mean(r)), "std": float(np.std(r)), "returns": r}
        print(f"{env_id:16s} random return {out[env_id]['mean']:8.1f} +- {out[env_id]['std']:.1f}")
    os.makedirs("results", exist_ok=True)
    with open("results/random_baseline.json", "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
