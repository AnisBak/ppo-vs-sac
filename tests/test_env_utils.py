import os

import numpy as np
import pytest

from common.env_utils import ObsNormalizer, RewardScaler, find_wrapper, make_env
from common.logger import Timer, truncate_csv_after
from common.seeding import ENVS


@pytest.mark.parametrize("env_id", ENVS)
def test_env_dims(env_id):
    env = make_env(env_id, normalize_obs=False, scale_reward=False)
    expected = {"HalfCheetah-v5": (17, 6), "Hopper-v5": (11, 3), "Walker2d-v5": (17, 6)}[env_id]
    assert (env.observation_space.shape[0], env.action_space.shape[0]) == expected
    env.close()


def test_sac_env_has_no_normalisers():
    env = make_env("Hopper-v5", normalize_obs=False, scale_reward=False)
    with pytest.raises(ValueError):
        find_wrapper(env, ObsNormalizer)
    with pytest.raises(ValueError):
        find_wrapper(env, RewardScaler)


def test_eval_env_freezes_obs_stats():
    env = make_env("Hopper-v5", training=False)
    norm = find_wrapper(env, ObsNormalizer)
    with pytest.raises(ValueError):
        find_wrapper(env, RewardScaler)   # evaluation uses raw rewards
    count = norm.rms.count
    env.reset(seed=0)
    for _ in range(20):
        env.step(env.action_space.sample())
    assert norm.rms.count == count


def test_truncation_is_not_termination():
    """HalfCheetah never terminates; it is truncated at 1000 steps."""
    env = make_env("HalfCheetah-v5", normalize_obs=False, scale_reward=False)
    env.reset(seed=0)
    for t in range(1000):
        _, _, term, trunc, _ = env.step(env.action_space.sample())
        assert not term
    assert trunc
    env.close()


def test_truncate_csv_after(tmp_path):
    p = tmp_path / "x.csv"
    p.write_text("global_step,v\n0,a\n10000,b\n20000,c\n30000,d\n")
    truncate_csv_after(str(p), 20000)
    assert p.read_text().splitlines() == ["global_step,v", "0,a", "10000,b", "20000,c"]


def test_timer_excludes_paused_time():
    t = Timer()
    t.pause()
    frozen = t.train
    import time
    time.sleep(0.05)
    assert abs(t.train - frozen) < 1e-6        # does not advance while paused
    t.resume()
    assert t.wall - t.train >= 0.045


def test_sac_env_keeps_finite_action_bounds():
    """Regression: gymnasium's ClipAction reports an infinite action box, which broke SAC's tanh scaling."""
    env = make_env("Hopper-v5", normalize_obs=False, scale_reward=False, clip_action=False)
    assert np.all(env.action_space.low == -1) and np.all(env.action_space.high == 1)
    a = env.action_space.sample()
    assert np.all(np.abs(a) <= 1)
    env.close()
