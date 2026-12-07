"""
Environment construction and preprocessing.

Preprocessing pipeline (applied in this order):
  1. RecordEpisodeStatistics - logs the *raw* (un-normalised) episode return/length.
  2. ClipAction              - Gaussian samples are unbounded; clip to the valid [-1, 1] box.
  3. ObsNormalizer           - running mean/std normalisation of observations, then clipping.
  4. RewardScaler            - divides rewards by the running std of the discounted return,
                               then clips. This keeps value targets at a sensible scale.

Observation normalisation statistics are saved with the model so evaluation
uses exactly the same input transformation as training.
"""
import numpy as np
import gymnasium as gym


class RunningMeanStd:
    """Tracks mean and variance of a stream of data (parallel Welford algorithm)."""

    def __init__(self, shape=(), epsilon: float = 1e-4):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = epsilon

    def update(self, x: np.ndarray) -> None:
        x = np.asarray(x, dtype=np.float64).reshape(-1, *self.mean.shape)
        batch_mean, batch_var, batch_count = x.mean(0), x.var(0), x.shape[0]
        delta = batch_mean - self.mean
        tot = self.count + batch_count
        new_mean = self.mean + delta * batch_count / tot
        m2 = self.var * self.count + batch_var * batch_count + delta**2 * self.count * batch_count / tot
        self.mean, self.var, self.count = new_mean, m2 / tot, tot

    def state_dict(self) -> dict:
        return {"mean": self.mean, "var": self.var, "count": self.count}

    def load_state_dict(self, d: dict) -> None:
        self.mean, self.var, self.count = np.array(d["mean"]), np.array(d["var"]), float(d["count"])


class ObsNormalizer(gym.ObservationWrapper):
    """Normalise observations to ~zero mean / unit variance using running statistics."""

    def __init__(self, env, clip: float = 10.0, epsilon: float = 1e-8):
        super().__init__(env)
        self.rms = RunningMeanStd(shape=env.observation_space.shape)
        self.clip, self.epsilon = clip, epsilon
        self.training = True  # set False at evaluation time to freeze statistics
        self.observation_space = gym.spaces.Box(-clip, clip, env.observation_space.shape, np.float32)

    def observation(self, obs):
        if self.training:
            self.rms.update(obs)
        norm = (obs - self.rms.mean) / np.sqrt(self.rms.var + self.epsilon)
        return np.clip(norm, -self.clip, self.clip).astype(np.float32)


class RewardScaler(gym.Wrapper):
    """Scale rewards by the running std of the discounted return (no mean subtraction)."""

    def __init__(self, env, gamma: float = 0.99, clip: float = 10.0, epsilon: float = 1e-8):
        super().__init__(env)
        self.rms = RunningMeanStd(shape=())
        self.ret = 0.0
        self.gamma, self.clip, self.epsilon = gamma, clip, epsilon

    def reset(self, **kwargs):
        self.ret = 0.0
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.ret = self.ret * self.gamma + reward
        self.rms.update(np.array([self.ret]))
        if terminated or truncated:
            self.ret = 0.0
        scaled = np.clip(reward / np.sqrt(self.rms.var + self.epsilon), -self.clip, self.clip)
        return obs, float(scaled), terminated, truncated, info


def make_env(env_id: str, gamma: float = 0.99, seed: int = 0, obs_clip: float = 10.0,
             reward_clip: float = 10.0, training: bool = True, render_mode=None,
             normalize_obs: bool = True, scale_reward: bool = True, clip_action: bool = True,
             **make_kwargs):
    """Build a preprocessed single environment.

    PPO uses ``normalize_obs=True, scale_reward=True`` (as in Week 6).
    SAC uses raw observations and rewards (``False, False``), its standard
    published configuration (Haarnoja et al., 2018b; Stable-Baselines3).

    ``clip_action``: PPO's Gaussian samples are unbounded, so PPO clips them. Note that
    gymnasium's ClipAction reports an *infinite* action space afterwards, so SAC (whose tanh
    policy is already bounded) and the uniform-random baseline use ``clip_action=False`` to
    keep the true [-1, 1] box.

    When ``training`` is False the reward scaler is omitted (we want raw returns
    at evaluation) and the observation normaliser, if any, is frozen.
    """
    env = gym.make(env_id, render_mode=render_mode, **make_kwargs)
    env = gym.wrappers.RecordEpisodeStatistics(env)
    if clip_action:
        env = gym.wrappers.ClipAction(env)
    if normalize_obs:
        env = ObsNormalizer(env, clip=obs_clip)
        env.training = training
    if training and scale_reward:
        env = RewardScaler(env, gamma=gamma, clip=reward_clip)
    env.action_space.seed(seed)
    env.observation_space.seed(seed)
    return env


def find_wrapper(env, cls):
    """Return the first wrapper of type ``cls`` in the wrapper stack."""
    while env is not None:
        if isinstance(env, cls):
            return env
        env = getattr(env, "env", None)
    raise ValueError(f"{cls.__name__} not found in wrapper stack")
