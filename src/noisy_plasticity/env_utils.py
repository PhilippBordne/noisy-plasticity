"""Environment construction: the gymnasium/dm_control env factory plus the wrappers that
inject the observation and action noise this project studies."""

from typing import Any

import gymnasium as gym
import numpy as np
import shimmy  # registers the dm_control/* envs used in the paper


class Float32Wrapper(gym.ObservationWrapper):
    def __init__(self, env: gym.Env):
        super().__init__(env)
        # Update observation space dtype
        # if isinstance(self.observation_space, gym.spaces.Box):
        self.observation_space.dtype = np.dtype(np.float32)

    def observation(self, observation: Any) -> np.ndarray:
        return np.asarray(observation, dtype=np.float32)


class MujocoNoiseWrapper(gym.Wrapper):
    def __init__(self, env: gym.Env, observation_noise: float = 0.0, reward_noise: float = 0.0, action_noise: float = 0.0, seed: int = 0):
        super().__init__(env)
        self.observation_noise = observation_noise
        self.reward_noise = reward_noise
        self.action_noise = action_noise
        self.noise_rng = np.random.default_rng(seed)

    def step(self, action) -> tuple:
        """Add noise to observations, rewards and actions.
        Returns:
        --------
        obs: np.ndarray
        reward: float
        terminated: bool
        truncated: bool
        info: dict
        """
        if self.action_noise > 0.0:
            action = action + self.noise_rng.normal(0, self.action_noise, size=action.shape)
            action = np.clip(action, self.env.action_space.low, self.env.action_space.high)  # type: ignore
        obs, reward, terminated, truncated, info = self.env.step(action)
        if self.observation_noise > 0.0:
            obs = obs + self.noise_rng.normal(0, self.observation_noise, size=obs.shape)
        if self.reward_noise > 0.0:
            reward = reward + self.noise_rng.normal(0, self.reward_noise)  # type: ignore
        return obs, reward, terminated, truncated, info


def make_env(
    env_id: str, seed: int, obs_noise: float = 0.0, rew_noise: float = 0.0, action_noise: float = 0.0, capture_video: bool = False
) -> MujocoNoiseWrapper:

    # disable env checker to avoid unnecessary warnings, does not recognize observation space transformation wrapper
    if capture_video:
        env = gym.make(env_id, render_mode="rgb_array", disable_env_checker=True)
        # env = gym.wrappers.RecordVideo(env, f"videos/{run_name}")
    else:
        env = gym.make(env_id, disable_env_checker=True)

    env = gym.wrappers.FlattenObservation(env)
    env = gym.wrappers.RecordEpisodeStatistics(env)
    env = Float32Wrapper(env)
    env = MujocoNoiseWrapper(env, obs_noise, rew_noise, action_noise, seed=seed)

    env.reset(seed=seed)
    env.action_space.seed(seed)
    env.observation_space.seed(seed)

    return env
