"""Deterministic rollout evaluation, used by SACExperiment to log eval_episode_return."""

import gymnasium as gym
import numpy as np

from noisy_plasticity.sac.policy import SACPolicy


def run_eval(policy: SACPolicy, env: gym.Env, num_episodes: int) -> tuple[float, float]:
    episode_returns = []
    episode_lengths = []
    env.reset()

    for i in range(num_episodes):
        obs, _ = env.reset()
        done = False
        while not done:
            action, _ = policy.sample_action(obs=obs, deterministic=True)
            obs, _, termination, truncation, info = env.step(action)
            done = termination or truncation

            if done:
                episode_returns.append(info["episode"]["r"])
                episode_lengths.append(info["episode"]["l"])

    return np.mean(episode_returns).item(), np.mean(episode_lengths).item()
