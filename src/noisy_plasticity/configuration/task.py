"""Config for the environment and the noise injected into it: observation,
reward and action noise."""

from dataclasses import dataclass


@dataclass
class PrimacyBiasTaskConfig:
    """Configuration for the Primacy Bias task."""

    env_id: str = "Ant-v5"
    learning_starts: int = 1000
    total_steps: int = int(1e6)
    observation_noise: float = 0.0
    reward_noise: float = 0.0
    action_noise: float = 0.0
