"""Config for the SAC update rule: optimizer, architecture, and the plasticity-preserving
methods (weight-space / representation-space regularization, periodic resets)."""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

from noisy_plasticity.configuration.architectures import ArchitectureConfig
from noisy_plasticity.configuration.optimizers import OptimizerConfig
from noisy_plasticity.configuration.regularizers import (
    RepresentationSpaceMConfig,
    WeightSpaceMConfig,
)

if TYPE_CHECKING:
    ResetType = Literal["none", "full"]
else:
    ResetType = str


@dataclass
class SACLearningConfig:
    """Configuration for SAC learning algorithm with Primacy Bias task."""

    # Algorithm specific arguments
    """the replay memory buffer size"""
    buffer_size: int = int(1e6)
    """the discount factor gamma"""
    gamma: float = 0.99
    """target smoothing coefficient (default: 0.005)"""
    tau: float = 0.005
    """Entropy regularization coefficient."""
    alpha: float = 0.2
    lr: float = 3e-4
    bs: int = 256
    policy_lr: float = 3e-4
    """the learning rate of the Q network network optimizer"""
    # not wired up: the update loop updates actor, critic and target every step regardless
    policy_frequency: int = 1
    """the frequency of training policy (delayed)"""
    replay_ratio: int = 1
    """the ratio of replay updates to environment steps"""
    # not wired up, see policy_frequency
    target_network_frequency: int = 1  # Denis Yarats' implementation delays this by 2.
    """whether to use autotuning for entropy regularization"""
    autotune: bool = True

    optim: OptimizerConfig = field(default_factory=OptimizerConfig)
    arch: ArchitectureConfig = field(default_factory=ArchitectureConfig)

    # plasticity preserving methdods
    w_space: WeightSpaceMConfig = field(default_factory=WeightSpaceMConfig)
    r_space: RepresentationSpaceMConfig = field(default_factory=RepresentationSpaceMConfig)
    reset_type: ResetType = "none"
    reset_freq: int | None = None
