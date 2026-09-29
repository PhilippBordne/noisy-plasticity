"""Top-level Hydra structured config for the SAC experiment, registered with the
ConfigStore as "primacy_bias_config"."""

from dataclasses import dataclass, field

from exputils.config.template import FullConfig
from hydra.core.config_store import ConfigStore

from noisy_plasticity.configuration.learn import SACLearningConfig
from noisy_plasticity.configuration.task import PrimacyBiasTaskConfig


@dataclass
class SACConfig(FullConfig):
    """Configuration for the SAC experiment."""

    task: PrimacyBiasTaskConfig = field(default_factory=PrimacyBiasTaskConfig)
    learn: SACLearningConfig = field(default_factory=SACLearningConfig)

    num_workers: int = 1  # not wired up: nothing reads it
    detailed_stats: bool = False
    store_actor_ckpts: bool = False  # not wired up: nothing reads it

    # without an explicit project, wandb derives one from the (hydra) run dir, whose ':' it rejects
    wandb_project: str | None = "noisy_plasticity"

    _identity_exclude = FullConfig._identity_exclude | {"num_workers", "wandb_project"}


cs = ConfigStore.instance()
cs.store(name="primacy_bias_config", node=SACConfig)
