"""Config for the actor/critic network architecture. The paper uses a 2x256 MLP throughout."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    SACArchitectureType = Literal["mlp"]
else:
    SACArchitectureType = str


@dataclass
class ArchitectureConfig:
    type: SACArchitectureType = "mlp"
    width: int = 256
    depth: int = 2
