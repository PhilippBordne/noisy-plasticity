"""Config for the plasticity-preserving regularizers: weight-space (l2/so/wn) and
representation-space (layer norm). Consumed by SACAlgorithm."""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    LRDecayType = Literal["none", "linear"]
else:
    LRDecayType = str


if TYPE_CHECKING:
    WSpaceType = Literal["none", "l2", "so", "wn"]
else:
    WSpaceType = str

if TYPE_CHECKING:
    # "dropout" is accepted but never implemented; only "none" and "ln" reach the networks
    RSpaceType = Literal["none", "ln", "dropout"]
else:
    RSpaceType = str


@dataclass
class RepresentationSpaceMConfig:
    type: RSpaceType = "none"
    # not wired up: dropout was never implemented, so this rate is never read
    do_rate: float | None = field(default=0.1)

    def __post_init__(self):
        if self.type != "dropout":
            self.do_rate = None


@dataclass
class WeightSpaceMConfig:
    type: WSpaceType = "none"
    lambd: float | None = field(default=1e-4)
    # implemented (algorithm.py decays lambd over training); the paper sweep leaves it at "none"
    schedule: LRDecayType = "none"

    def __post_init__(self):
        if self.type in {"none", "wn"}:
            self.lambd = None
