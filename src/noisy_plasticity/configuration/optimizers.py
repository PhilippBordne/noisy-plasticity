"""Config for the optimizer. __post_init__ nulls the hyperparameters the chosen optimizer
does not use, so they do not end up in the run identity."""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    OptimizerType = Literal["adam", "sgd"]
else:
    OptimizerType = str


@dataclass
class OptimizerConfig:
    type: OptimizerType = "adam"
    beta1: float | None = field(default=0.9)
    beta2: float | None = field(default=0.999)
    momentum: float | None = field(default=0.9)

    def __post_init__(self):
        if self.type == "adam":
            self.momentum = None
        elif self.type == "sgd":
            self.beta1 = None
            self.beta2 = None
