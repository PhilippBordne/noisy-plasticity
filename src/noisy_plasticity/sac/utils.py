"""Small SAC building blocks: the critic train state carrying target params, the learnable
entropy coefficient, and the replay batch container.

Copied from sbx (MIT): https://github.com/araffin/sbx
"""

from typing import NamedTuple

import jax.numpy as jnp
from flax.core import FrozenDict
from flax.training.train_state import TrainState
from flax import linen as nn
import numpy as np


class QTrainState(TrainState):
    target_params: FrozenDict


# Copied from sbx: https://github.com/araffin/sbx
class EntropyCoef(nn.Module):
    ent_coef_init: float = 1.0

    @nn.compact
    def __call__(self) -> jnp.ndarray:
        # create a scalar array with the initial value of log(ent_coef_init)
        log_ent_coef = self.param("log_ent_coef", init_fn=lambda key: jnp.full((), jnp.log(self.ent_coef_init)))
        return jnp.exp(log_ent_coef)


class ReplayBufferSamplesNp(NamedTuple):
    observations: np.ndarray
    actions: np.ndarray
    next_observations: np.ndarray
    dones: np.ndarray
    rewards: np.ndarray
