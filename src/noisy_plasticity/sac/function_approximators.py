"""SAC's function approximators: the tanh-squashed Gaussian actor and the critic, vmapped
into an ensemble of ``n_critics``. Both sow their input and hidden representation so the
plasticity metrics can be read off without a second forward pass.

Following the implementation of sbx (MIT): https://github.com/araffin/sbx
"""

import flax.linen as nn
from noisy_plasticity.sac.modules import MLPEncoder
import distrax
import jax.numpy as jnp
import jax

LOG_STD_MIN = -5
LOG_STD_MAX = 2


class Actor(nn.Module):
    n_actions: int
    depth: int = 2
    width: int = 256
    use_ln: bool = False
    scale_ln: bool = False

    def setup(self) -> None:
        self.enc = MLPEncoder(
            depth=self.depth,
            width=self.width,
            use_ln=self.use_ln,
            scale_ln=self.scale_ln,
            name="mlp_encoder",
        )

        self.out_mean = nn.Dense(self.n_actions, name="out_mean")
        self.out_logstd = nn.Dense(self.n_actions, name="out_logstd")

    def __call__(self, x: jnp.ndarray) -> tuple[distrax.Distribution, jnp.ndarray]:

        self.sow("intermediates", "input", x)

        x = self.enc(x)

        self.sow("intermediates", "representation", x)

        mean = self.out_mean(x)
        logstd = self.out_logstd(x)
        logstd = jnp.clip(logstd, LOG_STD_MIN, LOG_STD_MAX)

        dist = distrax.MultivariateNormalDiag(loc=mean, scale_diag=jnp.exp(logstd))
        bij = distrax.Block(distrax.Tanh(), 1)
        dist = distrax.Transformed(dist, bij)

        return dist, jnp.tanh(mean)


class Critic(nn.Module):
    depth: int = 2
    width: int = 256
    use_ln: bool = False
    scale_ln: bool = False

    def setup(self) -> None:
        self.enc = MLPEncoder(
            depth=self.depth,
            width=self.width,
            use_ln=self.use_ln,
            scale_ln=self.scale_ln,
            name="mlp_encoder",
        )

        self.out_value = nn.Dense(1, name="out_value")

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        self.sow("intermediates", "input", x)
        x = self.enc(x)
        self.sow("intermediates", "representation", x)

        return self.out_value(x)


class VectorCritic(nn.Module):
    n_critics: int
    depth: int = 2
    width: int = 256
    use_ln: bool = False
    scale_ln: bool = False

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        vmap_critic = nn.vmap(
            target=Critic,
            variable_axes={"params": 0, "intermediates": 0},
            split_rngs={"params": True},
            in_axes=None,  # type: ignore
            out_axes=0,
            axis_size=self.n_critics,
        )
        values = vmap_critic(
            depth=self.depth,
            width=self.width,
            use_ln=self.use_ln,
            scale_ln=self.scale_ln,
            name="vectorized_critic",
        )(x)
        return values
