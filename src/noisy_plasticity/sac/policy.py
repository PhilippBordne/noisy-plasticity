"""Owns the actor and critic train states and the jitted action sampling. Rebuilding the
training states is how the periodic-reset baseline reinitializes the networks.

Following the implementation of sbx (MIT): https://github.com/araffin/sbx
"""

from typing import Any
from functools import partial

import jax.numpy as jnp
import jax
from flax.training.train_state import TrainState
from noisy_plasticity.sac.function_approximators import Actor, VectorCritic
import optax
from gymnasium import spaces

from noisy_plasticity.sac.utils import QTrainState


class SACPolicy:
    def __init__(
        self,
        observation_space: spaces.Space,
        action_space: spaces.Box,
        rng: jax.Array,
        actor_class=Actor,
        critic_class=VectorCritic,
        actor_arch_kwargs=None,
        critic_arch_kwargs=None,
    ):
        self.observation_space = observation_space
        self.action_space = action_space
        self.rng = rng
        self.actor_class = actor_class
        self.critic_class = critic_class
        actor_arch_kwargs = actor_arch_kwargs or {}
        critic_arch_kwargs = critic_arch_kwargs or {}
        self.actor = actor_class(n_actions=action_space.shape[0], **actor_arch_kwargs)
        self.critic = critic_class(n_critics=2, **critic_arch_kwargs)
        self.actor_state: TrainState
        self.critic_state: QTrainState

    def build_training_states(self, lr_actor: float, lr_critic: float, preserve_target: bool = False):

        self.rng, key_actor_init = jax.random.split(self.rng)
        self.actor_state = TrainState.create(
            apply_fn=self.actor.apply,
            params=self.actor.init(key_actor_init, x=self.observation_space.sample()),
            tx=optax.adam(learning_rate=jnp.float32(lr_actor)),
        )
        self.rng, key_critic_init = jax.random.split(self.rng)

        critic_params = self.critic.init(
            key_critic_init,
            jnp.concatenate([self.observation_space.sample(), self.action_space.sample()]),
        )

        if preserve_target and hasattr(self, "critic_state"):
            target_params = self.critic_state.params
        else:
            target_params = critic_params

        self.critic_state = QTrainState.create(
            apply_fn=self.critic.apply,
            params=critic_params,
            target_params=target_params,
            tx=optax.adam(learning_rate=jnp.float32(lr_critic)),
        )

    def sample_action(self, obs: jnp.ndarray, deterministic: bool = False):
        """Utility function for jit compiled forward pass of actor using the policy state.
        Returns the action and log probability of the action."""
        self.rng, action_key = jax.random.split(self.rng)
        action, log_prob = self._actor_forward(
            key=action_key,
            actor_state=self.actor_state,
            obs=obs,
            deterministic=deterministic,
        )
        return action, log_prob

    @staticmethod
    @partial(jax.jit, static_argnames=["deterministic"])
    def _actor_forward(
        key: jax.Array,
        actor_state: TrainState,
        obs: jnp.ndarray,
        deterministic: bool = False,
    ):
        dist, greedy = actor_state.apply_fn(actor_state.params, x=obs)
        if deterministic:
            return greedy, dist.log_prob(greedy)
        else:
            return dist.sample_and_log_prob(seed=key)

    def update_actor_state(self, new_state: TrainState):
        self.actor_state = new_state

    def update_critic_state(self, new_state: Any):
        self.critic_state = new_state
