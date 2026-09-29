"""The SAC update rule: jitted critic, actor and entropy-coefficient steps, plus the
weight-space regularization and network resets applied on top of them.

Following the implementation of sbx (MIT): https://github.com/araffin/sbx
"""

import logging
from collections.abc import Callable
from functools import partial
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.training.train_state import TrainState
from gymnasium import spaces
from stable_baselines3.common.buffers import ReplayBuffer  # the only thing this repo uses SB3 for

from noisy_plasticity.configuration.regularizers import WSpaceType
from noisy_plasticity.sac.function_approximators import VectorCritic
from noisy_plasticity.sac.policy import SACPolicy
from noisy_plasticity.sac.regularizers import l2_weight_decay, so_weight_decay, weight_normalize
from noisy_plasticity.sac.utils import EntropyCoef, QTrainState, ReplayBufferSamplesNp

logger = logging.getLogger(__name__)


class SACAlgorithm:
    def __init__(
        self,
        alpha_init_rng: jax.Array,
        policy: SACPolicy,
        action_space: spaces.Box,
        observation_space: spaces.Space,
        total_env_steps: int,
        buffer_size: int = 1_000_000,
        buffer_device: str = "cpu",
        alpha_init: float = 0.2,
        lr: float = 3e-4,
        weight_decay: float | None = None,
        wd_schedule: Literal["none", "linear"] = "none",
        reg_type: WSpaceType = "none",
    ):
        self.policy = policy
        self.action_space = action_space
        self.target_entropy = -jnp.float32(action_space.shape[0])
        self.alpha = EntropyCoef(ent_coef_init=jnp.float32(alpha_init))
        self.alpha_state = TrainState.create(
            apply_fn=self.alpha.apply,
            params=self.alpha.init(alpha_init_rng),
            tx=optax.adam(learning_rate=jnp.float32(lr)),
        )
        self._make_regularizer_fns(reg_type=reg_type, lr=lr)
        # Buffer
        self.buffer = ReplayBuffer(
            buffer_size=buffer_size,
            observation_space=observation_space,
            action_space=action_space,
            device=buffer_device,
            handle_timeout_termination=False,
        )

        if wd_schedule == "linear" and weight_decay is not None:
            self.weight_decay_schedule = lambda step: weight_decay * (1 - step / total_env_steps)
        else:
            self.weight_decay_schedule = lambda step: weight_decay if weight_decay is not None else 0.0

    def store_transition(self, obs, next_obs, action, reward, done, info=None):
        """Add a transition to the buffer."""
        if info is None:
            info = {}
        self.buffer.add(obs, next_obs, action, reward, np.array([done]), infos=[info])

    def _make_regularizer_fns(self, reg_type: WSpaceType, lr: float = 1e-3, exclude_regex: str = "out_"):
        self.critic_reg_fn = lambda params, weight_decay: params  # identity by default, i.e. no regularization
        self.actor_reg_fn = lambda params, weight_decay: params

        if reg_type == "so":
            vectorize = isinstance(self.policy.critic, VectorCritic)
            self.critic_reg_fn = partial(so_weight_decay, lr=lr, exclude_regex=exclude_regex, is_vectorized=vectorize)
            self.actor_reg_fn = partial(so_weight_decay, lr=lr, exclude_regex=exclude_regex, is_vectorized=False)
        elif reg_type == "l2":
            self.critic_reg_fn = partial(l2_weight_decay, lr=lr, exclude_regex=exclude_regex)
            self.actor_reg_fn = partial(l2_weight_decay, lr=lr, exclude_regex=exclude_regex)
        elif reg_type == "wn":
            vectorize = isinstance(self.policy.critic, VectorCritic)
            critic_wn = partial(weight_normalize, exclude_regex=exclude_regex, is_vectorized=vectorize)
            actor_wn = partial(weight_normalize, exclude_regex=exclude_regex, is_vectorized=False)
            # ignore weight_decay arg to keep a uniform (params, weight_decay) signature
            self.critic_reg_fn = lambda params, weight_decay: critic_wn(params=params)
            self.actor_reg_fn = lambda params, weight_decay: actor_wn(params=params)

    def sample_batch(self, batch_size) -> ReplayBufferSamplesNp:
        """Sample a batch and convert to JAX arrays."""
        batch = self.buffer.sample(batch_size)

        batch = ReplayBufferSamplesNp(
            observations=batch.observations.numpy(),
            actions=batch.actions.numpy(),
            rewards=batch.rewards.numpy(),
            next_observations=batch.next_observations.numpy(),
            dones=batch.dones.numpy(),
        )

        return batch

    @staticmethod
    @partial(jax.jit, static_argnames=["critic_reg_fn"])
    def update_critic(
        key: jax.Array,
        critic_state: QTrainState,
        actor_state: TrainState,
        alpha_state: TrainState,
        observations: jnp.ndarray,
        actions: jnp.ndarray,
        rewards: jnp.ndarray,
        next_observations: jnp.ndarray,
        dones: jnp.ndarray,
        gamma: float,
        critic_reg_fn: Callable[[dict], dict],
        weight_decay: float = 1.0,
    ) -> tuple[QTrainState, dict[str, Any]]:

        def critic_loss_fn(critic_params: jnp.ndarray) -> jnp.ndarray:
            logger.debug("Compiling critic_loss_fn...")  # fires once per trace
            q_values = critic_state.apply_fn(
                variables=critic_params,
                x=jnp.concatenate([observations, actions], axis=-1),
            )

            next_dist, _ = actor_state.apply_fn(
                variables=actor_state.params,
                x=next_observations,
            )
            next_actions, next_log_probs = next_dist.sample_and_log_prob(seed=key)
            next_log_probs = next_log_probs[..., None]  # (batch,) -> (batch, 1) for broadcasting with q_values
            next_q_values = critic_state.apply_fn(
                variables=critic_state.target_params,
                x=jnp.concatenate([next_observations, next_actions], axis=-1),
            ).min(axis=0)  # min over critics
            alpha = alpha_state.apply_fn(variables=alpha_state.params)
            target_q_values = rewards + gamma * (1.0 - dones) * (next_q_values - alpha * next_log_probs)
            loss = ((q_values - target_q_values) ** 2).mean()
            return loss

        grad_fn = jax.value_and_grad(critic_loss_fn, argnums=0)
        loss, grads = grad_fn(critic_state.params)
        new_critic_state = critic_state.apply_gradients(grads=grads)
        new_critic_state = new_critic_state.replace(params=critic_reg_fn(params=new_critic_state.params, weight_decay=weight_decay))  # type: ignore

        info = {
            "loss": loss,
            "grad": grads,
        }

        return new_critic_state, info

    @staticmethod
    @jax.jit
    def soft_update_critic_target(critic_state: QTrainState, tau: float) -> QTrainState:
        logger.debug("Compiling soft_update_critic_target...")  # fires once per trace
        new_target_params = optax.incremental_update(critic_state.params, critic_state.target_params, step_size=tau)
        return critic_state.replace(target_params=new_target_params)

    @classmethod
    @partial(jax.jit, static_argnames=["cls", "actor_reg_fn"])
    def update_actor_and_alpha(
        cls,
        key: jax.Array,
        actor_state: TrainState,
        alpha_state: TrainState,
        critic_state: QTrainState,
        observations: jnp.ndarray,
        target_entropy: float,
        actor_reg_fn: Callable[[dict], dict],
        weight_decay: float = 1.0,
    ) -> tuple[TrainState, TrainState, dict[str, jnp.ndarray]]:
        """Updates actor and alpha parameters by gradient descent on the SAC actor and alpha loss functions."""
        new_actor_state, entropy, actor_info = cls.update_actor(
            action_noise_rng=key,
            actor_state=actor_state,
            alpha_state=alpha_state,
            critic_state=critic_state,
            observations=observations,
            actor_reg_fn=actor_reg_fn,
            weight_decay=weight_decay,
        )

        new_alpha_state = cls.update_alpha(
            alpha_state=alpha_state,
            entropy=entropy,
            target_entropy=target_entropy,
        )

        metrics = {
            **actor_info,
            "entropy": entropy,
        }

        return new_actor_state, new_alpha_state, metrics

    @staticmethod
    @partial(jax.jit, static_argnames=["actor_reg_fn"])
    def update_actor(
        action_noise_rng: jax.Array,
        actor_state: TrainState,
        alpha_state: TrainState,
        critic_state: QTrainState,
        observations: jnp.ndarray,
        actor_reg_fn: Callable[[dict], dict],
        weight_decay: float = 1.0,
    ) -> tuple[TrainState, float, dict[str, Any]]:
        """
        Updates actor parameters by gradient descent on the SAC actor loss function.
        Returns:
            new_actor_state, empirical_entropy, max_q_value
        """

        ############ ACTOR LOSS FCT AND UPDATE ############
        def actor_loss_fn(pi_params: jnp.ndarray) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
            dist, _ = actor_state.apply_fn(
                variables=pi_params,
                x=observations,
            )
            action, log_prob = dist.sample_and_log_prob(seed=action_noise_rng)
            log_prob = log_prob[..., None]  # (batch,) -> (batch, 1) for broadcasting with q_values
            action_vals = critic_state.apply_fn(
                variables=critic_state.params,
                x=jnp.concatenate([observations, action], axis=-1),
            ).min(axis=0)  # min over critics
            alpha = alpha_state.apply_fn(variables=alpha_state.params)
            loss = (alpha * log_prob - action_vals).mean()
            return loss, (-log_prob.mean(), action_vals.max())

        grad_fn = jax.value_and_grad(actor_loss_fn, argnums=0, has_aux=True)
        (loss, (entropy, q_max)), grads = grad_fn(actor_state.params)

        new_actor_state = actor_state.apply_gradients(grads=grads)
        info = {
            "loss": loss,
            "grad": grads,
            "q_max": q_max,
        }
        new_actor_state = new_actor_state.replace(params=actor_reg_fn(new_actor_state.params, weight_decay=weight_decay))  # type: ignore
        return new_actor_state, entropy, info

    @staticmethod
    @jax.jit
    def update_alpha(
        alpha_state: TrainState,
        entropy: jnp.ndarray,
        target_entropy: float,
    ) -> TrainState:

        ############ ALPHA LOSS FCT AND UPDATE ############
        def alpha_loss_fn(alpha_params: jnp.ndarray) -> jnp.ndarray:
            loss = alpha_state.apply_fn(variables=alpha_params) * (entropy - target_entropy).mean()  # positive, because jax ADDS gradient
            return loss

        grad_fn = jax.grad(alpha_loss_fn, argnums=0)
        grads = grad_fn(alpha_state.params)
        new_alpha_state = alpha_state.apply_gradients(grads=grads)

        return new_alpha_state

    @classmethod
    @partial(jax.jit, static_argnames=["cls", "n_updates", "critic_reg_fn", "actor_reg_fn"])
    def perform_n_updates(
        cls,
        key: jax.Array,
        n_updates: int,
        tau: float,
        gamma: float,
        target_entropy: float,
        data: ReplayBufferSamplesNp,
        critic_state: QTrainState,
        actor_state: TrainState,
        alpha_state: TrainState,
        critic_reg_fn: Callable[[dict], dict],  # need to distinguish as critic may be vectorized
        actor_reg_fn: Callable[[dict], dict],
        weight_decay: float = 1.0,
    ) -> tuple[QTrainState, TrainState, TrainState, dict[str, jnp.ndarray]]:
        batch_size = data.observations.shape[0] // n_updates
        carry_state = {
            "critic_state": critic_state,
            "actor_state": actor_state,
            "alpha_state": alpha_state,
            "key": key,
        }

        def update_step(carry_state, i):
            obs = jax.lax.dynamic_slice_in_dim(data.observations, i * batch_size, batch_size)
            actions = jax.lax.dynamic_slice_in_dim(data.actions, i * batch_size, batch_size)
            next_obs = jax.lax.dynamic_slice_in_dim(data.next_observations, i * batch_size, batch_size)
            rewards = jax.lax.dynamic_slice_in_dim(data.rewards, i * batch_size, batch_size)
            dones = jax.lax.dynamic_slice_in_dim(data.dones, i * batch_size, batch_size)

            key, subkey = jax.random.split(carry_state["key"])
            new_critic_state, critic_info = cls.update_critic(
                key=subkey,
                critic_state=carry_state["critic_state"],
                actor_state=carry_state["actor_state"],
                alpha_state=carry_state["alpha_state"],
                observations=obs,
                actions=actions,
                rewards=rewards,
                next_observations=next_obs,
                dones=dones,
                critic_reg_fn=critic_reg_fn,
                weight_decay=weight_decay,
                gamma=gamma,
            )

            new_critic_state = SACAlgorithm.soft_update_critic_target(critic_state=new_critic_state, tau=tau)

            key, subkey = jax.random.split(key)
            new_actor_state, new_alpha_state, actor_info = cls.update_actor_and_alpha(
                key=subkey,
                actor_state=carry_state["actor_state"],
                alpha_state=carry_state["alpha_state"],
                critic_state=new_critic_state,
                observations=obs,
                target_entropy=target_entropy,
                actor_reg_fn=actor_reg_fn,
                weight_decay=weight_decay,
            )
            return {
                "critic_state": new_critic_state,
                "actor_state": new_actor_state,
                "alpha_state": new_alpha_state,
                "key": key,
            }, {
                "critic_info": critic_info,
                "actor_info": actor_info,
            }

        carry_state, infos = jax.lax.scan(update_step, carry_state, xs=jnp.arange(n_updates))
        return carry_state["critic_state"], carry_state["actor_state"], carry_state["alpha_state"], infos
