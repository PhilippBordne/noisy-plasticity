"""Reads the plasticity indicators off a live agent: effective rank and largest singular
value of the weight matrices and of the hidden representations, dormant-neuron fraction,
and weight/gradient norms. Called every few thousand steps by SACExperiment."""

from functools import partial
from typing import Literal

import jax
import jax.numpy as jnp
import optax

from noisy_plasticity.metrics.network_norms import (
    tree_map_dormant_count,
    tree_map_matrix_rank_sigmax,
    tree_map_neuron_count,
    tree_map_vector_norm,
)
from noisy_plasticity.metrics.tree_utils import filter_tree_regex
from noisy_plasticity.sac.algorithm import SACAlgorithm


def extract_representations(algorithm: SACAlgorithm) -> dict:
    bs = 250

    # for legibility
    critic_state = algorithm.policy.critic_state
    actor_state = algorithm.policy.actor_state

    # extract representations from critic and actor
    critic_reps = []
    actor_reps = []

    for _ in range(20):
        batch = algorithm.sample_batch(bs)
        _, reps_critic = critic_state.apply_fn(
            critic_state.params, jnp.concat([batch.observations, batch.actions], axis=-1), mutable=["intermediates"]
        )
        _, reps_actor = actor_state.apply_fn(actor_state.params, batch.observations, mutable=["intermediates"])
        # index mutable intermediates will return single element tuples
        critic_reps.append(reps_critic)
        actor_reps.append(reps_actor)

    # reps will be in tuples, hence only keep last element
    critic_reps = jax.tree.map(lambda x: x[-1], critic_reps, is_leaf=lambda x: isinstance(x, tuple))
    actor_reps = jax.tree.map(lambda x: x[-1], actor_reps, is_leaf=lambda x: isinstance(x, tuple))

    critic_reps = jax.tree.map(lambda *x: jnp.concatenate(x, axis=1), *critic_reps)
    actor_reps = jax.tree.map(lambda *x: jnp.concatenate(x, axis=0), *actor_reps)

    return {"actor": actor_reps, "critic": critic_reps}


def extract_representation_metrics(representations: dict[str, dict[str, jnp.ndarray]], dorm_threshold: float = 1e-1) -> dict[str, float]:
    metrics = {}

    for net in ["actor", "critic"]:
        net_representations = filter_tree_regex(representations, net)
        assert net_representations is not None, f"No representations found for net {net}"

        for component in ["input", "mlp_encoder", "representation"]:
            filtered_representations = filter_tree_regex(net_representations, component)
            assert filtered_representations is not None, f"No representations found for net {net} and component {component}"

            eranks, _ = tree_map_matrix_rank_sigmax(filtered_representations)
            name = "_".join(["feat_erank", component, net])
            metrics[name] = jnp.mean(jnp.array(jax.tree.leaves(eranks))).item()

            name = "_".join(["feat_norm", component, net])
            norms = tree_map_vector_norm(filtered_representations)
            metrics[name] = jnp.mean(jnp.array(jax.tree.leaves(norms))).item()

        net_representations = filter_tree_regex(net_representations, "input", exclude=True)
        assert net_representations is not None, f"No representations found for net {net} excluding input"

        dormant_count, full_count = tree_map_dormant_count(net_representations, threshold=dorm_threshold)
        dormancy = jnp.sum(jnp.array(jax.tree.leaves(dormant_count))) / jnp.sum(jnp.array(jax.tree.leaves(full_count)))
        metrics[f"dormancy_{net}"] = dormancy.item()

    return metrics


@partial(jax.jit, static_argnames=["typ", "slice"])
def extract_vector_norms(typ: Literal["weight", "grad"], critic_params: dict, actor_params: dict, slice: bool = False) -> dict[str, float]:
    # filter out bias / only keep weight matrices and shape for neurons to be leading axis
    # slice might be required if params are over a leading axis, for example from jax.lax.scan; we then want to only keep the result from the last step
    if slice:
        critic_params = jax.tree.map(lambda x: x[-1], critic_params)
        actor_params = jax.tree.map(lambda x: x[-1], actor_params)

    actor_kernels = filter_tree_regex(actor_params, "kernel")
    assert actor_kernels is not None, "No kernels found in actor params"
    actor_kernels = jax.tree.map(lambda x: jnp.transpose(x), actor_kernels)

    critic_kernels = filter_tree_regex(critic_params, "kernel")
    assert critic_kernels is not None, "No kernels found in critic params"
    critic_kernels = jax.tree.map(lambda x: jnp.transpose(x, (2, 0, 1)), critic_kernels)

    params = {"actor": actor_kernels, "critic": critic_kernels}
    metrics = {}

    for net in ["actor", "critic"]:
        net_params = filter_tree_regex(params, net)
        for component in ["mlp_encoder", "out"]:
            filtered_params = filter_tree_regex(net_params, component)
            assert filtered_params is not None, f"No parameters found for net {net} and component {component}"

            weight_counts, total_weights = tree_map_neuron_count(filtered_params)

            param_name = "_".join([typ, "norm", component, net])
            norms = tree_map_vector_norm(filtered_params)
            weighted_norms = optax.tree.vdot(norms, weight_counts) / total_weights
            metrics[param_name] = weighted_norms

    return metrics


def extract_weight_metrics(critic_params: dict, actor_params: dict) -> dict[str, float]:

    params = {"actor": filter_tree_regex(actor_params, "kernel"), "critic": filter_tree_regex(critic_params, "kernel")}
    metrics = {}

    metrics.update(extract_vector_norms("weight", critic_params, actor_params, slice=False))

    for net in ["actor", "critic"]:
        net_params = filter_tree_regex(params, net)
        for component in ["mlp_encoder"]:
            filtered_params = filter_tree_regex(net_params, component)
            assert filtered_params is not None, f"No parameters found for net {net} and component {component}"

            erank, sigmax = tree_map_matrix_rank_sigmax(filtered_params)
            erank_name = "_".join(["weight_erank", component, net])
            sigmax_name = "_".join(["weight_sigmax", component, net])
            metrics[erank_name] = jnp.mean(jnp.array(jax.tree.leaves(erank))).item()
            metrics[sigmax_name] = jnp.mean(jnp.array(jax.tree.leaves(sigmax))).item()

    return metrics
