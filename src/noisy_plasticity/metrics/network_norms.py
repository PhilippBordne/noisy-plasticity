"""Per-matrix quantities the plasticity metrics are built from: vector norms, effective
rank, largest singular value and dormant-neuron counts, each mapped over a Flax param tree."""

from __future__ import annotations

import math
from typing import Any

import jax
import jax.numpy as jnp

from .tree_utils import count_vectors


# TODO: if including conv layers, extend keep to "fc_encoder" and "conv_encoder"
def tree_map_vector_norm(params: dict[str, Any]) -> dict[str, float]:
    """
    Computes the average vector norm per matrix in tree. Vector assumed to be last dimension of array.
    """
    w_norms = jax.tree.map(lambda x: jnp.linalg.norm(x, axis=-1).mean(), params)

    return w_norms


def _compute_dormant_number(activations: jax.Array, threshold: float = 1e-1) -> tuple[int, int]:
    """
    Computes number of dormant neurons in activations in the last 2 dimension of activations. Then averages across all other dimensions. (i.e. shapes are (... , batch, features))
    """
    n_neurons = math.prod(activations.shape) // activations.shape[-2]  # computing dormancy over batch dimension
    activations = jnp.abs(activations)
    neuron_mean_activation = jnp.mean(activations, axis=-2)
    layer_mean_activation = jnp.mean(neuron_mean_activation, axis=-1, keepdims=True)
    neuron_contribution = neuron_mean_activation / (layer_mean_activation + 1e-8)

    return jnp.sum(neuron_contribution < threshold).item(), n_neurons


def tree_map_dormant_count(activations_tree: dict[str, Any], threshold: float = 1e-1) -> tuple[dict, dict]:
    """
    Computes the total number and dormant number of neurons in the tree. Expects activations of shape (..., batch, features).
    Dormancy computed over batch dimension w.r.t feature dimension. All dimensions but batch dimension considered as neurons.
    """
    dormancy_neuron_count = jax.tree.map(lambda x: _compute_dormant_number(x, threshold), activations_tree)
    dormancy = jax.tree.map(lambda x: x[0], dormancy_neuron_count, is_leaf=lambda x: isinstance(x, tuple))
    count = jax.tree.map(lambda x: x[1], dormancy_neuron_count, is_leaf=lambda x: isinstance(x, tuple))
    return dormancy, count


def _compute_matrix_erank_sigmax(matrix: jnp.ndarray) -> tuple[float, float]:
    """
    Computes the effective rank of the given matrix as defined by Roy and Vetterli (2007) as exp(entropy(sigma / sum(sigma))).
    """
    sigma = jnp.linalg.svd(matrix, compute_uv=False)
    sigma_sum = jnp.sum(sigma, axis=-1, keepdims=True) + 1e-8
    sigmax = jnp.max(sigma, axis=-1).mean().item()
    p = sigma / sigma_sum
    erank = jnp.exp(-jnp.sum(p * jnp.log(p + 1e-8), axis=-1))
    return jnp.mean(erank).item(), sigmax


def tree_map_matrix_rank_sigmax(matrix_tree: dict[str, Any]) -> tuple[dict, dict]:
    """
    Computes the average effective rank of the matrices in the given tree.
    """

    eranks_sigmax = jax.tree.map(_compute_matrix_erank_sigmax, matrix_tree)

    # return separate trees for eranks and sigmax
    eranks = jax.tree.map(lambda x: x[0], eranks_sigmax, is_leaf=lambda x: isinstance(x, tuple))
    sigmax = jax.tree.map(lambda x: x[1], eranks_sigmax, is_leaf=lambda x: isinstance(x, tuple))

    return eranks, sigmax


def tree_map_neuron_count(matrix_tree: dict[str, Any]) -> tuple[dict[str, int], jax.Array]:
    """
    Computes the number of neurons in the given tree per leaf and for entire tree. Neuron defined as last dimension of array.
    """
    neuron_counts = jax.tree.map(lambda x: count_vectors(x), matrix_tree)
    total = jnp.sum(jnp.array(jax.tree.leaves(neuron_counts)))
    return neuron_counts, total
