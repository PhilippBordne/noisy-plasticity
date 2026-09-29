"""Helpers for walking Flax parameter trees: regex filtering by path and reshaping layer
params so that neurons are the leading axis, including for vmapped critic ensembles."""

from typing import Dict, Any, Callable
import re
import math

import jax
from jax import numpy as jnp


def _flatten_layer_neurons(param: jnp.ndarray, is_vectorized: bool = False) -> jnp.ndarray:
    """
    Flatten a parameter array to a 2D array of shape (num_neurons, weights_per_neuron).
    If `is_vectorized` is True, assumes the first dimension corresponds to vectorized instances and flattens accordingly.
    """
    if is_vectorized:
        # For vectorized params, we want to keep the first (batch) and last (neuron) dimensions, and flatten the middle dimensions (weights).
        param = param.reshape(param.shape[0], -1, param.shape[-1])
        param = param.transpose(0, 2, 1)  # Move neuron dimension to the middle
        return param
    else:
        # For non-vectorized params, simply flatten to 2D.
        return param.reshape(-1, param.shape[-1]).transpose()


def filter_tree_regex(tree: Dict | Any, regex: str | list[str], exclude: bool = False) -> Dict | None:
    """
    Recursively filter a nested dictionary (tree) to include/exclude entries whose keys match the given regex.
    If `exclude` is True, removes matching entries. Otherwise, keeps only matching entries.
    """
    if not isinstance(tree, dict):
        if exclude:
            # found a leaf whose path does not match the exclude regex, so we keep it
            return tree
        else:
            # found a leaf whose path does not match the include regex, so we exclude it
            return None

    if isinstance(regex, str):
        regex = [regex]
    patterns = [re.compile(r) for r in regex]

    # process the current tree level
    filtered_tree = {}

    for key, value in tree.items():
        match = any(pattern.search(key) for pattern in patterns)

        drop = exclude and match
        keep = not exclude and match

        if drop:
            continue
        elif keep:
            filtered_tree[key] = value
        else:
            subtree_filtered = filter_tree_regex(value, regex, exclude=exclude)
            if subtree_filtered is not None:
                filtered_tree[key] = subtree_filtered

    # only return non-empty trees
    if len(filtered_tree) == 0:
        return None

    return filtered_tree


def flatten_per_neuron(params: Dict, is_vectorized: bool = False) -> Dict[str, Any]:
    """
    Flatten a nested parameter dictionary into weights per neuron.
    If `is_vectorized` is True, assumes the first dimension corresponds to vectorized instances and flattens accordingly.
    """
    return jax.tree_util.tree_map(lambda x: _flatten_layer_neurons(x, is_vectorized=is_vectorized), params)


def concatenate_trees(trees: list[Dict], axis: int = 0) -> Dict:
    """
    Concatenate a list of nested dictionaries (trees) along the specified axis.
    """
    return jax.tree.map(lambda *xs: jnp.concatenate(xs, axis=axis), *trees)


def update_with_subtree(full_tree: Dict, sub_tree: Dict, func: Callable[[jax.Array, jax.Array], jax.Array]):
    """
    Update a full tree with values from a subtree using the provided function, which takes the full tree leaf (1st argument) and the
    corresponding subtree leaf (2nd argument) and returns the updated leaf.
    """
    full_path_leaves, spec = jax.tree.flatten_with_path(full_tree)
    sub_path_leaves = {p: l for p, l in jax.tree.flatten_with_path(sub_tree)[0]}

    updated_leaves = []

    for path, leaf in full_path_leaves:
        if path in sub_path_leaves:
            leaf = func(leaf, sub_path_leaves[path])
        updated_leaves = updated_leaves + [leaf]

    return jax.tree.unflatten(spec, updated_leaves)


def transpose_tree_tuple(tree: Dict[str, Any], tuple_size: int) -> tuple[Dict[str, Any]]:
    """
    Transpose a tree of tuples to a tuple of trees.
    """
    return tuple(jax.tree.map(lambda x: x[i], tree, is_leaf=lambda x: isinstance(x, tuple)) for i in range(tuple_size))


def count_vectors(array: jnp.ndarray) -> int:
    """
    Get the number of vectors in an array. Where a vector is defined as last dimension of the array.
    """
    return math.prod(array.shape[:-1])
