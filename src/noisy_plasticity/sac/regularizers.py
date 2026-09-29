"""Plasticity-preserving weight-space regularizers, applied to the parameters after each
gradient step. ``so_weight_decay`` (soft orthogonalization) is this project's contribution:
it pulls the inner product of each weight matrix towards the identity, which preserves
effective rank. Output layers ("out_*") are excluded from all of them.
"""

from functools import partial
import re

import jax
import jax.numpy as jnp


@partial(jax.jit, static_argnames=["exclude_regex"])
def l2_weight_decay(params, weight_decay, lr, exclude_regex="out_"):

    def weight_decay_fn(path, param):
        keys = [getattr(k, "key", "") for k in path]

        if any(re.search(exclude_regex, k) for k in keys):
            return param  # Exclude this parameter from weight decay
        if "kernel" in keys:
            return param - lr * weight_decay * param  # Apply weight decay to weights
        return param  # No decay for biases or other parameters

    return jax.tree_util.tree_map_with_path(weight_decay_fn, params)


# TODO: needs to be flattened in case of conv, to be implemented
@partial(jax.jit, static_argnames=["is_vectorized"])
def _so_gradient(param: jax.Array, is_vectorized: bool = False):
    transpose = (0, 2, 1) if is_vectorized else (1, 0)

    grad = 4 * param @ (param.transpose(transpose) @ param - jnp.eye(param.shape[-1]))
    return grad


@partial(jax.jit, static_argnames=["exclude_regex", "is_vectorized"])
def weight_normalize(params, exclude_regex="out_", is_vectorized=False):
    """Normalize each weight matrix kernel so that each output unit has unit L2 norm.

    For a kernel of shape (..., in, out), normalizes along the `in` axis so that
    every column (output unit) has unit norm. Excludes kernels whose path matches
    `exclude_regex` (e.g. final output layers). Biases are left untouched.
    """
    def normalize_fn(path, param):
        keys = [getattr(k, "key", "") for k in path]
        if any(re.search(exclude_regex, k) for k in keys):
            return param
        if "kernel" in keys:
            norm = jnp.linalg.norm(param, axis=-2, keepdims=True)
            return param / (norm + 1e-8)
        return param

    return jax.tree_util.tree_map_with_path(normalize_fn, params)


@partial(jax.jit, static_argnames=["exclude_regex", "is_vectorized"])
def so_weight_decay(params, weight_decay, lr, exclude_regex="out_", is_vectorized=False):
    def weight_decay_fn(path, param):
        keys = [getattr(k, "key", "") for k in path]

        if any(re.search(exclude_regex, k) for k in keys):
            return param  # Exclude this parameter from weight decay
        if "kernel" in keys:
            grad = _so_gradient(param, is_vectorized=is_vectorized)
            return param - lr * weight_decay * grad  # Apply second-order weight decay to weights
        return param  # No decay for biases or other parameters

    return jax.tree_util.tree_map_with_path(weight_decay_fn, params)
