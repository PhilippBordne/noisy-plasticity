"""
Plasticity measurement using the test function from Lyle et al. (2023).
"""

from collections.abc import Callable
from copy import deepcopy

import jax
import jax.numpy as jnp
from flax import linen as nn
from gymnasium import spaces


def _build_dataset_x(
    obs_space: spaces.Space,
    action_space: spaces.Space | None,
    dataset_size: int,
) -> jnp.ndarray:
    """
    Build input dataset by sampling from observation and action spaces.

    Args:
        obs_space: Gymnasium observation space.
        action_space: Gymnasium action space (optional, can be None).
        dataset_size: Number of samples to generate.

    Returns:
        Array of shape (dataset_size, input_dim) containing concatenated
        observation and action samples.
    """
    # Sample observations
    obs_samples = jnp.array(
        [obs_space.sample() for _ in range(dataset_size)],
        dtype=jnp.float32,
    )

    # Concatenate with actions if action space exists
    if action_space is not None:
        action_samples = jnp.array(
            [action_space.sample() for _ in range(dataset_size)],
            dtype=jnp.float32,
        )
        return jnp.concatenate([obs_samples, action_samples], axis=-1)

    return obs_samples


def _build_dataset_y(
    x: jnp.ndarray,
    params,
    batch_size: int,
    apply_fn,
    rng_key: jax.Array,
    target_range: tuple[float, float] = (-jnp.inf, jnp.inf),
    is_vectorized: bool = False,
    random_target_fraction: float = 1.0,
) -> tuple[jnp.ndarray, float, int]:
    """
    Build target dataset by adding random perturbations to current model predictions.

    Perturbations are sampled uniformly from [0, 2π] and passed through sine,
    so each target is model_prediction + sine(uniform(0, 2π)). The baseline
    score is the variance of the perturbations, i.e. the variance that a perfect
    optimizer could explain.

    Args:
        x: Input dataset of shape (dataset_size, input_dim).
        params: Current parameters of the module.
        batch_size: Number of samples to process at a time.
        apply_fn: Callable (params, x) -> output.
        rng_key: JAX random key for sampling perturbations.
        is_vectorized: If True, apply_fn returns (n_vec, batch, out_dim)
            instead of (batch, out_dim).

    Returns:
        y: Targets of the same shape as model output on x.
        baseline_score: Variance of the sampled perturbations.
        n_random: Number of samples that received a random target.
    """
    dataset_size = x.shape[0]
    num_batches = dataset_size // batch_size

    # Compute predictions in chunks via lax.map (sequential, memory-safe, JIT-compiled).
    x_batched = x[: num_batches * batch_size].reshape(num_batches, batch_size, -1)

    @jax.jit
    def predict_chunked(params, x_batched):
        return jax.lax.map(lambda xb: apply_fn(params, xb), x_batched)

    pred_batched = predict_chunked(params, x_batched)

    if is_vectorized:
        # (num_batches, n_vec, batch_size, out) → (n_vec, num_batches * batch_size, out)
        pred_batched = jnp.moveaxis(pred_batched, 0, 1)
        predictions = pred_batched.reshape(pred_batched.shape[0], -1, pred_batched.shape[-1])
    else:
        # (num_batches, batch_size, out) → (num_batches * batch_size, out)
        predictions = pred_batched.reshape(-1, pred_batched.shape[-1])

    perturbations = jnp.sin(jax.random.uniform(rng_key, shape=predictions.shape, minval=0.0, maxval=2 * jnp.pi))

    # Only the first `n_random` samples get random targets; the rest keep the
    # original predictions as targets (zero perturbation). The input dataset is
    # i.i.d. so no shuffling is needed.
    n_samples = predictions.shape[-2]
    n_random = round(random_target_fraction * n_samples)
    mask = (jnp.arange(n_samples) < n_random)[:, None].astype(predictions.dtype)
    perturbations = perturbations * mask

    targets = predictions + perturbations
    targets = jnp.clip(targets, target_range[0], target_range[1])

    # Baseline is computed only over the perturbed subset.
    perturbed_diff = (targets - predictions)[..., :n_random, :]
    baseline_score = jnp.var(perturbed_diff).item()

    return targets, baseline_score, n_random


def plasticity_test_function(
    module: nn.Module,
    train_state,
    obs_space: spaces.Space,
    action_space: spaces.Space | None = None,
    dataset_size: int = 1000,
    n_steps: int = 100,
    batch_size: int = 32,
    rng_key: jax.Array | None = None,
    target_range: tuple[float, float] = (-jnp.inf, jnp.inf),
    output_idx: int | None = None,
    is_vectorized: bool = False,
    reg_fn: Callable | None = None,
    weight_decay: float = 0.0,
    random_target_fraction: float = 1.0,
) -> tuple[float, float, list[float]]:
    """
    Measure remaining plasticity of a neural network using a test function.

    The test function applies sin(reference_output * 10^5) where the reference
    is a freshly initialized network. The provided module is then trained from
    its current parameter values to minimize MSE loss on this test function.
    The final loss is returned as a proxy for plasticity—lower loss indicates
    higher plasticity.

    Args:
        module: Flax linen Module to measure plasticity of.
        params: Current parameters of the module (the configuration whose
            plasticity is being measured).
        obs_space: Gymnasium observation space.
        action_space: Gymnasium action space (optional, can be None).
        dataset_size: Size of the test dataset to build.
        num_iterations: Number of training iterations.
        batch_size: Batch size for training.
        learning_rate: Learning rate for the Adam optimizer.
        rng_key: JAX random key. If None, creates one from seed 0.
    Returns:
        Final MSE loss on the entire dataset as a float.
    """
    if rng_key is None:
        rng_key = jax.random.PRNGKey(0)

    if output_idx is not None:

        def _call(p, x):  # type: ignore
            return module.apply(p, x)[output_idx]
    else:

        def _call(p, x):
            return module.apply(p, x)

    train_apply_fn = _call

    # 1. Build input dataset
    x = _build_dataset_x(obs_space, action_space, dataset_size)

    # 2. Build target dataset by perturbing current model predictions
    ref_key, shuffle_key = jax.random.split(rng_key)
    y, baseline_score, n_random = _build_dataset_y(
        x,
        train_state.params,
        batch_size,
        train_apply_fn,
        ref_key,
        target_range=target_range,
        is_vectorized=is_vectorized,
        random_target_fraction=random_target_fraction,
    )

    # Deep-copy the full train state (params + optimizer moments) to avoid
    # modifying the original during the plasticity measurement.
    train_state = deepcopy(train_state)
    # Replace target_params with a scalar placeholder so it is not carried
    # through lax.scan (it is never used during plasticity training).
    if hasattr(train_state, "target_params"):
        train_state = train_state.replace(target_params=jnp.zeros(()))

    @jax.jit
    def loss_fn(params, x_batch: jnp.ndarray, y_batch: jnp.ndarray) -> jnp.ndarray:
        """MSE loss between module output and test function target.

        For vectorized modules, output is (n, batch, out_dim) and y_batch is
        (batch, out_dim); broadcasting computes per-network MSE, averaged over all.
        """
        output = train_apply_fn(params, x_batch)
        return jnp.mean((output - y_batch) ** 2)

    # 3. Training loop on dataset (JIT-compiled via lax.scan)
    num_batches = dataset_size // batch_size
    n_epochs = (n_steps + num_batches - 1) // num_batches
    total_steps = n_epochs * num_batches

    # Precompute shuffled batch indices for all epochs
    epoch_keys = jax.random.split(shuffle_key, n_epochs)
    perms = jax.vmap(lambda k: jax.random.permutation(k, dataset_size))(epoch_keys)
    batch_indices = perms[:, : num_batches * batch_size].reshape(total_steps, batch_size)
    batch_indices = batch_indices[:n_steps]

    # Apply algorithm-defined regularizer (e.g. weight normalization, l2/so weight decay)
    # after each gradient step. Uses a fixed weight_decay value rather than the actual
    # decay schedule — for the small number of plasticity-test steps, the schedule's
    # contribution is negligible.
    _reg_fn = reg_fn if reg_fn is not None else (lambda params, weight_decay: params)

    @jax.jit
    def train_loop(state, batch_indices):
        def step_fn(state, indices):
            x_batch = x[..., indices, :]
            y_batch = y[..., indices, :]
            loss, grads = jax.value_and_grad(loss_fn)(state.params, x_batch, y_batch)
            state = state.apply_gradients(grads=grads)
            new_params = _reg_fn(state.params, weight_decay=weight_decay)
            state = state.replace(params=new_params)
            return state, {"loss": loss}

        return jax.lax.scan(step_fn, state, batch_indices)

    # 4. Eval loss computed only over the perturbed subset of the dataset.
    n_eval_batches = max(1, n_random // batch_size)
    eval_indices = jnp.arange(n_eval_batches * batch_size).reshape(n_eval_batches, batch_size)

    @jax.jit
    def eval_loss(params, eval_indices):
        def chunk_loss(indices):
            return loss_fn(params, x[..., indices, :], y[..., indices, :])

        return jnp.mean(jax.lax.map(chunk_loss, eval_indices))  # use map, to compute loss in sequence

    # Run training in two phases: first `stability_wdw` steps to measure stability,
    # then the remaining steps to measure final plasticity.
    stability_wdw = (dataset_size // batch_size) + 1
    assert stability_wdw < n_steps / 10, (
        "Stability window must be less than a tenth of total steps to allow for final plasticity measurement."
    )

    train_state, losses_dict_a = train_loop(train_state, batch_indices[:stability_wdw])
    stability_loss = float(eval_loss(train_state.params, eval_indices))
    stability = stability_loss / baseline_score

    train_state, losses_dict_b = train_loop(train_state, batch_indices[stability_wdw:])
    final_loss = float(eval_loss(train_state.params, eval_indices))

    losses = jnp.concatenate([losses_dict_a["loss"], losses_dict_b["loss"]])

    return (baseline_score - final_loss) / baseline_score, stability, losses.tolist()
