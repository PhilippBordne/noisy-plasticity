"""Figure 15: observation sensitivity to action noise and to the natural dynamics.

Rolls out the environments directly, so it needs no experiment data.

Three quantities are collected in a single pass per environment:

  1. ``noise_std``   – mean per-step std of (noisy − clean) next-obs across
                       n_action_samples (action, noise) pairs: E_s[std_{a,ε}[Δo]]
  2. ``step_abs``    – mean absolute step change |next_obs − curr_obs|
  3. ``obs_abs``     – mean absolute observation value |obs|

A single figure with 3 rows (one per quantity) × n_envs columns is produced.
"""

from pathlib import Path

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import shimmy  # registers dm_control environments
from _paths import OUTPUT_DIR
from exputils.plotting import apply_style
from matplotlib.figure import Figure

apply_style()

# ---------------------------------------------------------------------------
# Physics-state helpers (dm_control / shimmy)
# ---------------------------------------------------------------------------


def _get_physics_state(env) -> np.ndarray:
    return env.unwrapped.physics.get_state()


def _set_physics_state(env, state: np.ndarray, step_count: int = 0) -> None:
    physics = env.unwrapped.physics
    physics.set_state(state)
    env.unwrapped._step_count = step_count  # type: ignore[attr-defined]
    physics.forward()


# ---------------------------------------------------------------------------
# Observation helpers
# ---------------------------------------------------------------------------


def _obs_to_flat(obs) -> np.ndarray:
    if isinstance(obs, dict):
        return np.concatenate([np.atleast_1d(v).ravel() for v in obs.values()])
    return np.atleast_1d(obs).ravel()


def _obs_structure(obs) -> list[tuple[str, int]]:
    if isinstance(obs, dict):
        return [(k, int(np.atleast_1d(v).size)) for k, v in obs.items()]
    return [("obs", int(np.atleast_1d(obs).size))]


# ---------------------------------------------------------------------------
# Unified computation
# ---------------------------------------------------------------------------


def compute_obs_sensitivity(
    noise_level: float,
    env_id: str,
    n_seeds: int,
    episode_steps: int = 200,
    n_action_samples: int = 10,
) -> dict:
    """Collect all three sensitivity quantities in a single episode pass.

    For every step:
    - ``n_action_samples`` (action, noisy_action) pairs are evaluated from the
      same physics state to estimate the local noise std.
    - The absolute step change and absolute obs value are recorded from the
      first (clean) action sample.

    Parameters
    ----------
    noise_level:
        Std of the Gaussian noise added to each action dimension.
    env_id:
        Gymnasium environment ID.
    n_seeds:
        Number of independent episodes to aggregate over.
    episode_steps:
        Maximum steps per episode.
    n_action_samples:
        Number of (action, noise) pairs per step for noise-std estimation.

    Returns
    -------
    dict with keys
        ``noise_std_per_dim``  – ndarray (obs_dim,): E_s[std_{a,ε}[Δo]]
        ``step_abs_per_dim``   – ndarray (obs_dim,): E_s[|next_obs − curr_obs|]
        ``obs_abs_per_dim``    – ndarray (obs_dim,): E_s[|obs|]
        ``obs_structure``      – [(component_name, n_dims), ...]
        ``env_id``             – str
        ``noise_level``        – float
    """
    all_noise_stds: list[np.ndarray] = []
    all_step_abs: list[np.ndarray] = []
    all_obs_abs: list[np.ndarray] = []
    obs_structure = None

    for seed in range(n_seeds):
        env = gym.make(env_id)
        obs, _ = env.reset(seed=seed)
        env.action_space.seed(seed=seed)
        rng = np.random.default_rng(seed=seed)

        if obs_structure is None:
            obs_structure = _obs_structure(obs)

        curr_flat = _obs_to_flat(obs)

        for _ in range(episode_steps):
            curr_state = _get_physics_state(env)
            curr_step = getattr(env.unwrapped, "_step_count", 0)

            step_errors: list[np.ndarray] = []
            advance_state = None
            advance_step = None
            done = False

            for k in range(n_action_samples):
                _set_physics_state(env, curr_state, step_count=curr_step)
                action = env.action_space.sample()
                noisy_action = action + rng.normal(scale=noise_level, size=action.shape)

                true_next_obs, _, terminated, truncated, _ = env.step(action)
                true_next_flat = _obs_to_flat(true_next_obs)

                if k == 0:
                    advance_state = _get_physics_state(env)
                    advance_step = getattr(env.unwrapped, "_step_count", curr_step + 1)
                    done = terminated or truncated
                    # Record step-change and obs magnitude from this clean step
                    all_step_abs.append(np.abs(true_next_flat - curr_flat))
                    all_obs_abs.append(np.abs(curr_flat))

                _set_physics_state(env, curr_state, step_count=curr_step)
                noisy_next_obs, _, _, _, _ = env.step(noisy_action)

                step_errors.append(_obs_to_flat(noisy_next_obs) - true_next_flat)

            all_noise_stds.append(np.stack(step_errors, axis=0).std(axis=0))
            curr_flat = _obs_to_flat(true_next_obs)  # type: ignore[possibly-undefined]

            _set_physics_state(env, advance_state, step_count=advance_step)  # type: ignore[arg-type]

            if done:
                break

        env.close()

    return {
        "noise_std_per_dim": np.stack(all_noise_stds).mean(axis=0),
        "step_abs_per_dim": np.stack(all_step_abs).mean(axis=0),
        "obs_abs_per_dim": np.stack(all_obs_abs).mean(axis=0),
        "obs_structure": obs_structure,
        "env_id": env_id,
        "noise_level": noise_level,
    }


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

_DEFAULT_BINS = [0, 1e-3, 1e-2, 2e-2, 5e-2, 1e-1, 1, 20]

_ROW_SPECS: list[tuple[str, str]] = [
    ("noise_std_per_dim", r"Next State Std $\sigma(\mathbf{o}_{t+1})$"),
    ("step_abs_per_dim", r"Step Change Range $|\mathbf{o}_{t+1} - \mathbf{o}_{t}|$"),
    ("obs_abs_per_dim", r"Observation Magnitude Range $|\mathbf{o}_t|$"),
]

_ROW_COLORS = ["tab:blue", "tab:green", "tab:orange"]


def plot_obs_sensitivity(
    results: list[dict],
    bins: list[float] | None = None,
    figsize: tuple[float, float] = (5.5, 4.5),
) -> Figure:
    """Plot all three sensitivity quantities for each environment.

    Layout: 3 rows (noise std / step change / obs magnitude) × n_envs columns.
    Each row shares its y-axis across environments.  Environment names appear
    as column titles; quantity labels appear as per-row x-axis labels.

    Parameters
    ----------
    results:
        List of dicts returned by :func:`compute_obs_sensitivity`, one per env.
    bins:
        Bin edges for the histograms.  Defaults to
        ``[0, 1e-3, 1e-2, 2e-2, 5e-2, 1e-1, 1, 20]``.
    figsize:
        Overall figure size ``(width, height)``.

    Returns
    -------
    :class:`matplotlib.figure.Figure`
    """
    if bins is None:
        bins = _DEFAULT_BINS

    bin_edges = np.array(bins)
    bin_labels = [f"{b:.0e}".replace("-0", "-").replace("e+00", "").replace("e+0", "e") for b in bin_edges[:-1]]
    bin_labels_plot = [f"{b:.0e}".replace("-0", "-").replace("e+00", "").replace("e+0", "e") for b in bin_edges]

    x = np.arange(len(bin_labels)) + 0.5

    n_envs = len(results)
    n_rows = len(_ROW_SPECS)

    fig = plt.figure(figsize=figsize, constrained_layout=True)
    row_subfigs = fig.subfigures(n_rows, 1, hspace=0.05)

    for row_subfig, (data_key, xlabel), color in zip(row_subfigs, _ROW_SPECS, _ROW_COLORS):
        axes = row_subfig.subplots(1, n_envs, sharey=True)
        if n_envs == 1:
            axes = [axes]

        for ax, result in zip(axes, results):
            counts, _ = np.histogram(result[data_key], bins=bin_edges)
            proportions = counts / counts.sum()
            ax.bar(x, proportions, width=0.9, align="center", color=color)
            ax.set_xticks(range(len(bin_labels_plot)))
            ax.set_xticklabels(bin_labels_plot)

            # Environment title only on the top row
            if row_subfig is row_subfigs[0]:
                env_label = result["env_id"].split("/")[-1].split("-v")[0]
                ax.set_title(env_label, fontweight="bold")

        axes[0].set_ylabel("Proportion of Obs Dims")
        row_subfig.supxlabel(xlabel)

    return fig


noise_level = 0.3
env_ids = ["dm_control/walker-run-v0", "dm_control/humanoid-walk-v0", "dm_control/quadruped-run-v0"]
n_seeds = 3
episode_steps = 1000
n_action_samples = 10

results = [
    compute_obs_sensitivity(
        noise_level=noise_level,
        env_id=env_id,
        n_seeds=n_seeds,
        episode_steps=episode_steps,
        n_action_samples=n_action_samples,
    )
    for env_id in env_ids
]

fig = plot_obs_sensitivity(results)
fig.savefig(OUTPUT_DIR / f"{Path(__file__).stem}.png", dpi=300)
