"""Recompute the frozen normalization tables used by the paper figures.

Two tables are written next to the code that consumes them, in
``src/noisy_plasticity/analysis/``:

``task_mean_scores.csv``
    The canonical per-task normalizer. For every task -- a
    ``(env_id, observation_noise, action_noise)`` triple -- it holds the mean over
    methods of the seed-mean final evaluation return, where each method is taken at
    its own best replay ratio. "Best" is selected on the *train* return so that
    selection is independent of the metric being normalized:

        1. per ``(task, method, replay_ratio)``: mean over seeds of ``train_episode_return``
        2. per ``(task, method)``: pick the ``replay_ratio`` maximizing that mean
        3. per ``(task, method)``: mean over seeds of ``eval_episode_return_noisy``
           at the selected replay ratio
        4. per ``task``: mean over methods

``random_baseline_scores.csv``
    Return of a uniform random policy per task, used as the zero point of the
    normalized score. Recomputing these requires rolling out MuJoCo environments and
    is therefore opt-in via ``--recompute-random-baseline``; by default the values
    measured for the paper (frozen in ``PAPER_RANDOM_BASELINE_SCORES`` below) are
    written out unchanged.

Both tables are checked into the repository so that the figures do not depend on
which runs happen to sit on disk. Only rerun this script when the experiment set
itself changes.

Usage
-----
    python scripts/compute_normalization_scores.py
    python scripts/compute_normalization_scores.py --recompute-random-baseline
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from exputils.data.loading import load_results_dataframe

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = REPO_ROOT / "src" / "noisy_plasticity" / "analysis"

TASK_COLS = ["task.env_id", "task.observation_noise", "task.action_noise"]

METRIC = "eval_episode_return_noisy"
SELECTION_METRIC = "train_episode_return"

OBSERVATION_NOISES = [0, 2e-2, 5e-2]
ACTION_NOISES = [0, 0.2, 0.3]
REPLAY_RATIOS = [1, 4, 8]

ENV_IDS = ["dm_control/walker-run-v0", "dm_control/quadruped-run-v0", "dm_control/humanoid-walk-v0"]

# Mean return of a uniform random policy over 100 episodes, as measured for the paper.
# Observation noise cannot affect a policy that ignores its observations, so only action
# noise is varied here.
PAPER_RANDOM_BASELINE_SCORES = {
    ("dm_control/walker-run-v0", 0.0, 0.0): 23.094778445047936,
    ("dm_control/walker-run-v0", 0.0, 0.2): 22.997049681916213,
    ("dm_control/walker-run-v0", 0.0, 0.3): 23.555022127254205,
    ("dm_control/quadruped-run-v0", 0.0, 0.0): 139.59179558495734,
    ("dm_control/quadruped-run-v0", 0.0, 0.2): 134.96280365291852,
    ("dm_control/quadruped-run-v0", 0.0, 0.3): 130.31751333567706,
    ("dm_control/humanoid-walk-v0", 0.0, 0.0): 0.965314953876517,
    ("dm_control/humanoid-walk-v0", 0.0, 0.2): 0.9767230177287085,
    ("dm_control/humanoid-walk-v0", 0.0, 0.3): 0.9733071731041307,
}


def compute_task_mean_scores(results_root: Path) -> pd.DataFrame:
    """Compute the canonical per-task normalizer from the runs under ``results_root``."""
    from noisy_plasticity.analysis.metric_conversions import compute_method_name_from_rw_space

    data = load_results_dataframe(
        results_root,
        filter={
            "task": {"action_noise": ACTION_NOISES, "observation_noise": OBSERVATION_NOISES},
            "learn": {"replay_ratio": REPLAY_RATIOS},
        },
        keep_cols=[
            *TASK_COLS,
            "learn.r_space.type",
            "learn.w_space.type",
            "learn.reset_type",
            "learn.replay_ratio",
            "seed",
        ],
        metrics=[METRIC, SELECTION_METRIC],
        last_n=1,
    )
    data = data.dropna(subset=[METRIC, SELECTION_METRIC])
    data["method"] = data.apply(compute_method_name_from_rw_space, axis=1)

    group = TASK_COLS + ["method", "learn.replay_ratio"]
    per_rr = data.groupby(group, dropna=False)[[METRIC, SELECTION_METRIC]].mean().reset_index()

    best_rr = per_rr.loc[per_rr.groupby(TASK_COLS + ["method"], dropna=False)[SELECTION_METRIC].idxmax()]

    return best_rr.groupby(TASK_COLS, dropna=False)[METRIC].mean().reset_index()


def compute_random_baseline_scores(n_episodes: int = 100) -> pd.DataFrame:
    """Roll out a uniform random policy to measure the zero point of the normalized score."""
    from noisy_plasticity.env_utils import make_env

    rows = []
    for env_id in ENV_IDS:
        for action_noise in ACTION_NOISES:
            returns = np.zeros(n_episodes)
            for seed in range(n_episodes):
                env = make_env(env_id, action_noise=action_noise, seed=seed)
                episode_return, done = 0.0, False
                while not done:
                    _, reward, terminated, truncated, _ = env.step(env.action_space.sample())
                    done = terminated or truncated
                    episode_return += reward
                returns[seed] = episode_return
            rows.append((env_id, 0.0, float(action_noise), returns.mean()))
    return pd.DataFrame(rows, columns=TASK_COLS + [METRIC])


def frozen_random_baseline_scores() -> pd.DataFrame:
    return pd.DataFrame(
        [(*key, value) for key, value in PAPER_RANDOM_BASELINE_SCORES.items()],
        columns=TASK_COLS + [METRIC],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--results-root",
        type=Path,
        default=None,
        help="Directory holding the runs. Defaults to the same location the figure scripts use.",
    )
    parser.add_argument(
        "--recompute-random-baseline",
        action="store_true",
        help="Re-measure the random policy returns instead of writing the frozen paper values.",
    )
    args = parser.parse_args()

    results_root = args.results_root
    if results_root is None:
        import sys

        sys.path.insert(0, str(REPO_ROOT / "figures"))
        from _paths import RESULTS_ROOT  # pyright: ignore[reportMissingImports]  (on sys.path only at runtime)

        results_root = RESULTS_ROOT

    task_mean_scores = compute_task_mean_scores(results_root)
    task_mean_scores.to_csv(OUTPUT_DIR / "task_mean_scores.csv", index=False)
    print(f"Wrote {len(task_mean_scores)} rows to {OUTPUT_DIR / 'task_mean_scores.csv'}")

    if args.recompute_random_baseline:
        random_baseline_scores = compute_random_baseline_scores()
    else:
        random_baseline_scores = frozen_random_baseline_scores()
    random_baseline_scores.to_csv(OUTPUT_DIR / "random_baseline_scores.csv", index=False)
    print(f"Wrote {len(random_baseline_scores)} rows to {OUTPUT_DIR / 'random_baseline_scores.csv'}")


if __name__ == "__main__":
    main()
