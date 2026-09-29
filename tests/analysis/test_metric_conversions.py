import numpy as np
import pandas as pd
import pytest

from noisy_plasticity.analysis.metric_conversions import (
    RANDOM_BASELINE_SCORES_AS_DF,
    TASK_MEAN_SCORES_AS_DF,
    apply_task_normalization,
)


@pytest.fixture
def summary_df() -> pd.DataFrame:
    """Aggregated summary dataframe (output of mean_std_by_learn_and_task)."""
    return pd.DataFrame(
        {
            "task.env_id": ["env_a", "env_a", "env_b", "env_b"],
            "task.action_noise": [0.0, 0.0, 0.2, 0.2],
            "learn.r_space.type": ["none", "ln", "none", "ln"],
            "mean": [150.0, 200.0, 60.0, 90.0],
            "std": [50.0, 50.0, 10.0, 10.0],
        }
    )


# --------------------------------------------------------------------------- #
# apply_task_normalization — without random baseline                           #
# --------------------------------------------------------------------------- #


def test_normalization_no_baseline_adds_column(summary_df):
    task_means = pd.DataFrame(
        {
            "task.env_id": ["env_a", "env_b"],
            "task.action_noise": [0.0, 0.2],
            "mean": [200.0, 80.0],
        }
    )
    result = apply_task_normalization(summary_df, task_means, "mean")
    assert "mean_normalized" in result.columns
    assert "mean" in result.columns  # original column preserved


def test_normalization_no_baseline_values(summary_df):
    task_means = pd.DataFrame(
        {
            "task.env_id": ["env_a", "env_b"],
            "task.action_noise": [0.0, 0.2],
            "mean": [200.0, 80.0],
        }
    )
    result = apply_task_normalization(summary_df, task_means, "mean")

    # env_a / none: 150 / 200 = 0.75
    row = result[(result["task.env_id"] == "env_a") & (result["learn.r_space.type"] == "none")]
    assert np.isclose(row["mean_normalized"].iloc[0], 150.0 / 200.0)

    # env_b / ln: 90 / 80 = 1.125
    row = result[(result["task.env_id"] == "env_b") & (result["learn.r_space.type"] == "ln")]
    assert np.isclose(row["mean_normalized"].iloc[0], 90.0 / 80.0)


def test_normalization_multiple_cols(summary_df):
    task_means = pd.DataFrame(
        {
            "task.env_id": ["env_a", "env_b"],
            "task.action_noise": [0.0, 0.2],
            "mean": [200.0, 80.0],
            "std": [50.0, 10.0],
        }
    )
    result = apply_task_normalization(summary_df, task_means, ["mean", "std"])
    assert "mean_normalized" in result.columns
    assert "std_normalized" in result.columns


def test_normalization_overwrite(summary_df):
    task_means = pd.DataFrame(
        {
            "task.env_id": ["env_a", "env_b"],
            "task.action_noise": [0.0, 0.2],
            "mean": [200.0, 80.0],
        }
    )
    result = apply_task_normalization(summary_df, task_means, "mean", overwrite=True)
    assert "mean_normalized" not in result.columns
    row = result[(result["task.env_id"] == "env_a") & (result["learn.r_space.type"] == "none")]
    assert np.isclose(row["mean"].iloc[0], 150.0 / 200.0)


def test_normalization_does_not_mutate_input(summary_df):
    original_cols = list(summary_df.columns)
    task_means = pd.DataFrame(
        {
            "task.env_id": ["env_a", "env_b"],
            "task.action_noise": [0.0, 0.2],
            "mean": [200.0, 80.0],
        }
    )
    apply_task_normalization(summary_df, task_means, "mean")
    assert list(summary_df.columns) == original_cols


# --------------------------------------------------------------------------- #
# apply_task_normalization — with random baseline                              #
# --------------------------------------------------------------------------- #


def test_normalization_with_baseline_values(summary_df):
    task_means = pd.DataFrame(
        {
            "task.env_id": ["env_a", "env_b"],
            "task.action_noise": [0.0, 0.2],
            "mean": [200.0, 80.0],
        }
    )
    random_baselines = pd.DataFrame(
        {
            "task.env_id": ["env_a", "env_b"],
            "task.action_noise": [0.0, 0.2],
            "mean": [0.0, 20.0],
        }
    )
    result = apply_task_normalization(summary_df, task_means, "mean", random_baseline_scores=random_baselines)

    # env_a / none: (150 - 0) / (200 - 0) = 0.75
    row = result[(result["task.env_id"] == "env_a") & (result["learn.r_space.type"] == "none")]
    assert np.isclose(row["mean_normalized"].iloc[0], (150.0 - 0.0) / (200.0 - 0.0))

    # env_b / ln: (90 - 20) / (80 - 20) = 70/60 ≈ 1.1667
    row = result[(result["task.env_id"] == "env_b") & (result["learn.r_space.type"] == "ln")]
    assert np.isclose(row["mean_normalized"].iloc[0], (90.0 - 20.0) / (80.0 - 20.0))


def test_normalization_with_baseline_cleans_up_helper_cols(summary_df):
    task_means = pd.DataFrame(
        {
            "task.env_id": ["env_a", "env_b"],
            "task.action_noise": [0.0, 0.2],
            "mean": [200.0, 80.0],
        }
    )
    random_baselines = pd.DataFrame(
        {
            "task.env_id": ["env_a", "env_b"],
            "task.action_noise": [0.0, 0.2],
            "mean": [0.0, 20.0],
        }
    )
    result = apply_task_normalization(summary_df, task_means, "mean", random_baseline_scores=random_baselines)
    # no internal temporary columns should leak into the result
    assert not any(col.startswith("__") for col in result.columns)


def test_normalization_at_task_mean_equals_one(summary_df):
    """A method whose score equals the task mean should normalize to 1.0."""
    task_means = pd.DataFrame(
        {
            "task.env_id": ["env_a", "env_b"],
            "task.action_noise": [0.0, 0.2],
            "mean": [150.0, 60.0],  # matches env_a/none and env_b/none exactly
        }
    )
    result = apply_task_normalization(summary_df, task_means, "mean")

    row_a = result[(result["task.env_id"] == "env_a") & (result["learn.r_space.type"] == "none")]
    assert np.isclose(row_a["mean_normalized"].iloc[0], 1.0)

    row_b = result[(result["task.env_id"] == "env_b") & (result["learn.r_space.type"] == "none")]
    assert np.isclose(row_b["mean_normalized"].iloc[0], 1.0)


# --------------------------------------------------------------------------- #
# frozen normalization tables                                                 #
# --------------------------------------------------------------------------- #

TASK_COLS = ["task.env_id", "task.observation_noise", "task.action_noise"]
PAPER_TASKS = [
    ("dm_control/humanoid-walk-v0", 0.0, 0.0),
    ("dm_control/humanoid-walk-v0", 0.0, 0.2),
    ("dm_control/humanoid-walk-v0", 0.0, 0.3),
    ("dm_control/humanoid-walk-v0", 0.02, 0.0),
    ("dm_control/humanoid-walk-v0", 0.05, 0.0),
    ("dm_control/quadruped-run-v0", 0.0, 0.0),
    ("dm_control/quadruped-run-v0", 0.0, 0.2),
    ("dm_control/quadruped-run-v0", 0.0, 0.3),
    ("dm_control/quadruped-run-v0", 0.02, 0.0),
    ("dm_control/quadruped-run-v0", 0.05, 0.0),
    ("dm_control/walker-run-v0", 0.0, 0.0),
    ("dm_control/walker-run-v0", 0.0, 0.2),
    ("dm_control/walker-run-v0", 0.0, 0.3),
    ("dm_control/walker-run-v0", 0.02, 0.0),
    ("dm_control/walker-run-v0", 0.05, 0.0),
]


def test_task_mean_scores_covers_every_paper_task():
    keys = set(TASK_MEAN_SCORES_AS_DF[TASK_COLS].itertuples(index=False, name=None))
    assert keys == set(PAPER_TASKS)


def test_random_baseline_is_below_task_mean_everywhere():
    """The normalized score is (value - random) / (task_mean - random), so the denominator
    must be positive for every task or the normalization flips sign."""
    merged = TASK_MEAN_SCORES_AS_DF.merge(
        RANDOM_BASELINE_SCORES_AS_DF.drop(columns=["task.observation_noise"]),
        on=["task.env_id", "task.action_noise"],
        suffixes=("_mean", "_random"),
    )
    assert len(merged) == len(TASK_MEAN_SCORES_AS_DF)
    assert (merged["eval_episode_return_noisy_mean"] > merged["eval_episode_return_noisy_random"]).all()


def test_frozen_tables_normalize_task_mean_to_one():
    """Feeding the normalizer back through apply_task_normalization must yield exactly 1.0."""
    result = apply_task_normalization(
        TASK_MEAN_SCORES_AS_DF,
        TASK_MEAN_SCORES_AS_DF,
        "eval_episode_return_noisy",
        random_baseline_scores=RANDOM_BASELINE_SCORES_AS_DF.drop(columns=["task.observation_noise"]),
    )
    assert np.allclose(result["eval_episode_return_noisy_normalized"], 1.0)
