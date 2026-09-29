import numpy as np
import pandas as pd
import pytest

from noisy_plasticity.analysis.aggregation import mean_std_by_learn_and_task


@pytest.fixture
def runs_df() -> pd.DataFrame:
    """Two learners x two seeds x three steps, one task."""
    rows = []
    for lr, offset in [(1e-3, 0.0), (1e-4, 100.0)]:
        for seed, seed_offset in [(0, 0.0), (1, 10.0)]:
            for step in [0, 1, 2]:
                rows.append(
                    {
                        "learn.lr": lr,
                        "task.env_id": "env_a",
                        "seed": seed,
                        "step": step,
                        "return": offset + seed_offset + step,
                        "loss": -(offset + seed_offset + step),
                    }
                )
    return pd.DataFrame(rows)


def test_single_metric(runs_df: pd.DataFrame) -> None:
    out = mean_std_by_learn_and_task(runs_df, "return")

    assert len(out) == 6  # 2 learners x 3 steps
    row = out[(out["learn.lr"] == 1e-4) & (out["step"] == 2)].iloc[0]
    assert row["n_seeds"] == 2
    assert row["mean"] == pytest.approx(107.0)
    assert row["std"] == pytest.approx(np.std([102.0, 112.0], ddof=1))


def test_multiple_metrics(runs_df: pd.DataFrame) -> None:
    out = mean_std_by_learn_and_task(runs_df, ["return", "loss"])

    assert {"return (mean)", "return (std)", "loss (mean)", "loss (std)", "n_seeds"} <= set(out.columns)
    row = out[(out["learn.lr"] == 1e-3) & (out["step"] == 0)].iloc[0]
    assert row["return (mean)"] == pytest.approx(5.0)
    assert row["loss (mean)"] == pytest.approx(-5.0)


def test_drop_na(runs_df: pd.DataFrame) -> None:
    runs_df.loc[(runs_df["seed"] == 1) & (runs_df["step"] == 0), "return"] = np.nan

    out = mean_std_by_learn_and_task(runs_df, "return", drop_na=True)

    step0 = out[out["step"] == 0]
    assert (step0["n_seeds"] == 1).all()
    assert (out[out["step"] > 0]["n_seeds"] == 2).all()


def test_smoothing_is_per_seed(runs_df: pd.DataFrame) -> None:
    out = mean_std_by_learn_and_task(runs_df, "return", smooth_window=2)

    # seed 0: [0, 1, 2] -> [0, 0.5, 1.5]; seed 1: [10, 11, 12] -> [10, 10.5, 11.5]
    means = out[out["learn.lr"] == 1e-3].sort_values("step")["mean"].to_numpy()
    np.testing.assert_allclose(means, [5.0, 5.5, 6.5])
