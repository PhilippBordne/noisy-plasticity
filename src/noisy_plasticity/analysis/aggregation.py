"""Aggregation of run metrics over seeds, for results dataframes whose configuration columns
follow this project's ``learn.*`` / ``task.*`` layout (as loaded by
``exputils.data.load_results_dataframe``).
"""

import logging

import pandas as pd
from pandas.core.groupby import DataFrameGroupBy

logger = logging.getLogger(__name__)


def group_by_learn_and_task(df: pd.DataFrame) -> DataFrameGroupBy:
    group_cols = []
    group_cols += [col for col in df.columns if col.startswith("learn.")]
    group_cols += [col for col in df.columns if col.startswith("task.")]
    if "step" in df.columns:
        group_cols.append("step")
    return df.groupby(group_cols, dropna=False)


def smoothen_time_series(df: pd.DataFrame, metric_cols: str | list[str], window_size: int = 5) -> pd.DataFrame:
    if "step" not in df.columns:
        logger.warning("No 'step' column found in DataFrame. Cannot smoothen time series without a time dimension.")
        return df

    if isinstance(metric_cols, str):
        metric_cols = [metric_cols]

    for metric_col in metric_cols:
        if df[metric_col].isna().any():
            logger.warning(f"NaN values found in metric column '{metric_col}'. These will be ignored in smoothing.")

    group_cols = [col for col in df.columns if col.startswith("learn.") or col.startswith("task.") or col == "seed"]
    grouped = df.groupby(group_cols, dropna=False)

    for _, group_df in grouped:
        group_df = group_df.sort_values("step")

        for metric_col in metric_cols:
            group_df[metric_col] = group_df[metric_col].rolling(window=window_size, min_periods=1).mean()
            df.loc[group_df.index, metric_col] = group_df[metric_col]
    return df


def mean_std_by_learn_and_task(
    df: pd.DataFrame, metric_col: str | list[str], drop_na: bool = False, smooth_window: int = 1
) -> pd.DataFrame:

    if drop_na:
        if isinstance(metric_col, str):
            drop = df[metric_col].isna()
        else:
            drop = pd.Series(False, index=df.index)
            for col in metric_col:
                drop = drop | df[col].isna()
        df = df[~drop]

    if smooth_window > 1:
        df = smoothen_time_series(df, metric_cols=metric_col, window_size=smooth_window)

    grouped = group_by_learn_and_task(df)
    if isinstance(metric_col, str):
        return grouped.agg(n_seeds=("seed", "count"), mean=(metric_col, "mean"), std=(metric_col, "std")).reset_index()
    else:
        agg_dict = {f"{col} (mean)": (col, "mean") for col in metric_col}
        agg_dict.update({f"{col} (std)": (col, "std") for col in metric_col})
        agg_dict["n_seeds"] = ("seed", "count")
        return grouped.agg(**agg_dict).reset_index()
