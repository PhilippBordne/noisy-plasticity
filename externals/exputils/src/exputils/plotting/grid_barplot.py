"""Grid of interval bar plots: one bar per hue value spanning [low, high], with a dash at the point estimate."""

from __future__ import annotations

from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from exputils.data.loading import filter_df_by_dict
from exputils.plotting.grid_spec import GridSpec, HueSpec
from exputils.plotting.utils import create_global_legend


def plot_barplot_grid(
    data: pd.DataFrame,
    *,
    row: GridSpec | None = None,
    col: GridSpec | None = None,
    hue: HueSpec,
    fixed: dict | None = None,
    fig: Figure | None = None,
    figsize: tuple[float, float] = (5.5, 3.5),
    orientation: Literal["horizontal", "vertical"] = "horizontal",
    share_value_axis: bool | Literal["none", "all", "row", "col"] = "row",
    point_col: str = "mean",
    low_col: str | None = None,
    high_col: str | None = None,
    std_col: str | None = "std",
    bar_height: float = 0.5,
    dash_width_fraction: float = 1.0,
    cmap_name: str = "viridis",
    val_lims: tuple[float | None, float | None] | None = None,
    val_margin: float = 0.05,
    col_title: bool = True,
    row_ylabel: bool = True,
    x_label: str | None = None,
    x_label_y: float = -0.04,
    y_label: str | None = None,
    y_label_x: float = -0.02,
    global_legend: bool = False,
    legend_title: str | None = None,
    legend_ncol: int | None = None,
    legend_placement: Literal["below", "right"] = "below",
    constrained_layout: bool = True,
    rotate_ticks: int = 0,
) -> tuple[Figure, np.ndarray]:
    """Draw a rows x cols grid of interval bar plots.

    Interval per bar: ``low_col``/``high_col`` if both are given, else ``point_col ± std_col``,
    else only the point dash is drawn.

    ``orientation="horizontal"`` puts hue values on the y-axis, ``"vertical"`` on the x-axis.
    ``share_value_axis`` and ``val_lims`` refer to the value axis in either orientation; unset
    limits default to the data extent padded by ``val_margin`` (fraction of the span).

    Returns:
        (fig, axes) with axes of shape (n_rows, n_cols).
    """
    _row_values = row.values if row is not None else [None]
    _col_values = col.values if col is not None else [None]
    n_rows = len(_row_values)
    n_cols = len(_col_values)
    n_hue = len(hue.values)

    is_horiz = orientation == "horizontal"
    _sharex = share_value_axis if is_horiz else True
    _sharey = True if is_horiz else share_value_axis

    if fig is None:
        fig, axes_arr = plt.subplots(
            n_rows,
            n_cols,
            sharex=_sharex,
            sharey=_sharey,
            figsize=figsize,
            constrained_layout=constrained_layout,
            squeeze=False,
        )
        axes = np.asarray(axes_arr).reshape(n_rows, n_cols)
    else:
        existing = fig.get_axes()
        if not existing:
            axes_arr = fig.subplots(
                n_rows,
                n_cols,
                sharex=_sharex,
                sharey=_sharey,
                squeeze=False,
            )
            axes = np.asarray(axes_arr).reshape(n_rows, n_cols)
        else:
            if len(existing) != n_rows * n_cols:
                raise ValueError(f"Provided figure has {len(existing)} axes but grid requires {n_rows * n_cols} ({n_rows}×{n_cols}).")
            axes = np.asarray(existing).reshape(n_rows, n_cols)

    colours = hue.get_colors(cmap_name=cmap_name)
    fixed = fixed or {}

    dash_half = bar_height * dash_width_fraction / 2

    # Track data extent per cell for val_margin padding
    val_min = np.full((n_rows, n_cols), np.inf)
    val_max = np.full((n_rows, n_cols), -np.inf)

    for i, row_val in enumerate(_row_values):
        for j, col_val in enumerate(_col_values):
            ax: plt.Axes = axes[i, j]  # type: ignore[assignment]

            for idx, (colour, hue_val) in enumerate(zip(colours, hue.values)):
                flt = {**fixed, hue.key: hue_val}
                if row is not None:
                    flt[row.key] = row_val
                if col is not None:
                    flt[col.key] = col_val

                row_data = filter_df_by_dict(data, flt)
                if row_data.empty or point_col not in row_data.columns:
                    continue

                point = row_data[point_col].iloc[0]
                label = hue.label(idx)

                # Resolve interval bounds
                if low_col is not None and high_col is not None:
                    low = row_data[low_col].iloc[0]
                    high = row_data[high_col].iloc[0]
                elif std_col is not None and std_col in row_data.columns:
                    std = row_data[std_col].iloc[0]
                    low, high = point - std, point + std
                else:
                    low, high = None, None

                has_interval = low is not None and high is not None
                dash_kwargs: dict = {"linewidths": 0.5, "linestyles": "-", "color": "black"}
                if not has_interval:
                    dash_kwargs["label"] = label

                if is_horiz:
                    pos = n_hue - 1 - idx
                    if has_interval:
                        ax.barh(pos, width=high - low, left=low, height=bar_height, color=colour, alpha=0.4, label=label)  # type: ignore[arg-type]
                    ax.vlines(point, pos - dash_half, pos + dash_half, **dash_kwargs)
                else:
                    pos = idx
                    if has_interval:
                        ax.bar(pos, height=high - low, bottom=low, width=bar_height, color=colour, alpha=0.4, label=label)  # type: ignore[arg-type]
                    ax.hlines(point, pos - dash_half, pos + dash_half, **dash_kwargs)

                if has_interval:
                    val_min[i, j] = min(val_min[i, j], low)
                    val_max[i, j] = max(val_max[i, j], high)
                else:
                    val_min[i, j] = min(val_min[i, j], point)
                    val_max[i, j] = max(val_max[i, j], point)

            # hue_tick_labels = [hue.label(n_hue - 1 - k) for k in range(n_hue)]
            hue_tick_labels = [hue.label(k) for k in range(n_hue)]
            rotation = rotate_ticks
            if is_horiz:
                hue_tick_labels.reverse()

            if is_horiz:
                ax.set_yticks(list(range(n_hue)))
                ax.set_yticklabels(hue_tick_labels, rotation=rotation)
                ax.set_ylim(-0.5, n_hue - 0.5)
            else:
                ax.set_xticks(list(range(n_hue)))
                ax.set_xticklabels(hue_tick_labels, rotation=rotation)
                ax.set_xlim(-0.5, n_hue - 0.5)

    # Apply value axis limits with margin from tracked data extent
    global_vmin = np.min(val_min[np.isfinite(val_min)]) if np.any(np.isfinite(val_min)) else 0
    global_vmax = np.max(val_max[np.isfinite(val_max)]) if np.any(np.isfinite(val_max)) else 1
    pad = (global_vmax - global_vmin) * val_margin
    padded_lo = global_vmin - pad
    padded_hi = global_vmax + pad
    if val_lims is not None:
        if val_lims[0] is not None:
            padded_lo = val_lims[0]
        if val_lims[1] is not None:
            padded_hi = val_lims[1]
    # Set once on first axis per shared group (shared axes propagate automatically)
    if is_horiz:
        axes[0, 0].set_xlim(padded_lo, padded_hi)
    else:
        axes[0, 0].set_ylim(padded_lo, padded_hi)

    if col_title and col is not None:
        for j in range(n_cols):
            axes[0, j].set_title(col.label(j))

    if row_ylabel and row is not None:
        for i in range(n_rows):
            axes[i, 0].set_ylabel(row.label(i))

    if x_label is not None:
        fig.supxlabel(x_label, y=x_label_y)

    if y_label is not None:
        fig.supylabel(y_label, x=y_label_x)

    for ax in axes.flatten():
        drop = "x" if orientation == "vertical" else "y"
        ax.grid(False, axis=drop)

    if global_legend:
        create_global_legend(
            fig,
            title=legend_title,
            ncol=legend_ncol,
            placement=legend_placement,
        )

    return fig, axes
