from typing import Literal

from matplotlib.colors import Normalize
from matplotlib.figure import Figure


def create_global_legend(
    fig: Figure,
    placement: Literal["below", "right"] = "below",
    spacing: float = 0.02,
    ncol: int | None = None,
    title: str | None = None,
    columnspacing: float | None = None,
    handletextpad: float | None = None,
    handlelength: float | None = None,
) -> None:
    """Replace per-axes legends with a single deduplicated figure legend.

    Args:
        placement: "below" or "right" of the figure.
        spacing: Gap to the figure, as a fraction of the figure size.
        ncol: Legend columns; defaults to one row (below) or one column (right).
    """
    handles = []
    labels = []
    for ax in fig.get_axes():
        h, label_list = ax.get_legend_handles_labels()
        handles.extend(h)
        labels.extend(label_list)
        ax.legend_.remove() if ax.legend_ is not None else None

    # Remove duplicates while preserving order
    seen = set()
    unique_handles = []
    unique_labels = []
    for handle, label in zip(handles, labels):
        if label not in seen:
            unique_handles.append(handle)
            unique_labels.append(label)
            seen.add(label)
    if unique_handles and unique_labels:
        if placement == "right":
            loc = "center left"
            bbox = (1.0 + spacing, 0.5)
            ncol = ncol or 1
        else:  # "below"
            loc = "upper center"
            bbox = (0.5, -spacing)
            ncol = ncol or len(unique_labels)
        fig.legend(
            unique_handles,
            unique_labels,
            loc=loc,
            bbox_to_anchor=bbox,
            ncol=ncol,
            title=title,
            frameon=True,
            columnspacing=columnspacing,
            handletextpad=handletextpad,
            handlelength=handlelength,
        )


def get_colors_for_values(
    values: list[float] | list[int], cmap_name: str = "viridis", log: bool = False
) -> list[tuple[float, float, float, float]]:
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    cmap = plt.get_cmap(cmap_name)
    if log:
        norm = LogNorm(min(values), max(values))
    else:
        norm = Normalize(min(values), max(values))
    return [cmap(norm(value)) for value in values]
