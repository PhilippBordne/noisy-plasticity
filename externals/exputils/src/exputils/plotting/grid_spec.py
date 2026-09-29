from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Optional

from .utils import get_colors_for_values


@dataclass
class GridSpec:
    """One grid dimension (row / column / hue): data column ``key``, ordered ``values`` and optional display ``labels``."""

    key: str
    values: Sequence[Any]
    labels: Sequence[str] | None = None

    def label(self, i: int) -> str:
        if self.labels is not None:
            return self.labels[i]
        return str(self.values[i])

    def __len__(self):
        return len(self.values)


@dataclass
class HueSpec(GridSpec):
    """``GridSpec`` for the hue dimension, with optional per-value colors (sequence or ``{value: color}``), linestyles and markers."""

    colors: Sequence[Any] | Mapping[Any, Any] | None = None
    linestyles: Sequence[Literal["-", "--", "-.", ":"]] | None = None
    markerstyles: Sequence[Literal["o", "x", "v"]] | None = None

    def color(self, i: int) -> Any | None:
        if self.colors is None:
            return None
        if isinstance(self.colors, Mapping):
            return self.colors[self.values[i]]
        return self.colors[i]

    def get_colors(self, cmap_name: str = "viridis") -> list[Any]:
        """Colors aligned with ``values``: explicit ``colors`` if set, else sampled from ``cmap_name`` (numeric values only)."""
        if self.colors is not None:
            return [self.color(i) for i in range(len(self.values))]
        return get_colors_for_values(list(self.values), cmap_name=cmap_name)

    def get_linestyles(self) -> list[Literal["-", "--", "-.", ":"]]:
        if self.linestyles is not None:
            return [self.linestyles[i] for i in range(len(self.values))]
        return ["-" for _ in range(len(self.values))]
