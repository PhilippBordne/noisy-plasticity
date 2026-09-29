"""Running and moving average meters used to aggregate per-step training statistics before
they are written to the metrics store."""

from typing import Literal

import numpy as np
import torch


class GenericAverageMeter:
    def __init__(self):
        """
        Keeps average over all values.
        """

    def set_window_size(self, ws: int):
        """
        Defines over how many values the average is computed.
        """
        raise NotImplementedError("This method should be implemented in subclasses.")

    def reset(self):
        """
        Resets the average.
        """
        raise NotImplementedError("This method should be implemented in subclasses.")

    def update(self, value):
        """
        Updates the average with a new value.
        """
        raise NotImplementedError("This method should be implemented in subclasses.")

    def average(self) -> float | None:
        """
        Returns the current average.
        """
        raise NotImplementedError("This method should be implemented in subclasses.")


class RunningAverageMeter(GenericAverageMeter):
    def __init__(self, ws: int | None = 100):
        """
        Keeps running average over last `size` values.
        """
        self._size = ws
        self.reset()

    def reset(self):
        self.values = []

    def update(self, value):
        if value is None:
            return
        if self._size is not None and len(self.values) >= self._size:
            self.values.pop(0)
        self.values.append(value)

    def average(self) -> float | None:
        return np.mean(self.values).item() if len(self.values) > 0 else None

    def set_window_size(self, ws: int):
        if len(self.values) > ws:
            self.values = self.values[-ws:]
        self._size = ws


class MovingAverageMeter(GenericAverageMeter):
    def __init__(self, alpha: float = 0.9, ws: float | None = None):
        """
        Keeps exponential moving average over all values.
        """
        self.alpha = alpha

        if ws is not None:
            assert ws > 0, "Effective window size must be greater than 0."
            self.alpha = 1 / ws

        self.reset()

    def reset(self):
        self.value = None

    def update(self, value):
        if self.value is None:
            self.value = value
        elif value is None:
            return
        else:
            self.value = self.alpha * value + (1 - self.alpha) * self.value

    def average(self) -> float | None:
        return self.value.item() if isinstance(self.value, torch.Tensor) else self.value

    def set_window_size(self, ws: float):
        """
        Adjusts decay factor alpha to obtain the effective window size.
        """
        assert ws > 0, "Effective window size must be greater than 0."
        self.alpha = 1 / ws
        self.reset()


class AvgMeterDefaultDict(dict[str, GenericAverageMeter]):
    def __init__(
        self,
        meter_type: Literal["running", "moving"] = "moving",
        ws: int | None = None,
        alpha: float = 0.9,
    ):
        self.meter_type = meter_type
        self.ws = ws
        self.alpha = alpha

        def default_factory() -> GenericAverageMeter:
            if self.meter_type == "running":
                return RunningAverageMeter(ws=self.ws)
            elif self.meter_type == "moving":
                return MovingAverageMeter(alpha=self.alpha, ws=self.ws)
            else:
                raise ValueError(f"Unknown meter type: {self.meter_type}")

        self.default_factory = default_factory
        super().__init__()

    def __getitem__(self, key: str) -> GenericAverageMeter:
        if key not in self:
            self[key] = self.default_factory()

        return super().__getitem__(key)
