"""Collects training metrics into a step-indexed DataFrame written to metrics.csv, and
optionally mirrors them to Weights & Biases. This CSV is what the figure scripts read."""

from dataclasses import dataclass, field
from typing import Optional
from enum import Enum
import logging

import numpy as np
from wandb.wandb_run import Run
import torch
import pandas as pd


class MetricsStoreDF:
    def __init__(
        self,
        wandb_run: Optional[Run] = None,
    ):
        self.wandb_run = wandb_run

        # DataFrame to store metrics, indexed by (step, start)
        self.metrics_df = pd.DataFrame()
        self.metrics_df.index = pd.MultiIndex.from_tuples([], names=["step", "start"])

    def add_value(self, metric_name: Enum | str, step: int, value: float | int | None, start: bool = False) -> None:
        """
        Add a value to the metrics DataFrame.
        """
        name: str = metric_name.value if isinstance(metric_name, Enum) else metric_name

        if isinstance(value, torch.Tensor):
            logging.warning(f"Adding a tensor value to metric {name}. Converting to float.")
            value = value.item()

        if value is None:
            # if the value is None, do not add it
            return

        self.metrics_df.loc[(step, start), name] = value

        if self.wandb_run is not None and not start:
            self.wandb_run.log({name: value}, step=step, commit=False)

    def add_multiple_values(self, metrics: dict[Enum | str, float | int | None], step: int, start: bool = False) -> None:
        for metric_name, value in metrics.items():
            self.add_value(metric_name=metric_name, step=step, value=value, start=start)

    def to_csv(self, dir_path: str) -> None:
        """
        Save the metrics DataFrame to a CSV file.
        """
        temp_df = self.metrics_df.reset_index(["start"], inplace=False)
        temp_df.to_csv(dir_path)

    @staticmethod
    def init_from_csv(path: str) -> "MetricsStoreDF":
        """
        Load the metrics DataFrame from a CSV file.
        """
        metrics_store = MetricsStoreDF()
        metrics_store.load_csv(path)

        return metrics_store

    def load_csv(self, path: str) -> "MetricsStoreDF":
        """
        Load the metrics DataFrame from a CSV file.
        """
        self.metrics_df = pd.read_csv(path, header=[0], index_col=[0, 1])

        return self
