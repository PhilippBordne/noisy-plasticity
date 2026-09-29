"""Base config that experiment configs inherit from."""

from dataclasses import dataclass, field, fields


@dataclass
class FullConfig:
    """Fields shared by all runs (seeds, wandb, run naming, results path). Subclass to add experiment fields."""

    # if given, seed overrides base_seed
    seed: int = field(default=42)
    # first seed of a multi-task SLURM job: cluster configs set seed to ${slurm_seed:${base_seed}},
    # i.e. base_seed + SLURM_PROCID. Unused otherwise, and not part of the run identity since seed is.
    base_seed: int = field(default=0)

    # identifier and grouping of runs (e.g. grouping to separate, final, sweep and debug runs)
    run_id: str | None = field(default=None)
    group: str | None = field(default=None)

    # required to use the wandb run setup
    log_to_wandb: bool = field(default=False)
    wandb_project: str | None = field(default=None)
    run_name: str | None = field(default=None)

    # useful to freely define where to create hydra run dirs
    path_results: str = field(default="results")

    # Fields that are excluded from identical_to comparison (infrastructure, not experiment definition)
    _identity_exclude = frozenset({"run_id", "run_name", "log_to_wandb", "path_results", "base_seed"})

    def identical_to(self, other: "FullConfig") -> bool:
        """Check whether this configuration is identical to another, ignoring run metadata."""
        exclude = self._identity_exclude
        for f in fields(self):
            if f.name in exclude:
                continue
            elif getattr(self, f.name) != getattr(other, f.name):
                return False
        return True

    def get_run_name(self) -> str:
        return self.run_name or "unnamed"
