"""Hydra entry point for a single SAC run.

Composes the config, decides whether to resume an existing run in the current directory,
and hands off to SACExperiment, which holds the actual training loop. Runs are written below
``$NOISY_PLASTICITY_RESULTS``, which defaults to ``<repo>/results`` wherever the script is
launched from:

    python experiments/run_sac.py -cn quickstart
    python experiments/run_sac.py -cn full_base learn.lr=1e-4 task.env_id=Ant-v5 seed=42
"""

import logging
import os
from pathlib import Path
from typing import cast

import hydra
from exputils.config.loading import load_config_from_yaml
from exputils.run.info import RunInfo, get_slurm_id, is_job_running
from omegaconf import DictConfig, OmegaConf

from noisy_plasticity.configuration.full import SACConfig

# Same default as figures/_paths.py, so training writes where the figure scripts read no
# matter which directory run_sac.py is launched from (paths_default.yaml reads it via oc.env).
REPO_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("NOISY_PLASTICITY_RESULTS", str(REPO_ROOT / "results"))


def _gen_run_name(w_space: str, r_space: str, reset: str) -> str:
    reset = "reset" if reset != "none" else "none"
    parts = [str(x) for x in [w_space, r_space, reset]]
    return "+".join(x for x in parts if x != "none") or "none"


# Neither resolver may use the cache. The sweeper resolves hydra.sweep.dir once on the master
# config (on the login node), and Hydra's load_sweep_config copies that cache into every job.
# A cached run_name would put all jobs of a sweep over r_space or reset into the same directory.
OmegaConf.register_new_resolver("gen_run_name", _gen_run_name, use_cache=False)
# The seed is resolved on the login node too, where SLURM_PROCID is unset. A cached 0 would be
# pickled into the master config and copied back into every task, giving all tasks seed 0.
OmegaConf.register_new_resolver("slurm_seed", lambda base: int(base) + int(os.environ.get("SLURM_PROCID", "0")))


# full_base rather than the bare primacy_bias_config dataclass: it pulls in paths_default,
# without which Hydra would not chdir into the run directory that run_sac.py resumes from.
@hydra.main(config_path="config", config_name="full_base", version_base=None)
def main(cfg: DictConfig) -> None:
    # can only be imported on node, since login node does not support required instruction set for jax
    from noisy_plasticity.sac.experiment import SACExperiment

    # all tasks of a job run the same command, so without slurm_seed they would train the
    # same seed and write into the same run directory concurrently
    # to_container leaves interpolations unresolved, so the raw seed expression is visible here
    raw_cfg = cast(dict, OmegaConf.to_container(cfg))
    if int(os.environ.get("SLURM_NTASKS", "1")) > 1 and "slurm_seed" not in str(raw_cfg["seed"]):
        raise ValueError(
            f"Job runs {os.environ['SLURM_NTASKS']} tasks but seed={cfg.seed} does not use the slurm_seed "
            "resolver, so every task would run the same seed in the same directory. "
            "Sweep base_seed instead (e.g. base_seed=0,3), which full_slurm offsets by SLURM_PROCID."
        )

    config = cast(SACConfig, OmegaConf.to_object(cfg))

    # handlers come from Hydra's job_logging, which writes to stdout and <run_dir>/run_sac.log
    log_level = logging.DEBUG if config.group is not None and "test_" in config.group else logging.INFO
    logger = logging.getLogger("SAC Script")
    logger.setLevel(log_level)

    # make config consistent
    config.learn.policy_lr = config.learn.lr

    # Hydra has chdir'd into the output dir. Check if this directory already has state.
    # Same CLI args after preemption → same directory → resume automatically.
    resume = False
    if os.path.exists("config.yaml"):
        existing_config = load_config_from_yaml("config.yaml", SACConfig)
        if config.identical_to(existing_config):
            run_info = RunInfo.from_yaml("run_info.yaml")
            own_slurm_id = get_slurm_id()
            if run_info.status == "done":
                logger.warning("Run already finished. Exiting.")
                return
            elif own_slurm_id != run_info.slurm_id and is_job_running(run_info.slurm_id):
                logger.info(f"Experiment {run_info.run_id} (SLURM: {run_info.slurm_id}) is still running. Exiting.")
                return
            else:
                resume = True
                config = existing_config
                logger.info("Resuming existing run.")
        else:
            raise RuntimeError(
                "Directory already contains a run with a different config. "
                "This is a path collision — some config fields differ but are not encoded in the directory path. "
                "Use a different group or add the differing parameters to the path template."
            )

    if not resume:
        logger.info(f"Starting new run under {os.getcwd()}")

    assert config.learn.policy_lr, "Learning rates for Q-function and policy must be specified."

    # create the experiment
    if resume:
        try:
            logger.info("Resuming from checkpoint.")
            exp = SACExperiment(config=config, resume=True)
        except (RuntimeError, FileNotFoundError) as e:
            logger.info(f"Loading checkpoint failed ({e}), starting new experiment.")
            exp = SACExperiment(config=config, resume=False)
    else:
        exp = SACExperiment(config=config, resume=False)

    # catch and log exceptions for cluster runs
    logger.info("Running experiment...")
    try:
        exp.run()
    except Exception:
        logger.exception("Exception occurred during experiment run.")
    logger.info("Experiment finished.")


if __name__ == "__main__":
    main()
