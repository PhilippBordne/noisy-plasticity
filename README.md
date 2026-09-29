# noisy-plasticity

Code and research artifacts for **"Towards Understanding the Impact of Plasticity Loss on
Reinforcement Learning in Stochastic Environments"** — Philipp Bordne (University of
Freiburg) and André Biedenkapp (Karlsruhe Institute of Technology).

The experiments train a JAX/Flax SAC agent on three DeepMind Control tasks (`walker-run`,
`quadruped-run`, `humanoid-walk`). Gaussian **observation noise** (σ_o) or **action noise**
(σ_a) is added by a wrapper around the unmodified environment. Noise is crossed with replay
ratio, layer normalization and periodic resets. Alongside return, every run records
plasticity indicators: critic and actor plasticity, effective rank, dormancy, maximum Q value,
and weight and feature norms.


## Install

Dependencies are managed with [uv](https://docs.astral.sh/uv/) and require Python 3.12.

```bash
git clone --recurse-submodules https://github.com/PhilippBordne/noisy-plasticity.git
cd noisy-plasticity
uv sync
```

[rliable](https://github.com/google-research/rliable) is included as a git submodule, so
`--recurse-submodules` is required. If you cloned without it, run
`git submodule update --init`. `exputils` (experiment and plotting utilities) is part of the
repository under `externals/exputils`. Both are installed editable.

| Extra | Command | Purpose |
| --- | --- | --- |
| `cuda13` | `uv sync --extra cuda13` | CUDA 13 build of JAX. Without it JAX runs on CPU. |
| `dev` | `uv sync --extra dev` | `pytest`; run the tests with `uv run pytest tests/`. |

All commands below are run from the repository root.


## Reproducing the figures from the published runs

Training is not needed to make the figures. All 900 runs of the paper sweep are published on
Zenodo at [doi:10.5281/zenodo.23002233](https://doi.org/10.5281/zenodo.23002233):

```bash
unzip noisy_plasticity_results.zip -d results
NOISY_PLASTICITY_RESULTS=results/noisy_plasticity_results uv run python figures/fig3_all_across_noise.py
```

Every script reads all runs below `$NOISY_PLASTICITY_RESULTS` and writes to `figures/output/`.
If the path is right, the log shows `Loaded 900 configs.` (scripts that filter to a subset
load fewer). If the path is wrong, the log shows `Loaded 0 configs.` and the script then fails
with an unrelated error.

| Paper figure | Script (in `figures/`) | Needs training run results |
| --- | --- | --- |
| 1 | `fig1_plasticity_probing.py` | no — schematic of the plasticity probing task |
| 2 | `fig2_baseline_sac_across_noise.py` | yes |
| 3 | `fig3_all_across_noise.py` | yes |
| 4 | `fig4_agg_scores_iqm.py` | yes |
| 5 | `fig5+16_critic_plasticity_vs_normalized_score.py` | yes |
| 6 | `fig6_plasticity_hard_tasks_rr=4.py` | yes |
| 7 | `fig7_qmax_hard_tasks_rr=4.py` | yes |
| 8–13 | `appendix_all_learning_curves.py` | yes — six files, one per (metric, noise type) |
| 14 | `fig14_normalized_best_per_method_per_task.py` | yes |
| 15 | `fig15_obs_sensitivity.py` | no — rolls the environments out directly |
| 16 | `fig5+16_critic_plasticity_vs_normalized_score.py` | yes — same script as figure 5 |
| 17 | `fig17_all_methods_noise_across_rr.py` | yes |

Figures 4, 5, 14 and 16 report a task-normalized score. The normalization tables are fixed
CSVs in `src/noisy_plasticity/analysis/`, so the figures do not depend on which runs happen to
be on disk. `scripts/compute_normalization_scores.py` regenerates them.


## Running the experiments

### Smoke test

```bash
uv run python experiments/run_sac.py -cn quickstart
```

This is a 10k-step `walker-run` run with action noise 0.2 and wandb disabled. It takes a few
minutes on CPU. Any config field can be overridden on the command line (see the structured
configs in `src/noisy_plasticity/configuration/`), e.g. for a single run with `full_base`:

```bash
uv run python experiments/run_sac.py -cn full_base task.env_id=dm_control/humanoid-walk-v0 \
  task.observation_noise=0.05 learn.replay_ratio=4 learn.r_space.type=ln seed=3
```

### The paper sweep

The paper's 900 runs are a single Hydra multirun, defined in
`experiments/config/sweep_base.yaml`:

```bash
uv run python experiments/run_sac.py -m -cn sweep_base group=plastic_jax/optim
```

It sweeps 3 environments × replay ratio {1, 4, 8} × {no layer norm, layer norm} × 5 noise
settings × 2 reset settings. That is 180 jobs of 5 seeds each. Crossing layer norm with
resets gives the four methods the figures compare: `SAC`, `SAC+ln`, `SAC+reset` and
`SAC+ln+reset`. Everything else is the dataclass default (MLP 2×256, Adam, lr 3e-4, batch
size 256, 1e6 steps).

Noise and reset are swept as config groups because some fields have to change together:

- `noise/` (`none`, `obs_0.02`, `obs_0.05`, `act_0.2`, `act_0.3`) sets σ_o and σ_a, varying
  one at a time.
- `reset/` (`none`, `full`) sets the reset type and frequency (`full` resets every 200k
  steps).

To run part of the sweep, select group options, e.g. `noise=obs_0.05 reset=full`. Do not
override the underlying fields such as `task.observation_noise`: the value would be applied on
top of every noise option and launch duplicate runs.

### SLURM and seeds

`sweep_base` inherits from `full_slurm`, which launches jobs through the
[submitit](https://github.com/facebookincubator/submitit) template
`experiments/config/hydra/launcher/slurm.yaml`. Adapt its site-specific fields (`partition`,
possibly `account`) before use.

Each SLURM job starts `ntasks` tasks, and every task trains the seed
`base_seed + SLURM_PROCID`. Choose seeds via `base_seed`, not `seed`:

```bash
# ntasks=3: two jobs, seeds 0, 1, 2 and 3, 4, 5
uv run python experiments/run_sac.py -m -cn full_slurm base_seed=0,3
```

A plain `seed=...` would make all tasks of a job train the same seed in the same directory,
so `run_sac.py` refuses to start. Each run's directory name and its `config.yaml` contain the
resolved seed. To reproduce one task locally, pass that value as `seed`.

### Where runs are written

Training writes each run to `$NOISY_PLASTICITY_RESULTS/<group>/...`. If the variable is not
set, it defaults to `results/` at the repository root. Each run directory holds
`metrics.csv`, the resolved `config.yaml` and a checkpoint for resuming.

The figure scripts load **every run below** the variable and know nothing about groups. So,
to plot your own sweep, point the variable at its group:

```bash
NOISY_PLASTICITY_RESULTS=results/plastic_jax/optim uv run python figures/fig3_all_across_noise.py
```

Set the variable per command rather than `export`ing it. An exported value would also redirect
training, and new runs would land in a nested `results/<group>/<group>/`.


## Repository layout

```
experiments/run_sac.py              Hydra entry point: config, resume logic, launches training
experiments/config/                 Hydra YAML configs (runs, sweep, noise/reset groups, SLURM)
src/noisy_plasticity/
    sac/                            SAC: algorithm, policy, networks, regularizers, training loop
    metrics/                        plasticity metric extraction (erank, dormancy, norms)
    configuration/                  structured configs (dataclasses)
    analysis/                       method naming, aggregation, normalized score and its CSVs
    tracking/                       meters and metric storage
    env_utils.py                    dm_control env construction and the noise wrapper
    performance.py, plasticity.py   evaluation rollouts and the plasticity probe
figures/                            one script per paper figure
scripts/                            regenerates the normalization tables
tests/                              pytest suite
externals/exputils/                 experiment utilities: run management, result loading, plotting
externals/rliable/                  git submodule, used for figure 4's interval estimates
```


## Attribution

- The SAC implementation follows [sbx](https://github.com/araffin/sbx) (MIT); see the
  module docstrings in `src/noisy_plasticity/sac/`.
- [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) (MIT) is used only for
  its `ReplayBuffer`.
- Figure 4's interval estimates use
  [rliable](https://github.com/google-research/rliable) (Apache 2.0).
- The noise wrapper follows Rajan et al., *MDP Playground: An Analysis and Debug Testbed
  for Reinforcement Learning*, JMLR 2023.

The plasticity metric extraction in `src/noisy_plasticity/metrics/` follows the plasticity loss literature and the implementations are original to this work.


## License

MIT — see [LICENSE](LICENSE).


## Citation

If you use this code, please cite the paper:

```bibtex
@inproceedings{bordne-ewrl26a,
  title     = {Towards Understanding the Impact of Plasticity Loss on Reinforcement Learning in Stochastic Environments},
  author    = {Philipp Bordne and André Biedenkapp},
  year      = {2026},
  booktitle = {Nineteenth European Workshop on Reinforcement Learning}
}
```
