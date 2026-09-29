"""Figure 6: critic plasticity over training at replay ratio 4 on the two hardest
environments (quadruped-run, humanoid-walk), clean versus 0.05 observation noise.

Needs the full paper sweep (see experiments/config/sweep_base.yaml).
"""

from pathlib import Path

import numpy as np
from _paths import OUTPUT_DIR
from _paths import RESULTS_ROOT as root
from exputils.data.loading import load_results_dataframe
from exputils.plotting import GridSpec, HueSpec, apply_style, create_global_legend, plot_lineplot_grid
from matplotlib import pyplot as plt

from noisy_plasticity.analysis.aggregation import mean_std_by_learn_and_task
from noisy_plasticity.analysis.metric_conversions import METHODTOCOLOR, compute_method_name_from_rw_space

apply_style()

### Parameters
metric = "plasticity_critic"
metric_label = "Plasticity Critic"
log_scale_y = False

load_metrics = [metric]

r_spaces = ["none", "ln"]
reset_types = ["none", "full"]
replay_ratios = 4

envs = ["dm_control/quadruped-run-v0", "dm_control/humanoid-walk-v0"]
observation_noises = [0, 0.05]
action_noises = [0, 0.3]

include_filter = {
    "learn": {
        "r_space.type": r_spaces,
        "w_space.type": "none",
        "reset_type": reset_types,
        "replay_ratio": replay_ratios,
    },
    "task": {
        "action_noise": 0,
        "observation_noise": observation_noises,
        "env_id": envs,
    },
}

keep_cols = [
    "learn.w_space.type",
    "learn.r_space.type",
    "learn.reset_type",
    "learn.w_space.lambd",
    "learn.replay_ratio",
    "task.env_id",
    "task.observation_noise",
    "seed",
]


### Load data
df = load_results_dataframe(
    root=root,
    filter=include_filter,
    keep_cols=keep_cols,
    metrics=load_metrics,
    keep_undone=True,
)
df[metric] = df[metric].clip(0, None)
df = mean_std_by_learn_and_task(df, metric_col=metric, drop_na=True, smooth_window=1)

df["name"] = df.apply(compute_method_name_from_rw_space, axis=1)

### Grid specs
names = df["name"].unique().tolist()
names.sort()

cols = GridSpec("task.observation_noise", observation_noises, [f"obs noise={n}" for n in observation_noises])
hues = HueSpec("name", names, colors=[METHODTOCOLOR[name] for name in names])

### Figure: one subfigure per environment
fig = plt.figure(constrained_layout=True, figsize=(5.5, 1.5))
subfigs = fig.subfigures(1, len(envs), squeeze=False, wspace=0.07)

for sf, env in zip(subfigs.flatten(), envs):
    env_label = env.split("/")[-1].replace("-v0", "")
    plot_lineplot_grid(
        fig=sf,
        data=df,
        col=cols,
        hue=hues,
        fixed={"task.env_id": env},
        x_dim="step",
        mean_col="mean",
        plot_err=False,
        log_scale_y=log_scale_y,
        global_legend=False,
        sharey="row",
        row_ylabel=False,
        x_label="Step",
    )
    sf.suptitle(env_label)

for ax in fig.get_axes():
    ax.set_xticks(np.arange(0, 1.1e6, 2e5))

fig.supylabel(metric_label)
create_global_legend(fig, ncol=len(hues.values))
fig.savefig(OUTPUT_DIR / f"{Path(__file__).stem}.png", dpi=300, bbox_inches="tight")
