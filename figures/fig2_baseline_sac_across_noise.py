"""Figure 2: final noisy evaluation return of plain SAC (no layer norm, no resets,
replay ratio 1) as a function of observation and action noise, one column per environment.

Needs the full paper sweep (see experiments/config/sweep_base.yaml).
"""

from pathlib import Path
from typing import cast

import matplotlib.pyplot as plt
from _paths import OUTPUT_DIR
from _paths import RESULTS_ROOT as root
from exputils.data import filter_df_by_dict, load_results_dataframe
from exputils.plotting import GridSpec, HueSpec, apply_style, create_global_legend, plot_lineplot_grid
from matplotlib.figure import Figure

from noisy_plasticity.analysis.aggregation import mean_std_by_learn_and_task
from noisy_plasticity.analysis.metric_conversions import METHODTOCOLOR, compute_method_name_from_rw_space

apply_style()

print(root)
observation_noises = [0, 2e-2, 5e-2]
action_noises = [0, 2e-1, 3e-1]

r_space_types = ["none"]
reset_types = ["none"]
keep_cols = [
    "seed",
    "task.env_id",
    "task.action_noise",
    "task.observation_noise",
    "learn.reset_type",
    "learn.w_space.type",
    "learn.r_space.type",
]

config_filter = {
    "task": {"action_noise": action_noises, "observation_noise": observation_noises},
    "learn": {"r_space.type": r_space_types, "reset_type": reset_types, "replay_ratio": 1},
}

metric = "eval_episode_return_noisy"

data = load_results_dataframe(
    root,
    filter=config_filter,
    keep_cols=keep_cols,
    last_n=1,
    metrics=[metric],
)
data[metric] = data[metric].clip(lower=0.0).dropna()
data = mean_std_by_learn_and_task(data, metric)
data["method"] = data.apply(lambda row: compute_method_name_from_rw_space(row), axis=1)
envs = data["task.env_id"].unique().tolist()
env_labels = [env.replace("dm_control/", "").replace("-v0", "") for env in envs]
col = GridSpec("task.env_id", envs, env_labels)
hue = HueSpec("method", data["method"].unique().tolist(), colors=[METHODTOCOLOR[m] for m in data["method"].unique()])

fig = plt.figure(figsize=(5.5, 1), constrained_layout=True)
subfigures = fig.subfigures(1, 2, squeeze=False, hspace=0.07)

filters_keys_labels = [
    ({"task.action_noise": 0.0}, "task.observation_noise", "Observation Noise"),
    ({"task.observation_noise": 0.0}, "task.action_noise", "Action Noise"),
]

for (t_filter, x_dim, x_label), subfig in zip(filters_keys_labels, subfigures.flatten()):
    subfig = cast(Figure, subfig)
    filtered_data = filter_df_by_dict(data, t_filter)
    plot_lineplot_grid(
        fig=subfig,
        data=filtered_data,
        col=col,
        hue=hue,
        x_dim=x_dim,
        mean_col="mean",
        err_high="std",
        err_low="std",
        sharey=True,
        marker="o",
        y_lims=(0, None),
        sharex=True,
        x_label=x_label,
        x_label_y=-0.05,
    )
    for ax in subfig.get_axes():
        ax.title.set_fontweight("bold")

    subfig.gca().set_xticks(filtered_data[x_dim].unique())

fig.supylabel("Episode Return")
create_global_legend(fig, placement="below")
fig.savefig(OUTPUT_DIR / f"{Path(__file__).stem}_{metric}.png", dpi=300, bbox_inches="tight")
