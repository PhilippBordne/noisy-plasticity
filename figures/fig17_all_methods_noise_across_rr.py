"""Figure 17: final noisy evaluation return of all methods across noise levels, resolved
per replay ratio rather than collapsed to the best one.

Needs the full paper sweep (see experiments/config/sweep_base.yaml).
"""

from pathlib import Path
from typing import cast

import matplotlib.pyplot as plt
from _paths import OUTPUT_DIR
from _paths import RESULTS_ROOT as root
from exputils.data.loading import filter_df_by_dict, load_results_dataframe
from exputils.plotting import GridSpec, HueSpec, apply_style, create_global_legend, plot_lineplot_grid
from exputils.plotting.utils import get_colors_for_values
from matplotlib.figure import Figure

from noisy_plasticity.analysis.aggregation import mean_std_by_learn_and_task
from noisy_plasticity.analysis.metric_conversions import compute_method_name_from_rw_space

apply_style()

observation_noises = [0, 2e-2, 5e-2]
action_noises = [0, 2e-1, 3e-1]
replay_ratios = [1, 4, 8]

r_space_types = ["none", "ln"]
reset_types = ["none", "full"]
keep_cols = [
    "task.env_id",
    "task.action_noise",
    "task.observation_noise",
    "learn.r_space.type",
    "learn.w_space.type",
    "learn.reset_type",
    "learn.replay_ratio",
    "seed",
]

include = {
    "task": {"action_noise": action_noises, "observation_noise": observation_noises},
    "learn": {"r_space.type": r_space_types, "reset_type": reset_types, "replay_ratio": [1, 4, 8]},
}

metric = "eval_episode_return_noisy"

data = load_results_dataframe(
    root,
    filter=include,
    keep_cols=keep_cols,
    last_n=1,
    metrics=[metric],
)
data[metric] = data[metric].clip(lower=0.0).dropna()
data = mean_std_by_learn_and_task(data, metric)
data["method"] = data.apply(lambda row: compute_method_name_from_rw_space(row), axis=1)
envs = data["task.env_id"].unique().tolist()
env_labels = [env.replace("dm_control/", "").replace("-v0", "") for env in envs]
methods = data["method"].unique().tolist()
methods.sort()

col = GridSpec("task.env_id", envs, env_labels)
row = GridSpec("method", methods, methods)

fig = plt.figure(figsize=(5.5, 4), constrained_layout=True)
subfigures = fig.subfigures(1, 2, squeeze=False, hspace=0.07)

filters_keys_labels = [
    ({"task.action_noise": 0.0}, "task.observation_noise", observation_noises, "Observation Noise"),
    ({"task.observation_noise": 0.0}, "task.action_noise", action_noises, "Action Noise"),
]

for (t_filter, hue_dim, hue_vals, legend_title), subfig in zip(filters_keys_labels, subfigures.flatten()):
    subfig = cast(Figure, subfig)
    filtered_data = filter_df_by_dict(data, t_filter)
    colors = get_colors_for_values(hue_vals, cmap_name="plasma")
    hue = HueSpec(hue_dim, hue_vals, colors=colors)
    plot_lineplot_grid(
        fig=subfig,
        data=filtered_data,
        col=col,
        hue=hue,
        row=row,
        x_dim="learn.replay_ratio",
        mean_col="mean",
        err_high="std",
        err_low="std",
        sharey=True,
        marker="o",
        y_lims=(0, None),
        sharex=True,
        x_label="Replay Ratio",
        x_label_y=-0.05,
    )

    subfig.gca().set_xticks(replay_ratios)
    create_global_legend(subfig, placement="below", title="Noise Level", spacing=0.05)
fig.supylabel("Episode Return")
fig.savefig(OUTPUT_DIR / f"{Path(__file__).stem}.png", dpi=300, bbox_inches="tight")
