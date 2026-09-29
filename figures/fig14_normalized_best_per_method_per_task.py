"""Figure 14: task-normalized score of each method at its best replay ratio, per task and
noise level.

Needs the full paper sweep (see experiments/config/sweep_base.yaml). Normalization uses
the frozen tables in src/noisy_plasticity/analysis/.
"""

from pathlib import Path

from _paths import OUTPUT_DIR
from _paths import RESULTS_ROOT as root
from exputils.data.loading import load_results_dataframe
from exputils.plotting import GridSpec, HueSpec, apply_style, create_global_legend, plot_lineplot_grid
from matplotlib import pyplot as plt
from matplotlib.ticker import MultipleLocator

from noisy_plasticity.analysis.aggregation import mean_std_by_learn_and_task
from noisy_plasticity.analysis.metric_conversions import (
    METHODTOCOLOR,
    RANDOM_BASELINE_SCORES_AS_DF,
    TASK_MEAN_SCORES_AS_DF,
    apply_task_normalization,
    compute_method_name_from_rw_space,
)

apply_style()

observation_noises = [0, 2e-2, 5e-2]
action_noises = [0, 0.2, 0.3]
replay_ratios = [1, 4, 8]

include = {
    "task": {"action_noise": action_noises, "observation_noise": observation_noises},
    "learn": {"replay_ratio": replay_ratios},
}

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

metric = "eval_episode_return_noisy"
selection_metric = "train_episode_return"

data = load_results_dataframe(
    root,
    filter=include,
    keep_cols=keep_cols,
    metrics=[metric, selection_metric],
    last_n=1,
)
data.dropna(subset=metric, inplace=True)

data["method"] = data.apply(lambda row: compute_method_name_from_rw_space(row), axis=1)

random_baseline_scores = RANDOM_BASELINE_SCORES_AS_DF.drop(columns=["task.observation_noise"])

#################### filter for best replay ratio per method, task and noise level
mean_train_scores = mean_std_by_learn_and_task(data, selection_metric)
mean_train_scores["method"] = mean_train_scores.apply(lambda row: compute_method_name_from_rw_space(row), axis=1)
idx = mean_train_scores.groupby(["method", "task.env_id", "task.observation_noise", "task.action_noise"])["mean"].idxmax()
best_filtered_replay_ratios = mean_train_scores.loc[
    idx, ["method", "task.env_id", "task.observation_noise", "learn.replay_ratio", "task.action_noise"]
]
data = data.merge(
    best_filtered_replay_ratios,
    on=["method", "task.env_id", "task.observation_noise", "learn.replay_ratio", "task.action_noise"],
    how="inner",
)
data.drop(columns=["learn.replay_ratio"], inplace=True)

##################
data = apply_task_normalization(data, TASK_MEAN_SCORES_AS_DF, metric, random_baseline_scores, overwrite=True)
data = (
    data.groupby(["method", "task.env_id", "task.observation_noise", "task.action_noise"])[metric].agg(mean="mean", std="std").reset_index()
)

methods = data["method"].unique().tolist()
methods.sort()
method_labels = methods

data["task.env_id"] = data["task.env_id"].apply(lambda x: x.split("/")[-1].replace("-v0", ""))
envs = data["task.env_id"].unique().tolist()

col_spec = GridSpec("task.env_id", envs, envs)
hue_spec = HueSpec("method", methods, labels=method_labels, colors=[METHODTOCOLOR[method] for method in methods])

width = 5.5
height = 1.3
x_label_y = -0.05

superfig = plt.figure(figsize=(width, height), constrained_layout=True)
fig, fig_2 = superfig.subfigures(1, 2, wspace=0.07)

plot_lineplot_grid(
    data=data[data["task.action_noise"] == 0.0],
    fig=fig,
    col=col_spec,
    hue=hue_spec,
    mean_col="mean",
    err_low="std",
    err_high="std",
    x_dim="task.observation_noise",
    x_label="Observation Noise",
    marker="o",
    plot_err=False,
    x_label_y=x_label_y,
)
for ax in fig.get_axes():
    ax.set_xticks(data["task.observation_noise"].unique().tolist())

plot_lineplot_grid(
    data=data[data["task.observation_noise"] == 0.0],
    fig=fig_2,
    col=col_spec,
    hue=hue_spec,
    mean_col="mean",
    err_low="std",
    err_high="std",
    x_dim="task.action_noise",
    x_label="Action Noise",
    marker="o",
    plot_err=False,
    x_label_y=x_label_y,
)
for ax in fig_2.get_axes():
    ax.set_xticks(data["task.action_noise"].unique().tolist())

fig.supylabel("Normalized Score")
create_global_legend(superfig, ncol=len(hue_spec.values))


for ax in [fig.get_axes()[0], fig_2.get_axes()[0]]:
    ax.yaxis.set_major_locator(MultipleLocator(0.25))


superfig.savefig(OUTPUT_DIR / f"{Path(__file__).stem}.png", dpi=300, bbox_inches="tight")
