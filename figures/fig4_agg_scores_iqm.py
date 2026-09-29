"""Figure 4: rliable IQM of the task-normalized score per method and noise level, with
stratified bootstrap confidence intervals.

Needs the full paper sweep (see experiments/config/sweep_base.yaml). Normalization uses
the frozen tables in src/noisy_plasticity/analysis/. rliable (Apache 2.0):
https://github.com/google-research/rliable
"""

from pathlib import Path

import numpy as np
import pandas as pd
from _paths import OUTPUT_DIR
from _paths import RESULTS_ROOT as root
from exputils.data.loading import load_results_dataframe
from exputils.plotting import GridSpec, HueSpec, apply_style, plot_barplot_grid
from matplotlib import pyplot as plt
from rliable.library import get_interval_estimates
from rliable.metrics import aggregate_iqm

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

include_filter = {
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
    filter=include_filter,
    keep_cols=keep_cols,
    metrics=[metric, selection_metric],
    last_n=1,
)

data["method"] = data.apply(lambda row: compute_method_name_from_rw_space(row), axis=1)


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

################## task normalization by the mean score of all methods evaluated on that task
random_baseline_scores = RANDOM_BASELINE_SCORES_AS_DF.drop(columns=["task.observation_noise"])
data = apply_task_normalization(data, TASK_MEAN_SCORES_AS_DF, metric, random_baseline_scores, overwrite=True)

noise_groups = data.groupby(["task.observation_noise", "task.action_noise"])
aggregated_rows = []

# The confidence intervals below come from a stratified bootstrap. rliable's
# StratifiedBootstrap.update_indices draws from the global numpy RNG and ignores the
# random_state argument of get_interval_estimates, so seed globally to keep this figure
# reproducible. The IQM point estimates are unaffected either way.
np.random.seed(0)


for (o_noise, a_noise), noise_df in noise_groups:
    tasks = sorted(noise_df["task.env_id"].unique())
    seeds = sorted(noise_df["seed"].unique())
    methods = sorted(noise_df["method"].unique())

    # Build score_dict to pass to rliable: method -> (num_runs x num_tasks) array
    score_dict = {}
    for method in methods:
        method_df = noise_df[noise_df["method"] == method]
        score_matrix = np.full((len(seeds), len(tasks)), np.nan)
        for i, seed in enumerate(seeds):
            for j, task in enumerate(tasks):
                vals = method_df[(method_df["seed"] == seed) & (method_df["task.env_id"] == task)][metric].values
                if len(vals) > 0:
                    score_matrix[i, j] = vals[0]
        score_dict[method] = score_matrix

    point_estimates, interval_estimates = get_interval_estimates(
        score_dict,
        lambda x: np.array([aggregate_iqm(x)]),
        task_bootstrap=False,  # do stratified bootstrap
        reps=5000,
        confidence_interval_size=0.95,
    )

    # Build dataframe for plotting
    for method in methods:
        aggregated_rows.append(
            {
                "method": method,
                "task.observation_noise": o_noise,
                "task.action_noise": a_noise,
                "center": point_estimates[method],
                "lower": interval_estimates[method][0],
                "upper": interval_estimates[method][1],
            }
        )

aggregated = pd.DataFrame(aggregated_rows)

methods = aggregated["method"].unique().tolist()
methods.sort()
method_labels = methods
hue_spec = HueSpec("method", methods, labels=method_labels, colors=[METHODTOCOLOR[method] for method in methods])

width = 5.5
height = 1.8
tick_rotation = 90
supfig = plt.figure(figsize=(width, height), constrained_layout=True)
fig, fig_2 = supfig.subfigures(1, 2, wspace=0.07)


# barplot for observation noise
col_spec = GridSpec("task.observation_noise", observation_noises, [f"obs noise: {noise}" for noise in observation_noises])
plot_barplot_grid(
    data=aggregated[aggregated["task.action_noise"] == 0.0],
    fig=fig,
    col=col_spec,
    hue=hue_spec,
    point_col="center",
    low_col="lower",
    high_col="upper",
    y_label=None,
    share_value_axis=True,
    orientation="vertical",
    rotate_ticks=tick_rotation,
    val_margin=0.03,
)
for ax in [fig.get_axes()[0]]:
    ax.set_yticks([0.8, 1.0, 1.2])


# barplot for action noise
col_spec_2 = GridSpec("task.action_noise", action_noises, [f"action noise: {noise}" for noise in action_noises])

plot_barplot_grid(
    data=aggregated[aggregated["task.observation_noise"] == 0.0],
    fig=fig_2,
    col=col_spec_2,
    hue=hue_spec,
    point_col="center",
    low_col="lower",
    high_col="upper",
    y_label=None,
    share_value_axis=True,
    orientation="vertical",
    rotate_ticks=tick_rotation,
    val_margin=0.03,
)

for ax in fig.get_axes() + fig_2.get_axes():
    ax.grid(False)
    ax.plot(ax.get_xlim(), [1, 1], "k--")

for ax in [fig_2.get_axes()[0]]:
    ax.set_yticks([0.8, 1.0, 1.2])


supfig.supylabel("Agg. Normalized Score")
supfig.savefig(OUTPUT_DIR / f"{Path(__file__).stem}.png", dpi=300, bbox_inches="tight")
