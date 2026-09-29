"""Figures 5 and 16: critic plasticity against task-normalized score, one scatter point per
run. Figure 5 varies observation noise, figure 16 action noise.

Needs the full paper sweep (see experiments/config/sweep_base.yaml). Normalization uses
the frozen tables in src/noisy_plasticity/analysis/.
"""

from pathlib import Path

from _paths import OUTPUT_DIR
from _paths import RESULTS_ROOT as root
from exputils.data.loading import load_results_dataframe
from exputils.plotting import GridSpec, HueSpec, apply_style, create_global_legend, plot_scatterplot_grid
from matplotlib import pyplot as plt

from noisy_plasticity.analysis.metric_conversions import (
    METHODTOCOLOR,
    RANDOM_BASELINE_SCORES_AS_DF,
    TASK_MEAN_SCORES_AS_DF,
    apply_task_normalization,
    compute_method_name_from_rw_space,
)

apply_style()

metric_return = "eval_episode_return_noisy"
metric_plasticity = "plasticity_critic"
label_plasticity = "Average Plasticity"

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

data = load_results_dataframe(
    root,
    filter=include_filter,
    keep_cols=keep_cols,
    metrics=[metric_return, metric_plasticity],
)


# compute mean plasticity
data[metric_plasticity] = data[metric_plasticity].clip(lower=0)
mean_plasticity = data.groupby("run_id")[metric_plasticity].mean().reset_index()


data["method"] = data.apply(lambda row: compute_method_name_from_rw_space(row), axis=1)


#################### normalize the final return per task
random_baseline_scores = RANDOM_BASELINE_SCORES_AS_DF.drop(columns=["task.observation_noise"])
data = apply_task_normalization(data[data["step"] == 1e6], TASK_MEAN_SCORES_AS_DF, metric_return, random_baseline_scores, overwrite=True)

assert data["run_id"].is_unique
assert mean_plasticity["run_id"].is_unique

data = data.drop(columns=metric_plasticity).set_index("run_id").join(mean_plasticity.set_index("run_id"), how="inner").reset_index()

methods = data["method"].unique().tolist()
methods.sort()
hue_spec = HueSpec("method", methods, colors=[METHODTOCOLOR[method] for method in methods])

n_envs = data["task.env_id"].nunique()
fig = plt.figure(figsize=(5.5, 1.2 * n_envs), constrained_layout=True)
subfig = fig.subfigures(data["task.env_id"].nunique(), 1, squeeze=False)
fig_2 = plt.figure(figsize=(5.5, 1.2 * n_envs), constrained_layout=True)
subfig_2 = fig_2.subfigures(data["task.env_id"].nunique(), 1, squeeze=False)

for env, sf, sf2 in zip(data["task.env_id"].unique(), subfig.flatten(), subfig_2.flatten()):
    env_data = data[data["task.env_id"] == env]

    col_spec = GridSpec("task.observation_noise", observation_noises, [f"observation noise: {noise}" for noise in observation_noises])
    plot_scatterplot_grid(
        data=env_data[env_data["task.action_noise"] == 0.0],
        fig=sf,
        col=col_spec,
        hue=hue_spec,
        x_col=metric_plasticity,
        y_col=metric_return,
        y_label="Normalized Score",
        x_label=label_plasticity,
        regression="across_hue",
        regression_loss="l2",
    )

    col_spec = GridSpec("task.action_noise", action_noises, [f"action noise: {noise}" for noise in action_noises])
    plot_scatterplot_grid(
        data=env_data[env_data["task.observation_noise"] == 0.0],
        fig=sf2,
        col=col_spec,
        hue=hue_spec,
        x_col=metric_plasticity,
        y_col=metric_return,
        y_label="Normalized Score",
        x_label=label_plasticity,
        regression="across_hue",
        regression_loss="l2",
    )
    sf.suptitle(env.split("/")[-1].split("-v")[0])
    sf2.suptitle(env.split("/")[-1].split("-v")[0])

create_global_legend(fig, placement="below")
create_global_legend(fig_2, placement="below")

fig.savefig(OUTPUT_DIR / "fig5_critic_plasticity_vs_normalized_score_onoise.png", dpi=300, bbox_inches="tight")
fig_2.savefig(OUTPUT_DIR / "fig16_critic_plasticity_vs_normalized_score_anoise.png", dpi=300, bbox_inches="tight")
