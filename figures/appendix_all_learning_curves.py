"""Appendix figures 8-13: learning curves for every method, environment, noise level and
replay ratio, one figure per (metric, noise type) pair.

Needs the full paper sweep (see experiments/config/sweep_base.yaml).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from _paths import OUTPUT_DIR
from _paths import RESULTS_ROOT as root
from exputils.data.loading import load_results_dataframe
from exputils.plotting import GridSpec, HueSpec, apply_style, create_global_legend, plot_lineplot_grid

from noisy_plasticity.analysis.aggregation import mean_std_by_learn_and_task
from noisy_plasticity.analysis.metric_conversions import METHODTOCOLOR, compute_method_name_from_rw_space

apply_style()

observation_noises = [0, 2e-2, 5e-2]
action_noises = [0, 2e-1, 3e-1]
replay_ratios = [1, 4, 8]
envs = ["dm_control/quadruped-run-v0", "dm_control/walker-run-v0", "dm_control/humanoid-walk-v0"]

r_space_types = ["none", "ln"]
reset_types = ["none", "full"]

include_filter = {
    "task": {"action_noise": action_noises, "observation_noise": observation_noises, "env_id": envs},
    "learn": {
        "r_space.type": r_space_types,
        "w_space.type": "none",
        "reset_type": reset_types,
        "replay_ratio": replay_ratios,
    },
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

metrics = ["eval_episode_return_noisy", "plasticity_critic", "q_max"]
metric_labels = ["Episode Return", "Plasticity Critic", r"$Q_{\max}$"]
log_scales_y = [False, False, True]

# (file suffix, column varied across grid columns, its values, column label, the noise held at zero)
noise_types = [
    ("obs_noise", "task.observation_noise", observation_noises, "obs noise", {"task.action_noise": 0.0}),
    ("action_noise", "task.action_noise", action_noises, "action noise", {"task.observation_noise": 0.0}),
]

data = load_results_dataframe(
    root,
    filter=include_filter,
    keep_cols=keep_cols,
    metrics=metrics,
)

row = GridSpec("learn.replay_ratio", replay_ratios, [f"RR={rr}" for rr in replay_ratios])

for metric, metric_label, log_scale_y in zip(metrics, metric_labels, log_scales_y):
    # aggregate per metric, since metrics are not logged at the same steps
    clipped = data.assign(**{metric: data[metric].clip(lower=0.0)})
    metric_data = mean_std_by_learn_and_task(clipped, metric, drop_na=True)
    metric_data["method"] = metric_data.apply(compute_method_name_from_rw_space, axis=1)

    methods = sorted(metric_data["method"].unique())
    hue = HueSpec("method", methods, methods, colors=[METHODTOCOLOR[method] for method in methods])

    for suffix, noise_col, noise_values, noise_label, fixed in noise_types:
        col = GridSpec(noise_col, noise_values, [f"{noise_label}={noise}" for noise in noise_values])

        fig = plt.figure(figsize=(5.5, 7), constrained_layout=True)
        subfigs = fig.subfigures(len(envs), 1, squeeze=False, wspace=0.07)

        for env, subfig in zip(envs, subfigs.flatten()):
            plot_lineplot_grid(
                data=metric_data,
                fig=subfig,
                row=row,
                col=col,
                hue=hue,
                fixed={**fixed, "task.env_id": env},
                x_dim="step",
                mean_col="mean",
                plot_err=False,
                log_scale_y=log_scale_y,
                sharey="row",
                row_ylabel=True,
                x_label=None,
            )
            subfig.suptitle(env.split("/")[-1].replace("-v0", ""))

        for ax in fig.get_axes():
            ax.set_xticks(np.arange(0, 1.1e6, 2e5))

        fig.supylabel(metric_label)
        fig.supxlabel("Step")
        create_global_legend(fig, ncol=len(methods), spacing=0.003)
        fig.savefig(
            OUTPUT_DIR / f"{Path(__file__).stem}_{metric}_{suffix}.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close(fig)
