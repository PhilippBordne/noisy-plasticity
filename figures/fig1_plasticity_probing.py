"""Figure 1: schematic of the plasticity probing task, contrasting a probing dataset
centred on the network's own outputs with one centred on their mean.

Purely illustrative — needs no experiment data.
"""

from pathlib import Path

import numpy as np
from _paths import OUTPUT_DIR
from exputils.plotting import apply_style, create_global_legend
from matplotlib import pyplot as plt

apply_style()

x_low, x_high = -2, 2

intercept = 1.5

n_rows = 1
n_cols = 2


def func(x):
    return x * (x - intercept) * (x + intercept)


np.random.seed(42)
x_function = np.linspace(x_low, x_high, num=101, endpoint=True)
y_function = func(x_function)
x_probe = np.random.uniform(x_low, x_high, size=15)
y_probe = func(x_probe)
y_probe_mean = y_probe.mean()
perturbation = np.sin(np.random.uniform(low=0, high=2 * np.pi, size=x_probe.shape))
perturbation_old = np.sin(10**5 * y_probe)
y_probe_new = y_probe + perturbation
y_probe_old = y_probe_mean + perturbation_old

fig, axes = plt.subplots(
    n_rows, n_cols, figsize=(1.1 * n_cols, 1.1 * n_rows), sharex=True, sharey=True, constrained_layout=True, squeeze=False
)

probing_support_label = "probing task support"
probing_dataset_label = "probing dataset"
function_label = r"$f_\theta$"

axes_flat = axes.flatten()
axes_flat[0].plot(x_function, y_function, label=r"$f_\theta$", color="black")
axes_flat[0].fill_between(x_function, y_function - 1, y_function + 1, color="orange", alpha=0.3, label=probing_support_label)
axes_flat[0].scatter(x_probe, y_probe_new, color="orange", s=0.5, label=probing_dataset_label)
axes_flat[1].plot(x_function, y_function, label=function_label, color="black")
axes_flat[1].scatter(x_probe, y_probe_old, color="orange", s=0.5, label=probing_dataset_label)
axes_flat[1].fill_between(x_function, y_probe_mean - 1, y_probe_mean + 1, color="orange", alpha=0.3, label=probing_support_label)

for i in range(n_cols):
    axes[-1, i].set_xlabel("x")

for j in range(n_rows):
    axes[j, 0].set_ylabel("y")

for ax in axes_flat:
    ax.set_xlim(x_low, x_high)
    ax.set_xticks([])
    ax.set_yticks([])

create_global_legend(fig, ncol=3, columnspacing=0.8, handlelength=0.7, handletextpad=0.2)

fig.savefig(OUTPUT_DIR / f"{Path(__file__).stem}.png", dpi=600, bbox_inches="tight")
