"""Results directory the figure scripts read from, and the directory they write figures to.

``RESULTS_ROOT`` is ``$NOISY_PLASTICITY_RESULTS`` if set, else ``<repo>/results`` — the same
directory the training entry point writes to (``experiments/run_sac.py`` sets the same default).
The scripts load every run found anywhere below it, so point the variable at the directory
holding the runs you want, e.g. ``results/plastic_jax/optim`` for the paper's sweep.
"""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = Path(os.environ.get("NOISY_PLASTICITY_RESULTS", REPO_ROOT / "results"))

OUTPUT_DIR = REPO_ROOT / "figures" / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
