"""
Shared utilities for the primase analysis pipeline.
"""
import os
import random
import matplotlib.pyplot as plt
import matplotlib
import numpy as np


DEFAULT_SEED = 42


def set_global_seeds(seed: int = DEFAULT_SEED) -> int:
    """
    Set all RNG seeds for reproducibility.

    Seeds Python's `random`, NumPy's global RNG, and `PYTHONHASHSEED`.
    Call this once at the start of every flow entry point (mainClass main()).
    For Optuna and sklearn objects, also pass `seed=seed` / `random_state=seed`
    explicitly at construction.

    Returns the seed used (so callers can log it).
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    return seed


def make_optuna_sampler(seed: int = DEFAULT_SEED):
    """
    Construct a seeded Optuna TPESampler.

    Usage:
        study = optuna.create_study(direction="maximize",
                                    sampler=make_optuna_sampler())
    """
    import optuna
    return optuna.samplers.TPESampler(seed=seed)


# XGBoost parameters that pin every deterministic knob.
# Spread these into any xgb.XGBRegressor() call alongside the tuned
# hyperparameters from OPTIMAL_XGB_PARAMS in mainClass.py.
#
# Reproducibility notes:
#   - tree_method='hist' is the modern deterministic histogram algorithm
#     (CPU and GPU share the same code path in XGBoost >= 2.0).
#   - random_state=42 seeds the row/column subsampling RNG.
#   - On GPU (device='cuda'), atomic-add ordering in CUDA kernels can
#     introduce sub-1e-7 numerical drift across runs on the SAME card.
#     For byte-identical paper results, use CPU (omit device='cuda').
#   - On CPU, n_jobs=1 guarantees strict reproducibility; n_jobs=-1 is
#     faster and reproducible in practice but not guaranteed.
XGB_DETERMINISTIC_DEFAULTS = {
    "tree_method": "hist",
    "random_state": DEFAULT_SEED,
}


def configure_journal_style():
    """
    Set global matplotlib style for journal-quality figures.

    - Font: Arial, no bold anywhere
    - Figure size: A4-compatible (max 7.5 inches wide for single column)
    - DPI: 300 for publication quality
    """
    plt.rcParams.update({
        # Font settings — Arial, no bold
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
        'font.weight': 'normal',
        'font.size': 11,

        # Axes — titles bold, labels normal
        'axes.titleweight': 'bold',
        'axes.labelweight': 'normal',
        'axes.titlesize': 13,
        'axes.labelsize': 12,

        # Figure — A4 compatible (single column ~3.5in, full width ~7.5in)
        'figure.figsize': (7.5, 5.5),
        'figure.dpi': 150,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',

        # Legend
        'legend.fontsize': 10,
        'legend.framealpha': 0.9,

        # Ticks
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,

        # Grid
        'axes.grid': False,
    })
