"""
Shared utilities for the primase analysis pipeline.
"""
import matplotlib.pyplot as plt
import matplotlib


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
