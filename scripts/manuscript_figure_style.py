"""Shared publication style for the manuscript figures.

Every figure is drawn at the manuscript's text width so that a point size set
here is the same point size on the printed page. The manuscript uses A4 with
2.5 cm margins, which leaves a 16 cm (6.3 in) text block; figures are therefore
included with `width=\\textwidth` and no scaling. Scaling a figure in LaTeX
would silently shrink the type below the sizes set here.

Output is vector PDF with embedded TrueType fonts (pdf.fonttype 42), so there
is no raster resolution to worry about for plotted panels.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TEXT_W = 6.3          # inches; the manuscript text block

# Palette. Teal carries the signal of interest, slate the comparison group,
# red the fitted trend or the highlighted item, ink the lettering.
TEAL = "#0d9488"
SLATE = "#94a3b8"
RED = "#b91c1c"
INK = "#1e293b"
AMBER = "#d97706"
GREY = "#cbd5e1"


def apply_style():
    plt.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 9.0,
        "axes.labelsize": 9.5,
        "axes.titlesize": 10.0,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    })


def panel_letter(ax, letter, dx=-0.085, dy=1.045):
    """Place a bold panel letter outside the axes, consistently across figures."""
    ax.text(dx, dy, letter, transform=ax.transAxes,
            fontsize=11, fontweight="bold", va="top", ha="left", color="#000000")


def save(fig, path):
    fig.savefig(path, format="pdf")
    plt.close(fig)
    print("  wrote %s" % path)
