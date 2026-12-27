"""Build Figure 1, the experimental platform.

Panel a is high-resolution artwork carried over from the thesis defense talk
(5504 x 3072, about 874 effective DPI at the manuscript's text width).

Panels b and c are drawn as vector here. The schematic in the talk exists only
at 1376 x 768, about 218 effective DPI at text width, and two of its printed
counts disagree with the archived quality-control summary (it reads ~29,900
probes and 179,600 spots against an archived 29,184 and 180,880). Every count
below is read from the summary file at run time so the figure cannot drift from
the data again.

The example probe is a real probe taken from the training split, not an
invented sequence.
"""
import os
import sys
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from manuscript_figure_style import (apply_style, save, panel_letter,
                                     TEXT_W, TEAL, SLATE, INK, GREY)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUN = os.path.join(ROOT, "runs", "e2e_2026-12-19", "primase_MT_500_train_data")
SUMMARY = os.path.join(RUN, "preprocessing", "MT_500_processed_pipeline_summary.csv")
SPLIT = os.path.join(RUN, "preprocessing", "splits",
                     "primase_MT_500_train_data.csv")
OUT = os.path.abspath(os.path.join(
    ROOT, "..", "primase_with_cloude", "paper_latex", "figures"))
ART = os.path.join(OUT, "art_primase_recognition.png")

LINKER = "GTCTTGATTCGCTTGACGCTGCTG"     # constant 24-nt tether, identical on all probes


def counts():
    raw = pd.read_csv(SUMMARY, header=None, names=["k", "v", "d"])
    g = {str(r.k).strip(): r.v for _, r in raw.iterrows() if isinstance(r.k, str)}
    return (int(g["Raw Sequences"]), int(g["Aggregated Sequences"]),
            int(g["Filtered Sequences"]), int(g["Removed by Filtering"]))


def example_probe():
    """A real probe with an AGC centre, at the median score of that group."""
    d = pd.read_csv(SPLIT, usecols=["Sequence", "score"])
    s = d[d.Sequence.str[15:18] == "AGC"].sort_values("score")
    q = s.iloc[len(s) // 2].Sequence
    assert len(q) == 30, q
    return q[:15], q[15:18], q[18:]


def fmt(n):
    return format(n, ",")


def panel_artwork(ax):
    ax.imshow(mpimg.imread(ART))
    ax.axis("off")


def panel_layout(ax):
    segs = [("5' flank\n15 nt, variable", 15, SLATE),
            ("centre\n3 nt", 3, TEAL),
            ("3' flank\n12 nt, variable", 12, SLATE),
            ("constant 24-nt linker", 24, GREY)]
    total = sum(s[1] for s in segs)
    x = 0.0
    for name, w, col in segs:
        frac = w / total
        ax.add_patch(Rectangle((x, 0.50), frac, 0.30, facecolor=col,
                               edgecolor=INK, lw=0.9,
                               alpha=0.95 if col is TEAL else 0.55))
        ax.text(x + frac / 2, 0.65, name, ha="center", va="center",
                fontsize=8.0, color="#0f172a", linespacing=1.3)
        x += frac
    ax.text(-0.010, 0.65, "5'", ha="right", va="center", fontsize=9.5,
            fontweight="bold")
    ax.text(1.010, 0.65, "3'", ha="left", va="center", fontsize=9.5,
            fontweight="bold")
    ax.text(15.0 / total, 0.86, "all 64 trinucleotides are represented",
            ha="center", fontsize=7.8, color="#0f766e")

    left, centre, right = example_probe()
    ax.text(0.5, 0.30, "example probe from the library", ha="center",
            fontsize=7.8, color="#475569")
    ax.text(0.5, 0.15, "%s  %s  %s" % (left, centre, right), ha="center",
            va="center", fontsize=8.6, family="monospace")
    ax.text(0.5, 0.01, "+  " + LINKER, ha="center", va="center", fontsize=7.8,
            family="monospace", color="#64748b")
    ax.set_xlim(-0.05, 1.05); ax.set_ylim(-0.06, 0.95)
    ax.axis("off")


def panel_workflow(ax, raw, agg, kept, removed):
    boxes = [("ssDNA array", "%s spots\n%s probes" % (fmt(raw), fmt(agg))),
             ("Incubation", "His-tagged\nDnaG"),
             ("Detection", "anti-His\nAlexa 488"),
             ("Aggregate, QC", "median of\nmedians, then\npercentile filter"),
             ("Retained", "%s probes\n%s removed" % (fmt(kept), fmt(removed)))]
    n, w, gap = len(boxes), 0.176, 0.030
    for i, (title, body) in enumerate(boxes):
        x = i * (w + gap)
        last = i == n - 1
        ax.add_patch(FancyBboxPatch(
            (x, 0.14), w, 0.68,
            boxstyle="round,pad=0.006,rounding_size=0.010",
            facecolor="#ccfbf1" if last else "#f1f5f9",
            edgecolor=INK, lw=0.9))
        ax.text(x + w / 2, 0.735, title, ha="center", va="center",
                fontsize=8.2, fontweight="bold", color="#0f172a")
        ax.text(x + w / 2, 0.42, body, ha="center", va="center",
                fontsize=7.6, color="#1e293b", linespacing=1.5)
        if not last:
            ax.add_patch(FancyArrowPatch(
                (x + w + 0.002, 0.48), (x + w + gap - 0.002, 0.48),
                arrowstyle="-|>", mutation_scale=8, lw=1.0, color=INK))
    ax.set_xlim(-0.008, n * w + (n - 1) * gap + 0.008)
    ax.set_ylim(0.08, 0.86)
    ax.axis("off")


def main():
    apply_style()
    raw, agg, kept, removed = counts()
    fig = plt.figure(figsize=(TEXT_W, 5.05))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.72, 1.05, 1.00],
                          hspace=0.20, left=0.045, right=0.985,
                          top=0.965, bottom=0.015)
    ax0 = fig.add_subplot(gs[0]); panel_artwork(ax0)
    panel_letter(ax0, "a", dx=-0.028, dy=1.00)
    ax1 = fig.add_subplot(gs[1]); panel_layout(ax1)
    panel_letter(ax1, "b", dx=-0.028, dy=1.06)
    ax2 = fig.add_subplot(gs[2]); panel_workflow(ax2, raw, agg, kept, removed)
    panel_letter(ax2, "c", dx=-0.028, dy=1.06)
    save(fig, os.path.join(OUT, "fig1_platform.pdf"))
    print("    QC chain from archive: %s spots -> %s probes -> %s retained (%s removed, %.1f%%)"
          % (fmt(raw), fmt(agg), fmt(kept), fmt(removed), 100.0 * removed / agg))
    l, c, r = example_probe()
    print("    example probe: %s|%s|%s  (%d + %d + %d nt)"
          % (l, c, r, len(l), len(c), len(r)))


if __name__ == "__main__":
    main()
