"""Generate the all-64 central-trinucleotide heatmap (Supplementary figure).

Plots every one of the 64 central trinucleotides ranked by mean binding score
(high to low, top to bottom), with each row coloured by mean binding (blue =
low, red = high) and annotated with the mean, standard deviation, and probe
count. GC-step trinucleotides (AGC, GCA, GCC, GCT, TGC) occupy the top rows.

Reads the precomputed per-center EDA statistics
(primase_MT_results_eda_centers.csv) so the figure is exactly consistent with
the values reported in the paper (e.g. AGC mean = 0.615, n = 221).

Run:    python scripts/generate_center_trinuc_heatmap.py [output.png]
Output: docs/fig_center_trinuc_all64.png (or the path given)
"""

import os
import sys
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "primase_MT_results_eda_centers.csv")


def has_gc_step(tri):
    return any(tri[i:i+2] in ("GC", "CG") for i in range(len(tri) - 1))


def main(out_path):
    df = pd.read_csv(SRC).sort_values("mean_score", ascending=False).reset_index(drop=True)
    n = len(df)
    vals = df["mean_score"].values.reshape(-1, 1)

    fig, ax = plt.subplots(figsize=(6.2, 0.22 * n + 0.8))
    im = ax.imshow(vals, cmap="RdBu_r", aspect="auto",
                   vmin=vals.min(), vmax=vals.max())

    ax.set_yticks(range(n))
    ax.set_yticklabels(
        [f"{c}{'*' if has_gc_step(c) else ''}" for c in df["center"]],
        fontsize=7, fontfamily="monospace")
    ax.set_xticks([])

    # annotate each row: mean | sd | n
    for i in range(n):
        ax.text(0.0, i,
                f"{df.mean_score[i]:.3f}   sd {df.std_score[i]:.2f}   n {int(df.n_sequences[i])}",
                ha="center", va="center", fontsize=6,
                color="white" if abs(df.mean_score[i] - vals.mean()) > 0.06 else "black")

    ax.set_title("All 64 central trinucleotides ranked by mean binding\n"
                 "(GC-step centres, marked *, occupy the top rows)", fontsize=9)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Mean binding score", fontsize=8)
    cbar.ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    print(f"Wrote {out_path}")
    print("Top 5:", list(df.center[:5]), "| AGC mean =",
          round(float(df.loc[df.center == 'AGC', 'mean_score'].iloc[0]), 3))


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "docs", "fig_center_trinuc_all64.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    main(out)
