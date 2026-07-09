#!/usr/bin/env python3
"""Median-per-center nucleotide composition plot for RL-generated sequences.

The original sequence-generation composition panel drew one stacked bar per
generated *sequence*, so centers that were sampled many times (e.g. TGT for T7)
appeared as many near-identical bars. This script collapses those repeats:
for each generation method and each central trinucleotide it draws ONE bar whose
height is the per-nucleotide MEDIAN composition across all sequences sharing that
center, giving one clean bar per center per method.

Input : results/<primase>/sequence_generation/all_generation_results.csv
        (columns: method, center, type, sequence, initial_score, final_score, ...)
Output: a stacked-bar PNG (+ JPG) grouped by the four generation methods, with
        dashed separators and method labels above each group.

By default only the maximize ("high-binding") centers are shown (the recovered
recognizers), ordered by overall median final_score so the strongest center is
first and the order is consistent across all four method groups.

Note on medians: the median of each nucleotide is taken independently across the
sequences of a center, so the four medians need not sum to exactly 100%. The four
values are renormalized to 100% so each stacked bar is full; the difference from
the raw medians is sub-percent for these tight compositions. Use --stat mean to
plot means instead (means sum to 100% exactly).

Usage:
    python scripts/plot_median_center_composition.py \
        --csv  results/primase_T7_700_new_train_data/sequence_generation/all_generation_results.csv \
        --out  results/primase_T7_700_new_train_data/sequence_generation/median_center_composition.png \
        --title "Bacteriophage T7 primase" --stat median --centers maximize
"""
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# Method display order + labels (left to right), matching the paper panel.
METHOD_ORDER = ["greedy_rl", "boltzmann_rl", "genetic_algorithm", "knowledge_based"]
METHOD_LABELS = {
    "greedy_rl": "Greedy",
    "boltzmann_rl": "Boltzmann",
    "genetic_algorithm": "Genetic",
    "knowledge_based": "Knowledge",
}
NUC_COLORS = {"A": "#E53935", "C": "#1E88E5", "G": "#43A047", "T": "#FDD835"}


def composition_percent(seq):
    """Return dict of A/C/G/T percentages for one sequence."""
    seq = str(seq).upper()
    total = sum(seq.count(n) for n in "ACGT")
    if total == 0:
        return {n: 0.0 for n in "ACGT"}
    return {n: seq.count(n) / total * 100.0 for n in "ACGT"}


def aggregate(df, stat="median"):
    """Per (method, center) aggregated composition. Returns long DataFrame with
    columns method, center, A, C, G, T (summing to 100) and n (n sequences)."""
    comp = pd.DataFrame([composition_percent(s) for s in df["sequence"]], index=df.index)
    comp[["method", "center"]] = df[["method", "center"]]
    agg_fn = "median" if stat == "median" else "mean"
    grouped = comp.groupby(["method", "center"])
    out = grouped[["A", "C", "G", "T"]].agg(agg_fn)
    counts = grouped.size().rename("n")
    # Renormalize the four aggregated values to 100% so stacked bars are full.
    row_sum = out[["A", "C", "G", "T"]].sum(axis=1)
    out = out.div(row_sum, axis=0) * 100.0
    return out.join(counts).reset_index()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", required=True, help="all_generation_results.csv path")
    ap.add_argument("--out", required=True, help="output PNG path (JPG saved alongside)")
    ap.add_argument("--title", default="", help="primase label for the title")
    ap.add_argument("--no-title", action="store_true",
                    help="omit the title (for use as a sub-panel under a figure caption)")
    ap.add_argument("--stat", choices=["median", "mean"], default="median")
    ap.add_argument(
        "--centers",
        choices=["maximize", "minimize", "all"],
        default="maximize",
        help="which generated centers to display",
    )
    ap.add_argument(
        "--order",
        choices=["initial_score", "final_score", "alpha"],
        default="initial_score",
        help="bar order within each method: by intrinsic center strength "
        "(initial_score, default -- puts the strongest recognition center first), "
        "by RL flanking-optimized score (final_score), or alphabetical",
    )
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    if "type" in df.columns and args.centers != "all":
        df = df[df["type"].str.lower() == args.centers].copy()
    if df.empty:
        raise SystemExit(f"No rows for centers={args.centers} in {args.csv}")

    agg = aggregate(df, stat=args.stat)

    # Consistent center order across methods. Default = intrinsic center strength
    # (median initial_score, before RL optimizes flanks), so the strongest
    # recognition center (e.g. GTC for T7) leads; this matches the EDA center
    # ranking and the validation narrative.
    if args.order == "alpha" or args.order not in df.columns:
        center_order = sorted(agg["center"].unique())
    else:
        center_rank = (
            df.groupby("center")[args.order].median().sort_values(ascending=False)
        )
        center_order = list(center_rank.index)

    methods = [m for m in METHOD_ORDER if m in agg["method"].unique()]

    # Build bar positions: each method block is the centers in center_order, with
    # a gap between method blocks.
    fig, ax = plt.subplots(figsize=(13, 6))
    x = 0.0
    gap = 1.2
    xticks, xlabels = [], []
    block_spans = []  # (method, x_start, x_end)
    for mi, method in enumerate(methods):
        sub = agg[agg["method"] == method].set_index("center")
        present = [c for c in center_order if c in sub.index]
        x_start = x
        for c in present:
            bottom = 0.0
            for nuc in "ACGT":
                ax.bar(x, sub.loc[c, nuc], bottom=bottom, width=0.8,
                       color=NUC_COLORS[nuc], edgecolor="white", linewidth=0.3)
                bottom += sub.loc[c, nuc]
            xticks.append(x)
            xlabels.append(c)
            x += 1.0
        x_end = x - 1.0
        block_spans.append((method, x_start, x_end))
        x += gap  # gap before next method block

    # Dashed separators between method blocks + method labels above.
    ymax = 100
    for mi, (method, xs, xe) in enumerate(block_spans):
        if mi > 0:
            sep = xs - gap / 2.0
            ax.axvline(sep, color="0.6", linestyle="--", linewidth=1.0)
        ax.text((xs + xe) / 2.0, ymax + 6, METHOD_LABELS.get(method, method),
                ha="center", va="bottom", fontsize=13, fontweight="bold")

    ax.set_xticks(xticks)
    ax.set_xticklabels(xlabels, fontsize=9, rotation=0)
    ax.set_ylabel("Nucleotide %", fontsize=12)
    ax.set_ylim(0, ymax + 14)
    ax.set_yticks(range(0, 101, 20))
    ax.set_xlim(-1, x)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    if not args.no_title:
        title = f"{args.title} — RL-generated sequence composition ({args.stat} per center)"
        ax.set_title(title.strip(" —"), fontsize=13, pad=28)

    legend_handles = [Patch(facecolor=NUC_COLORS[n], label=n) for n in "ACGT"]
    ax.legend(handles=legend_handles, title="Nucleotide", loc="center left",
              bbox_to_anchor=(1.01, 0.5), frameon=False)

    plt.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    plt.savefig(args.out, dpi=300, bbox_inches="tight")
    jpg = os.path.splitext(args.out)[0] + ".jpg"
    plt.savefig(jpg, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {args.out}")
    print(f"Saved: {jpg}")
    # Brief summary
    for method in methods:
        sub = agg[agg["method"] == method]
        gt = (sub["G"] + sub["T"]).mean()
        print(f"  {METHOD_LABELS.get(method, method):10s}: "
              f"{len(sub)} centers, mean G+T = {gt:.1f}%")


if __name__ == "__main__":
    main()
