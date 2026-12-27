"""Build the two generated panels of the flanking-context main figure.

Panel A: GT dinucleotide frequency (GT only, whole 30-mer) against binding score.
         This is the feature `dinuc_GT` of the baseline feature set.
Panel C: GC-step versus non-GC-step centres within strata of the COMBINED
         GT+TG dinucleotide frequency (whole 30-mer), the quantity used by the
         thesis-defense figure. Tests are two-sided Mann-Whitney with
         Benjamini-Hochberg correction across the four strata.

The two panels use different quantities on purpose; the captions say so.
Nothing here refits a model or touches the reserved split.
"""
import os
import numpy as np
import pandas as pd
import scipy.stats as ss
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from statsmodels.stats.multitest import multipletests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN = os.path.join(
    ROOT, "runs", "e2e_2026-12-19", "primase_MT_500_train_data",
    "preprocessing", "splits", "primase_MT_500_train_data.csv")
OUTDIR = os.path.abspath(os.path.join(
    ROOT, "..", "primase_with_cloude", "paper_latex", "figures"))

TEAL, SLATE, INK = "#0d9488", "#94a3b8", "#1e293b"
CUTS = [-0.01, 0.10, 0.18, 0.28, 1.0]
LEVELS = ["lowest", "low", "medium", "high"]


def gt_only(seq):
    return sum(seq[i:i + 2] == "GT" for i in range(len(seq) - 1)) / (len(seq) - 1)


def gt_tg(seq):
    return sum(seq[i:i + 2] in ("GT", "TG")
               for i in range(len(seq) - 1)) / (len(seq) - 1)


def load():
    df = pd.read_csv(TRAIN, usecols=["Sequence", "score"])
    df["gt_only"] = df.Sequence.apply(gt_only)
    df["gt_tg"] = df.Sequence.apply(gt_tg)
    df["gc_centre"] = df.Sequence.str[15:18].str.contains("GC")
    df["lvl"] = pd.cut(df.gt_tg, CUTS, labels=LEVELS)
    return df


def panel_a(df):
    r, p = ss.pearsonr(df.gt_only, df.score)
    fig, ax = plt.subplots(figsize=(5.4, 4.6), dpi=300)
    ax.hexbin(df.gt_only, df.score, gridsize=38, cmap="Blues",
              mincnt=1, linewidths=0.0)
    xs = np.array(sorted(df.gt_only.unique()))
    b, a = np.polyfit(df.gt_only, df.score, 1)
    ax.plot(xs, a + b * xs, color="#b91c1c", lw=2.0)
    ax.set_xlabel("GT dinucleotide frequency\n(5'-GT-3' only, whole 30-mer)",
                  fontsize=11, color=INK)
    ax.set_ylabel("PBM binding score", fontsize=11, color=INK)
    ax.set_title("Binding against GT dinucleotide frequency",
                 fontsize=12, color=INK, weight="bold")
    ax.text(0.03, 0.95, f"Pearson r = {r:.3f}\nn = {len(df):,} probes",
            transform=ax.transAxes, va="top", fontsize=10, color=INK,
            bbox=dict(fc="#fffbeb", ec="#d6d3d1", lw=0.8))
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    out = os.path.join(OUTDIR, "fig_flank_gt_correlation.png")
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    print(f"Panel A: r={r:.4f} p={p:.3e} n={len(df)} -> {out}")
    return r


def panel_c(df):
    gc_d, non_d, rows = [], [], []
    for L in LEVELS:
        g = df[df.lvl == L]
        a = g.loc[g.gc_centre, "score"].values
        b = g.loc[~g.gc_centre, "score"].values
        rows.append((L, len(a), len(b), np.median(a), np.median(b),
                     ss.mannwhitneyu(a, b, alternative="two-sided")[1]))
        gc_d.append(a)
        non_d.append(b)
    q = multipletests([r[5] for r in rows], method="fdr_bh")[1]

    def star(v):
        return ("***" if v < 1e-3 else "**" if v < 1e-2
                else "*" if v < 0.05 else "n.s.")

    fig, ax = plt.subplots(figsize=(8.6, 4.6), dpi=300)
    x = np.arange(len(LEVELS))
    w = 0.34
    for data, off, col in ((non_d, -w / 2, SLATE), (gc_d, w / 2, TEAL)):
        bp = ax.boxplot(data, positions=x + off, widths=w * 0.92,
                        patch_artist=True, showfliers=False,
                        medianprops=dict(color="white", lw=1.6))
        for box in bp["boxes"]:
            box.set(facecolor=col, edgecolor=INK, lw=0.8)
        for part in ("whiskers", "caps"):
            for ln in bp[part]:
                ln.set(color=INK, lw=0.8)
    for i, qv in enumerate(q):
        ax.plot([i - w / 2, i + w / 2], [1.07, 1.07], color=INK, lw=1.0)
        ax.text(i, 1.085, star(qv), ha="center", fontsize=11,
                color=INK, weight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{L}\nGT+TG" for L in LEVELS], fontsize=11, color=INK)
    ax.set_ylabel("PBM binding score", fontsize=11, color=INK)
    ax.set_xlabel("Stratum of combined GT+TG dinucleotide frequency "
                  "(whole 30-mer)", fontsize=11, color=INK)
    ax.set_title("Central GC step within strata of GT+TG dinucleotide "
                 "frequency", fontsize=12, color=INK, weight="bold")
    ax.set_ylim(0, 1.16)
    handles = [plt.Rectangle((0, 0), 1, 1, fc=SLATE, ec=INK),
               plt.Rectangle((0, 0), 1, 1, fc=TEAL, ec=INK)]
    ax.legend(handles, ["non-GC-step centre", "GC-step centre"],
              loc="lower right", frameon=False, fontsize=10)
    ax.text(0.5, -0.30,
            "Two-sided Mann-Whitney, Benjamini-Hochberg corrected across the "
            "four strata.  *** q < 0.001;  ** q < 0.01;  n.s. = not significant",
            transform=ax.transAxes, ha="center", fontsize=9, color="#64748b")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    out = os.path.join(OUTDIR, "fig_flank_stratified_box.png")
    fig.savefig(out, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"Panel C -> {out}")
    for (L, na, nb, ma, mb, p), qv in zip(rows, q):
        print(f"  {L:<7} nGC={na:<5d} nNon={nb:<5d} medGC={ma:.3f} "
              f"medNon={mb:.3f} p={p:.3e} q={qv:.3e}")


if __name__ == "__main__":
    d = load()
    panel_a(d)
    panel_c(d)
