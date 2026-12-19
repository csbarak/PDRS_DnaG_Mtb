"""
Direct GC-centre signal figure (Supplementary Fig. s_gc_center_signal; also the
violin on the defense deck's "Signal 1" slide).

Regenerates the figure under the STRICT definition of a GC step and adds the
CG-step group as an internal control.

WHY THE STRICT DEFINITION (changed 2026-07-15):
The earlier figure pooled "any G-C or C-G adjacent dinucleotide" (14 trinucleotides,
n=3,227). But 5'-GC-3' and 5'-CG-3' are DIFFERENT dinucleotide steps with different
Olson-1998 stacking geometry, and the paper's mechanistic argument (Roll/Twist/Slide/
stacking energy of the GC step vs the AA step) applies only to 5'-GC-3'. Pooling them
diluted the effect by roughly half:
    strict GC (8 trinuc) : +11.3%, MWU p ~ 2.5e-24, Cohen's d ~ 0.26
    pooled GC|CG (14)    : +6.4%,  MWU p ~ 2.4e-13, Cohen's d ~ 0.15
    CG only (6 trinuc)   : ~0%,    not significant
CG steps carry no binding signal. Because CG has the same base composition as GC but
different stacking geometry, the CG group is a control that separates the stacking-
geometry explanation from a plain G+C-content explanation. It is plotted as its own
group rather than being hidden inside the "GC step" group.

Centre = Sequence[15:18] (pipeline definition, src/analysis/sequence_analyzer.py).
All statistics are computed here, not hardcoded.

Output: primase_with_cloude/paper_latex/figures/fig_s_gc_center_signal.png
Run:    python3 scripts/make_gc_center_signal_figure.py
"""
import os
import numpy as np
import pandas as pd
from scipy import stats as ss
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "primase_MT_500_train_data.csv")
OUT = os.path.abspath(os.path.join(
    HERE, "..", "..", "primase_with_cloude", "paper_latex", "figures",
    "fig_s_gc_center_signal.png"))

CENTER_START, CENTER_END = 15, 18
BLUE, ORANGE, GRAY = "#9ecae1", "#fdae6b", "#c9c9c9"
DARK = "#8c2d04"


def cohens_d(a, b):
    sd = np.sqrt(((len(a) - 1) * a.var() + (len(b) - 1) * b.var()) /
                 (len(a) + len(b) - 2))
    return (a.mean() - b.mean()) / sd


def main():
    df = pd.read_csv(DATA, usecols=["Sequence", "score"])
    df["center"] = df["Sequence"].str[CENTER_START:CENTER_END]

    has_gc = df["center"].str.contains("GC")
    has_cg = df["center"].str.contains("CG") & ~has_gc

    groups = {
        "gc": df.loc[has_gc, "score"],
        "cg": df.loc[has_cg, "score"],
        "no": df.loc[~has_gc & ~has_cg, "score"],
    }
    trinuc = {
        "gc": sorted(df.loc[has_gc, "center"].unique()),
        "cg": sorted(df.loc[has_cg, "center"].unique()),
        "no": sorted(df.loc[~has_gc & ~has_cg, "center"].unique()),
    }

    # GC vs neither  (the claim) and CG vs neither  (the control)
    p_gc = ss.mannwhitneyu(groups["gc"], groups["no"], alternative="two-sided")[1]
    p_cg = ss.mannwhitneyu(groups["cg"], groups["no"], alternative="two-sided")[1]
    d_gc = cohens_d(groups["gc"], groups["no"])
    d_cg = cohens_d(groups["cg"], groups["no"])
    delta_gc = groups["gc"].mean() - groups["no"].mean()
    delta_cg = groups["cg"].mean() - groups["no"].mean()
    pct_gc = 100 * delta_gc / groups["no"].mean()
    pct_cg = 100 * delta_cg / groups["no"].mean()

    order = ["gc", "cg", "no"]
    data = [groups[k].values for k in order]
    colors = [BLUE, ORANGE, GRAY]

    fig, ax = plt.subplots(figsize=(7.4, 5.4), dpi=180)
    parts = ax.violinplot(data, positions=[1, 2, 3], widths=0.82,
                          showmeans=False, showmedians=False, showextrema=False)
    for body, c in zip(parts["bodies"], colors):
        body.set_facecolor(c)
        body.set_edgecolor("#4a4a4a")
        body.set_alpha(0.75)
        body.set_linewidth(0.8)

    bp = ax.boxplot(data, positions=[1, 2, 3], widths=0.17, patch_artist=True,
                    showfliers=False, zorder=3)
    for patch in bp["boxes"]:
        patch.set_facecolor("white")
        patch.set_edgecolor("black")
        patch.set_linewidth(1.0)
    for med in bp["medians"]:
        med.set_color("black")
        med.set_linewidth(1.4)

    for i, k in enumerate(order, start=1):
        ax.plot(i, groups[k].mean(), marker="D", color=DARK, markersize=7,
                markeredgecolor="black", markeredgewidth=0.5, zorder=5,
                label="Mean" if i == 1 else None)

    # significance brackets: GC vs neither, and the CG control vs neither
    def bracket(x1, x2, y, text):
        ax.plot([x1, x1, x2, x2], [y, y + 0.015, y + 0.015, y], color="black", lw=1.0)
        ax.text((x1 + x2) / 2, y + 0.02, text, ha="center", va="bottom", fontsize=9)

    # both brackets clear the violins (which reach ~1.0)
    bracket(2, 3, 1.035, f"n.s. ($p$ = {p_cg:.2f})")
    bracket(1, 3, 1.105, f"$p$ = {p_gc:.1e}   $d$ = {d_gc:.2f}")

    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels([
        f"GC step at centre\n(n = {len(groups['gc']):,})\n{len(trinuc['gc'])} trinucleotides",
        f"CG step only\n(n = {len(groups['cg']):,})\n{len(trinuc['cg'])} trinucleotides",
        f"Neither\n(n = {len(groups['no']):,})\n{len(trinuc['no'])} trinucleotides",
    ], fontsize=9.5)
    ax.set_ylabel("PBM binding score", fontsize=11)
    ax.set_ylim(-0.03, 1.20)
    ax.set_title("Direct GC-centre signal: the effect is specific to the 5'-GC-3' step\n"
                 "(M. tuberculosis DnaG, 15,102 training-set probes)",
                 fontsize=11.5)

    txt = (f"GC step vs neither:  $\\Delta$ = {delta_gc:+.3f} ({pct_gc:+.1f}%)\n"
           f"CG step vs neither:  $\\Delta$ = {delta_cg:+.3f} ({pct_cg:+.1f}%), n.s.\n"
           f"Same base composition, different stacking geometry")
    ax.text(0.975, 0.035, txt, transform=ax.transAxes, fontsize=8.6,
            va="bottom", ha="right",
            bbox=dict(boxstyle="round", facecolor="#fffbe6", edgecolor="#d9c98a"))

    ax.legend(loc="upper left", frameon=True, fontsize=9)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    plt.tight_layout()
    plt.savefig(OUT, facecolor="white", bbox_inches="tight")
    plt.close()

    print("Saved:", OUT)
    print()
    for k, lab in [("gc", "GC step"), ("cg", "CG only"), ("no", "Neither")]:
        g = groups[k]
        print(f"  {lab:8s}: n={len(g):6,}  mean={g.mean():.4f}  median={g.median():.4f}  "
              f"{len(trinuc[k])} trinuc")
    print()
    print(f"  GC vs neither: delta={delta_gc:+.4f} ({pct_gc:+.1f}%)  p={p_gc:.2e}  d={d_gc:.3f}")
    print(f"  CG vs neither: delta={delta_cg:+.4f} ({pct_cg:+.1f}%)  p={p_cg:.2f}  d={d_cg:.3f}")
    print(f"  GC trinucleotides: {', '.join(trinuc['gc'])}")
    print(f"  CG trinucleotides: {', '.join(trinuc['cg'])}")


if __name__ == "__main__":
    main()
