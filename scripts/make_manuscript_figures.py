"""Rebuild the quantitative main figures of the manuscript as vector PDF.

Every panel is drawn from an archived pipeline output or from the training
split. Nothing here refits a model, re-runs an optimization, or reads the
reserved test split. Run with no arguments:

    python scripts/make_manuscript_figures.py

Figures produced (numbering follows the manuscript):

  fig2_t7_reference.pdf      T7 positive control: GTC recovery and enrichment
  fig3_score_distribution.pdf  distribution of normalized binding scores
  fig4_centre_gc_step.pdf    central trinucleotide ranking and GC/CG/neither
  fig5_gt_context.pdf        GT dinucleotide frequency and positional profile
  fig6_combined.pdf          centre effect across GT+TG frequency strata
  fig7b_densitometry.pdf     long-product signal per designed template

Figure 1 (platform schematic) and Figure 7a (gel autoradiograph) are images,
not plots, and are handled outside this script.
"""
import os
import sys
import numpy as np
import pandas as pd
import scipy.stats as ss
from statsmodels.stats.multitest import multipletests
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from manuscript_figure_style import (apply_style, save, panel_letter,
                                     TEXT_W, TEAL, SLATE, RED, INK, AMBER, GREY)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUN = os.path.join(ROOT, "runs", "e2e_2026-12-19")
MT = os.path.join(RUN, "primase_MT_500_train_data")
T7 = os.path.join(RUN, "primase_T7_700_new_train_data")
OUT = os.path.abspath(os.path.join(
    ROOT, "..", "primase_with_cloude", "paper_latex", "figures"))

CUTS = [-0.01, 0.10, 0.18, 0.28, 1.0]
LEVELS = ["lowest", "low", "medium", "high"]
GC_TRINUCS = sorted([a + "GC" for a in "ACGT"] + ["GC" + b for b in "ACGT"])


# --------------------------------------------------------------------------
# sequence helpers
# --------------------------------------------------------------------------
def gt_only(seq):
    """Frequency of 5'-GT-3' across the whole 30-mer. This is `dinuc_GT`."""
    return sum(seq[i:i + 2] == "GT" for i in range(len(seq) - 1)) / (len(seq) - 1)


def gt_tg(seq):
    """Frequency of GT and TG combined, whole 30-mer. Not the same quantity."""
    return sum(seq[i:i + 2] in ("GT", "TG")
               for i in range(len(seq) - 1)) / (len(seq) - 1)


def centre_class(c):
    """GC step, CG step only, or neither, for a 3-nt designated centre."""
    if "GC" in c:
        return "GC"
    if "CG" in c:
        return "CG"
    return "neither"


def load_mt():
    df = pd.read_csv(os.path.join(MT, "preprocessing", "splits",
                                  "primase_MT_500_train_data.csv"),
                     usecols=["Sequence", "score"])
    df["centre"] = df.Sequence.str[15:18]
    df["cls"] = df.centre.map(centre_class)
    df["gt_only"] = df.Sequence.apply(gt_only)
    df["gt_tg"] = df.Sequence.apply(gt_tg)
    df["lvl"] = pd.cut(df.gt_tg, CUTS, labels=LEVELS)
    return df


# --------------------------------------------------------------------------
# Figure 2 - T7 positive control
# --------------------------------------------------------------------------
def fig2_t7():
    enr = pd.read_csv(os.path.join(T7, "deep_eda", "center_enrichment.csv"))
    enr = enr.sort_values("fold_high_vs_low", ascending=False)
    top = enr.head(12).iloc[::-1]

    t7 = pd.read_csv(os.path.join(T7, "preprocessing", "splits",
                                  "primase_T7_700_new_train_data.csv"),
                     usecols=["Sequence", "score"])
    t7["centre"] = t7.Sequence.str[15:18]
    is_gtc = t7.centre == "GTC"
    a, b = t7.score[is_gtc], t7.score[~is_gtc]
    u, p = ss.mannwhitneyu(a, b, alternative="two-sided")

    fig, axes = plt.subplots(1, 2, figsize=(TEXT_W, 2.95),
                             gridspec_kw={"width_ratios": [1.15, 1.0]})

    ax = axes[0]
    cols = [RED if c == "GTC" else SLATE for c in top.center]
    ax.barh(range(len(top)), top.fold_high_vs_low, color=cols, height=0.74)
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels(top.center, fontsize=8)
    ax.axvline(1.0, color=INK, lw=0.8, ls=":")
    ax.set_xlabel("Enrichment in high- vs low-binding probes\n(frequency ratio)")
    ax.set_xlim(0, max(top.fold_high_vs_low) * 1.12)
    ax.text(top.fold_high_vs_low.iloc[-1] - 0.08, len(top) - 1,
            "%.1f-fold" % top.fold_high_vs_low.iloc[-1],
            va="center", ha="right", fontsize=8.5, color="white", fontweight="bold")
    panel_letter(ax, "a", dx=-0.17)

    ax = axes[1]
    parts = ax.violinplot([b.values, a.values], positions=[0, 1],
                          widths=0.78, showextrema=False, showmedians=True)
    for pc, col in zip(parts["bodies"], [SLATE, RED]):
        pc.set_facecolor(col); pc.set_alpha(0.75); pc.set_edgecolor("none")
    parts["cmedians"].set_color(INK); parts["cmedians"].set_linewidth(1.3)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["other centres\n(n = %s)" % format(len(b), ","),
                        "GTC centre\n(n = %d)" % len(a)])
    ax.set_ylabel("Normalized binding score")
    ax.set_ylim(-0.02, 1.02)
    ax.text(0.5, 0.95, "median %.3f vs %.3f\nMann-Whitney $P$ = %.1e"
            % (a.median(), b.median(), p),
            transform=ax.transAxes, ha="center", va="top", fontsize=8)
    panel_letter(ax, "b", dx=-0.19)

    fig.tight_layout(w_pad=2.0)
    save(fig, os.path.join(OUT, "fig2_t7_reference.pdf"))
    print("    T7: GTC rank %d of 64, %.2f-fold; medians %.4f vs %.4f, P=%.3e"
          % (list(enr.center).index("GTC") + 1,
             float(enr[enr.center == "GTC"].fold_high_vs_low.iloc[0]),
             a.median(), b.median(), p))


# --------------------------------------------------------------------------
# Figure 3 - distribution of normalized binding scores
# --------------------------------------------------------------------------
def fig3_distribution():
    full = pd.read_csv(os.path.join(MT, "preprocessing", "MT_500_processed.csv"))
    lo, hi = full.median_of_medians.min(), full.median_of_medians.max()
    s = (full.median_of_medians - lo) / (hi - lo)

    fig, ax = plt.subplots(figsize=(TEXT_W * 0.70, 2.85))
    ax.hist(s, bins=70, color=TEAL, alpha=0.85, edgecolor="none")
    ax.axvline(s.median(), color=RED, lw=1.4, ls="--")
    ax.text(s.median() + 0.025, ax.get_ylim()[1] * 0.93,
            "median %.3f" % s.median(), color=RED, fontsize=8.5, va="top")
    ax.set_xlabel("Normalized binding score")
    ax.set_ylabel("Number of probes")
    ax.set_xlim(0, 1)
    ax.text(0.02, 0.86, "n = %s retained probes\nraw range %s to %s AU"
            % (format(len(s), ","), format(int(lo), ","), format(int(hi), ",")),
            transform=ax.transAxes, fontsize=8, va="top")
    fig.tight_layout()
    save(fig, os.path.join(OUT, "fig3_score_distribution.pdf"))
    print("    distribution: n=%d, raw %.1f-%.1f, median %.4f"
          % (len(s), lo, hi, s.median()))


# --------------------------------------------------------------------------
# Figure 4 - the designated centre
# --------------------------------------------------------------------------
def fig4_centre(df):
    stats = (df.groupby("centre")
               .agg(mean=("score", "mean"), n=("score", "size"))
               .sort_values("mean", ascending=False).reset_index())
    stats["isgc"] = stats.centre.str.contains("GC")

    g = df.score[df.cls == "GC"]
    c = df.score[df.cls == "CG"]
    n = df.score[df.cls == "neither"]
    u_gc, p_gc = ss.mannwhitneyu(g, n, alternative="two-sided")
    u_cg, p_cg = ss.mannwhitneyu(c, n, alternative="two-sided")
    d_gc = ((g.mean() - n.mean()) /
            np.sqrt(((len(g) - 1) * g.var() + (len(n) - 1) * n.var()) /
                    (len(g) + len(n) - 2)))

    fig, axes = plt.subplots(2, 1, figsize=(TEXT_W, 5.9),
                             gridspec_kw={"height_ratios": [1.25, 1.0]})

    ax = axes[0]
    cols = [TEAL if f else GREY for f in stats.isgc]
    ax.bar(range(64), stats["mean"], color=cols, width=0.82)
    ax.set_xticks(range(64))
    ax.set_xticklabels(stats.centre, rotation=90, fontsize=7.4)
    ax.set_ylabel("Mean normalized binding score")
    ax.set_xlabel("Designated central trinucleotide, ranked")
    ax.set_xlim(-0.8, 63.8)
    ax.set_ylim(0.45, max(stats["mean"]) * 1.045)
    ax.legend(handles=[Patch(facecolor=TEAL, label="contains a 5'-GC-3' step"),
                       Patch(facecolor=GREY, label="no GC step")],
              loc="upper right", frameon=False)
    nfirst = int(stats.isgc.head(6).sum())
    ax.text(0.015, 0.93, "%d of the 6 highest-ranked centres contain a GC step"
            % nfirst, transform=ax.transAxes, fontsize=8.5, va="top")
    panel_letter(ax, "a", dx=-0.075)

    ax = axes[1]
    data = [g.values, c.values, n.values]
    labs = ["GC step\n(n = %s)" % format(len(g), ","),
            "CG step only\n(n = %s)" % format(len(c), ","),
            "neither\n(n = %s)" % format(len(n), ",")]
    parts = ax.violinplot(data, positions=[0, 1, 2], widths=0.76,
                          showextrema=False, showmedians=True)
    for pc, col in zip(parts["bodies"], [TEAL, AMBER, SLATE]):
        pc.set_facecolor(col); pc.set_alpha(0.78); pc.set_edgecolor("none")
    parts["cmedians"].set_color(INK); parts["cmedians"].set_linewidth(1.3)
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(labs)
    ax.set_ylabel("Normalized binding score")
    ax.set_ylim(-0.02, 1.08)
    for x, v in zip([0, 1, 2], data):
        ax.text(x, 1.04, "mean %.3f" % np.mean(v), ha="center", fontsize=8)
    ax.text(0.5, 0.055,
            "GC step vs neither:   $P$ = %.1e,  Cohen's $d$ = %.2f\n"
            "CG step only vs neither:   $P$ = %.2f (not distinguishable)"
            % (p_gc, d_gc, p_cg),
            transform=ax.transAxes, ha="center", fontsize=8.5,
            linespacing=1.5)
    panel_letter(ax, "b", dx=-0.075)

    fig.tight_layout(h_pad=2.2)
    save(fig, os.path.join(OUT, "fig4_centre_gc_step.pdf"))
    print("    centre: GC %.4f vs neither %.4f (+%.1f%%), P=%.2e, d=%.2f"
          % (g.mean(), n.mean(), 100 * (g.mean() / n.mean() - 1), p_gc, d_gc))
    print("            CG-only %.4f vs neither, P=%.3f" % (c.mean(), p_cg))
    print("            GC steps among 6 highest-ranked centres: %d" % nfirst)
    return dict(p_gc=p_gc, d_gc=d_gc, p_cg=p_cg, gc=g.mean(), cg=c.mean(),
                nn=n.mean(), ngc=len(g), ncg=len(c), nn_n=len(n),
                top6=list(stats.centre.head(6)))


# --------------------------------------------------------------------------
# Figure 5 - flanking sequence context
# --------------------------------------------------------------------------
def fig5_gt_context(df):
    r, p = ss.pearsonr(df.gt_only, df.score)
    rs, ps = ss.spearmanr(df.gt_only, df.score)

    pos = pd.read_csv(os.path.join(MT, "deep_eda",
                                   "positional_nucleotide_correlation.csv"),
                      index_col=0)
    cols = ["pos_%d" % i for i in range(30)]
    gvals = pos.loc["G", cols].values.astype(float)
    tvals = pos.loc["T", cols].values.astype(float)

    fig, axes = plt.subplots(1, 2, figsize=(TEXT_W, 2.95),
                             gridspec_kw={"width_ratios": [1.0, 1.18]})

    ax = axes[0]
    k = (df.gt_only * 29).round().astype(int)
    ks, means, errs, ns = [], [], [], []
    for kk in range(0, 11):
        v = df.score[k == kk]
        if len(v) < 25:
            continue
        ks.append(kk); means.append(v.mean()); ns.append(len(v))
        errs.append(1.96 * v.std(ddof=1) / np.sqrt(len(v)))
    ax.errorbar(ks, means, yerr=errs, fmt="o-", color=TEAL, lw=1.5, ms=4.5,
                capsize=2.5, elinewidth=1.0, zorder=3)
    ax.plot(ks[0], means[0], "o", color=RED, ms=6.5, zorder=4,
            markerfacecolor="none", markeredgewidth=1.6)
    ax.annotate("probes with no GT\nsit above k = 1",
                xy=(ks[0], means[0]), xytext=(1.5, 0.37), fontsize=7.6,
                color=RED, ha="left",
                arrowprops=dict(arrowstyle="->", color=RED, lw=0.9))
    ax.set_xlabel("Count of 5'-GT-3' dinucleotides\nin the whole 30-mer")
    ax.set_ylabel("Mean normalized binding score")
    ax.set_xticks(ks)
    ax.set_ylim(0.33, 1.0)
    ax.text(0.03, 0.97, "Pearson $r$ = %.3f over all\n$n$ = %s probes"
            % (r, format(len(df), ",")),
            transform=ax.transAxes, fontsize=8.5, va="top")
    panel_letter(ax, "a", dx=-0.19)

    ax = axes[1]
    x = np.arange(1, 31)
    ax.axvspan(15.5, 18.5, color=AMBER, alpha=0.16, lw=0)
    ax.plot(x, gvals, "-o", color=TEAL, lw=1.4, ms=3.0, label="G")
    ax.plot(x, tvals, "-s", color=RED, lw=1.4, ms=3.0, label="T")
    ax.axhline(0, color=INK, lw=0.8, ls=":")
    ax.set_xlabel("Position along the 30-mer (5' to 3')")
    ax.set_ylabel("Correlation with binding score")
    ax.set_xlim(0.4, 30.6)
    ax.set_xticks([1, 5, 10, 16, 18, 25, 30])
    ax.legend(frameon=False, loc="center right", ncol=1, handlelength=1.4,
              bbox_to_anchor=(1.0, 0.42))
    ax.text(17.0, max(tvals) * 1.02, "designated\ncentre", ha="center",
            va="top", fontsize=7.5, color="#92400e")
    panel_letter(ax, "b", dx=-0.17)

    fig.tight_layout(w_pad=2.4)
    save(fig, os.path.join(OUT, "fig5_gt_context.pdf"))
    print("    GT: Pearson r=%.4f (P=%.1e), Spearman rho=%.4f" % (r, p, rs))
    print("        G correlation at centre positions 16-18: %s"
          % np.round(gvals[15:18], 3).tolist())
    print("        T correlation at centre positions 16-18: %s"
          % np.round(tvals[15:18], 3).tolist())
    return dict(r=r, p=p)


# --------------------------------------------------------------------------
# Figure 6 - centre effect across flanking strata
# --------------------------------------------------------------------------
def fig6_combined(df):
    rows = []
    for lv in LEVELS:
        sub = df[df.lvl == lv]
        a = sub.score[sub.cls == "GC"]
        b = sub.score[sub.cls != "GC"]
        u, p = ss.mannwhitneyu(a, b, alternative="two-sided")
        rows.append(dict(lvl=lv, na=len(a), nb=len(b), ma=a.median(),
                         mb=b.median(), p=p, a=a.values, b=b.values))
    res = pd.DataFrame(rows)
    res["q"] = multipletests(res.p, method="fdr_bh")[1]

    fig, ax = plt.subplots(figsize=(TEXT_W, 3.3))
    width = 0.34
    for i, row in res.iterrows():
        for j, (vals, col) in enumerate([(row.a, TEAL), (row.b, SLATE)]):
            bp = ax.boxplot([vals], positions=[i + (j - 0.5) * width],
                            widths=width * 0.86, patch_artist=True,
                            showfliers=False, medianprops=dict(color=INK, lw=1.2),
                            whiskerprops=dict(lw=0.8), capprops=dict(lw=0.8),
                            boxprops=dict(lw=0.8))
            bp["boxes"][0].set_facecolor(col); bp["boxes"][0].set_alpha(0.82)
        q = row.q
        lab = "$q$ = %.0e" % q if q < 0.01 else "$q$ = %.3f" % q
        ax.text(i, 1.055, lab, ha="center", fontsize=8)
        ax.text(i, 1.005, "n = %d / %d" % (row.na, row.nb), ha="center",
                fontsize=7.2, color="#475569")
    ax.set_xticks(range(4))
    ax.set_xticklabels(["lowest\n(< 0.10)", "low\n(0.10-0.18)",
                        "medium\n(0.18-0.28)", "high\n(> 0.28)"])
    ax.set_xlabel("Combined GT + TG dinucleotide frequency of the whole 30-mer")
    ax.set_ylabel("Normalized binding score")
    ax.set_ylim(-0.02, 1.13)
    ax.legend(handles=[Patch(facecolor=TEAL, alpha=0.82, label="GC-step centre"),
                       Patch(facecolor=SLATE, alpha=0.82, label="no GC step")],
              loc="lower right", frameon=False, ncol=2)
    fig.tight_layout()
    save(fig, os.path.join(OUT, "fig6_combined.pdf"))
    for _, r in res.iterrows():
        print("    %-7s n=%5d/%5d  med %.3f vs %.3f  P=%.2e  q=%.2e"
              % (r.lvl, r.na, r.nb, r.ma, r.mb, r.p, r.q))
    return res[["lvl", "na", "nb", "ma", "mb", "p", "q"]]


# --------------------------------------------------------------------------
# Figure 7b - long-product signal per designed template
# --------------------------------------------------------------------------
def fig7_densitometry():
    d = pd.read_csv(os.path.join(ROOT, "data", "lab_gel_quantification",
                                 "densitometry_750nM_refined.csv"))
    lab = pd.read_csv(os.path.join(
        ROOT, "results", "primase_MT_500_train_data", "generate_seq_cluster",
        "primase_MT_500_train_data_cluster_results_VALIDATION_LAB.csv"))
    centres = list(lab.Center)                      # Top1..Top8 then Worst9..12
    ctrl = float(d[d.label == "-c"].long_au.iloc[0])

    tpl = d[d.label.str.startswith(("Top", "Worst"))].copy().reset_index(drop=True)
    tpl["centre"] = centres
    tpl["grp"] = np.where(tpl.label.str.startswith("Top"), "max", "min")
    tpl["kau"] = tpl.long_au / 1000.0

    a = tpl.kau[tpl.grp == "max"].values
    b = tpl.kau[tpl.grp == "min"].values
    u, p2 = ss.mannwhitneyu(a, b, alternative="two-sided")
    p1 = ss.mannwhitneyu(a, b, alternative="greater")[1]
    rb = 2.0 * u / (len(a) * len(b)) - 1.0

    # Drawn at the width it actually occupies on the page (0.63 of the text
    # block), so LaTeX applies no scaling and the type stays at its set size.
    # Bars run horizontally: the twelve template labels then have vertical room.
    fig, ax = plt.subplots(figsize=(3.97, 5.45))
    cols = [TEAL if gg == "max" else SLATE for gg in tpl.grp]
    ys = np.arange(len(tpl))[::-1]
    ax.barh(ys, tpl.kau, color=cols, height=0.74)
    ax.axvline(ctrl / 1000.0, color=RED, lw=1.3, ls="--")
    ax.set_yticks(ys)
    ax.set_yticklabels(["%s  %s" % (c, l) for c, l in zip(tpl.centre, tpl.label)],
                       fontsize=8.4)
    ax.set_xlabel("Long-product signal (kAU)")
    ax.set_xlim(0, max(tpl.kau) * 1.10)
    ax.set_ylim(-1.75, len(tpl) - 0.2)
    ax.text(ctrl / 1000.0 + 7, -1.45, "no-enzyme control (%.1f)" % (ctrl / 1000.0),
            ha="left", va="center", fontsize=7.8, color=RED)
    ax.legend(handles=[Patch(facecolor=TEAL, label="maximizers (n = 8)"),
                       Patch(facecolor=SLATE, label="minimizers (n = 4)")],
              loc="lower right", bbox_to_anchor=(1.0, 0.345),
              frameon=False, fontsize=8.0)
    ax.text(0.975, 0.315,
            "means %.1f vs %.1f kAU\n(%.2f-fold)\nmedians %.1f vs %.1f kAU\n"
            "(%.2f-fold)\n$U$ = %d, two-sided\n$P$ = %.3f"
            % (a.mean(), b.mean(), a.mean() / b.mean(),
               np.median(a), np.median(b), np.median(a) / np.median(b), u, p2),
            transform=ax.transAxes, ha="right", va="top", fontsize=7.9,
            linespacing=1.4)
    fig.tight_layout()
    save(fig, os.path.join(OUT, "fig7b_densitometry.pdf"))
    print("    gel: means %.1f vs %.1f kAU (%.4f-fold)" % (a.mean(), b.mean(), a.mean() / b.mean()))
    print("         medians %.1f vs %.1f (%.4f-fold)" % (np.median(a), np.median(b), np.median(a) / np.median(b)))
    print("         U=%d two-sided P=%.6f one-sided P=%.6f rank-biserial=%.4f"
          % (u, p2, p1, rb))
    print("         control %.2f kAU; templates below control: %s"
          % (ctrl / 1000.0,
             tpl.loc[tpl.long_au < ctrl, "label"].tolist() or "none"))
    print("         CAG+GGA share of maximizer sum: %.2f%%"
          % (100 * tpl.kau[:2].sum() / a.sum()))
    return tpl


# --------------------------------------------------------------------------
# Supplementary - predicted binding score against measured long product
# --------------------------------------------------------------------------
def figS_pred_vs_measured():
    den = pd.read_csv(os.path.join(ROOT, "data", "lab_gel_quantification",
                                   "densitometry_750nM_refined.csv"))
    lab = pd.read_csv(os.path.join(
        ROOT, "results", "primase_MT_500_train_data", "generate_seq_cluster",
        "primase_MT_500_train_data_cluster_results_VALIDATION_LAB.csv"))
    tpl = den[den.label.str.startswith(("Top", "Worst"))].copy().reset_index(drop=True)
    tpl["centre"] = list(lab.Center)
    tpl["pred"] = list(lab.Predicted_Score)
    tpl["kau"] = tpl.long_au / 1000.0
    tpl["grp"] = np.where(tpl.label.str.startswith("Top"), "max", "min")
    r, p = ss.pearsonr(tpl.pred, tpl.kau)
    rs, ps = ss.spearmanr(tpl.pred, tpl.kau)

    fig, ax = plt.subplots(figsize=(TEXT_W * 0.62, 3.1))
    for g, col, lab_ in [("max", TEAL, "maximizers"), ("min", SLATE, "minimizers")]:
        s = tpl[tpl.grp == g]
        ax.scatter(s.pred, s.kau, s=42, color=col, edgecolor=INK, lw=0.6,
                   zorder=3, label=lab_)
    for _, t in tpl.iterrows():
        ax.annotate(t.centre, (t.pred, t.kau), textcoords="offset points",
                    xytext=(6, 4), fontsize=7.6, color="#334155")
    ax.set_xlabel("Model-predicted binding score of the synthesized template")
    ax.set_ylabel("Measured long product (kAU)")
    ax.set_xlim(0.20, 0.95)
    ax.legend(frameon=False, loc="upper left")
    ax.text(0.97, 0.97, "Pearson $r$ = %.2f ($P$ = %.2f)\nSpearman $\\rho$ = %.2f "
            "($P$ = %.2f)\n$n$ = 12 templates" % (r, p, rs, ps),
            transform=ax.transAxes, ha="right", va="top", fontsize=8)
    fig.tight_layout()
    save(fig, os.path.join(OUT, "figS_pred_vs_measured.pdf"))
    print("    pred vs measured: Pearson r=%.4f (P=%.4f), Spearman rho=%.4f (P=%.4f)"
          % (r, p, rs, ps))


# --------------------------------------------------------------------------
def main():
    apply_style()
    os.makedirs(OUT, exist_ok=True)
    print("Loading MT training split ...")
    df = load_mt()
    print("  %d probes, %d distinct centres" % (len(df), df.centre.nunique()))
    print("\nFigure 2 (T7 reference)");        fig2_t7()
    print("\nFigure 3 (score distribution)");  fig3_distribution()
    print("\nFigure 4 (designated centre)");   fig4_centre(df)
    print("\nFigure 5 (flanking context)");    fig5_gt_context(df)
    print("\nFigure 6 (combined)");            fig6_combined(df)
    print("\nFigure 7b (densitometry)");       fig7_densitometry()
    print("\nSupplementary (predicted vs measured)"); figS_pred_vs_measured()
    print("\nAll figures written to %s" % OUT)


if __name__ == "__main__":
    main()
