"""
make_shape_augmented_figure.py
------------------------------
Rebuild the four-panel "stacking-augmented vs baseline" figure (thesis
Figure 16b / defense deck) from the shape_model flow outputs.

Every number is read from the flow's own CSVs, nothing is typed in:

  shape_augmented_model/summary.csv                     panel 1 (R2)
  shape_augmented_model/center_residuals_comparison.csv panels 2 and 3
  shape_augmented_model/consensus_ranking_augmented.csv panel 4

Panel 2 is aggregated the same way the flow does it: the per-centre table
covers all 5,034 validation probes, so the n-weighted mean of the per-centre
mean residuals is exactly the probe-level mean the flow reports.

Changes requested on 2026-12-14, against the April 2026 version of the figure:
  - the x tick says "Validation", not "Holdout", matching the rest of the deck
  - "Mean residual" no longer collides with panel 1 (wider gap, label padded)
  - the two left panels, which are the ones Gal narrates, get more width

Outputs
  figures/fig_shape_augmented_comparison.png
  figures/shape_augmented_figure_values.csv   every plotted value, for auditing

Run:  python scripts/make_shape_augmented_figure.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent.parent
AUG = ROOT / "results" / "primase_MT_500_train_data" / "shape_augmented_model"
FIGDIR = ROOT / "figures"
OUT = FIGDIR / "fig_shape_augmented_comparison.png"
OUT_CSV = FIGDIR / "shape_augmented_figure_values.csv"

RED, TEAL = "#C1392B", "#16A086"      # baseline / +stacking, as in the published figure
BLUE, GREEN = "#3498DB", "#27AE61"    # no GC step / MI bars
TOP_CENTERS, TOP_FEATURES = 14, 10

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 15,
    "axes.titlesize": 17,
    "axes.titleweight": "bold",
})


def load():
    summary = pd.read_csv(AUG / "summary.csv").iloc[0]
    centers = pd.read_csv(AUG / "center_residuals_comparison.csv")
    rank = pd.read_csv(AUG / "consensus_ranking_augmented.csv", index_col=0)

    # the per-centre table must cover the whole validation set, otherwise the
    # weighted mean below is not the probe-level mean the flow reports
    assert centers["n"].sum() == 5034, centers["n"].sum()
    assert len(centers) == 64, len(centers)

    def wmean(mask, col):
        s = centers[mask]
        return float((s[col] * s["n"]).sum() / s["n"].sum())

    gc = centers["has_GC"].astype(bool)
    bias = {
        "GC center": (wmean(gc, "mean_res_baseline"), wmean(gc, "mean_res_augmented")),
        "no GC": (wmean(~gc, "mean_res_baseline"), wmean(~gc, "mean_res_augmented")),
    }

    # cross-check against the flow's own headline number
    flow_bias_base = bias["GC center"][0] - bias["no GC"][0]
    flow_bias_aug = bias["GC center"][1] - bias["no GC"][1]
    assert abs(flow_bias_base - summary["gc_bias_baseline"]) < 1e-9, flow_bias_base
    assert abs(flow_bias_aug - summary["gc_bias_augmented"]) < 1e-9, flow_bias_aug

    return summary, centers, rank, bias


def draw(summary, centers, rank, bias):
    fig = plt.figure(figsize=(19.2, 8.15), dpi=200, facecolor="white")
    # the two narrated panels get the extra width; wspace opens the gap that
    # used to push "Mean residual" on top of panel 1
    gs = fig.add_gridspec(1, 4, width_ratios=[1.30, 1.05, 1.15, 1.05],
                          wspace=0.62, left=0.055, right=0.985,
                          top=0.90, bottom=0.165)

    # ---- panel 1: R2 ----------------------------------------------------
    ax = fig.add_subplot(gs[0, 0])
    cv = [summary["baseline_cv_r2"], summary["augmented_cv_r2"]]
    val = [summary["baseline_val_r2"], summary["augmented_val_r2"]]
    x = np.arange(2)
    ax.bar(x - 0.19, [cv[0], val[0]], 0.38, color=RED, label="Baseline")
    ax.bar(x + 0.19, [cv[1], val[1]], 0.38, color=TEAL, label="+Stacking")
    lo = min(cv + val)
    ax.set_ylim(np.floor((lo - 0.004) * 100) / 100, max(cv + val) + 0.013)
    # the axis starts at 0.70, so the numbers say how small the gain really is
    for xi, v in zip([x[0] - 0.19, x[1] - 0.19], [cv[0], val[0]]):
        ax.text(xi, v + 0.0012, f"{v:.4f}", ha="center", va="bottom", fontsize=12.5)
    for xi, v in zip([x[0] + 0.19, x[1] + 0.19], [cv[1], val[1]]):
        ax.text(xi, v + 0.0012, f"{v:.4f}", ha="center", va="bottom", fontsize=12.5)
    ax.set_xticks(x)
    ax.set_xticklabels(["CV", "Validation"])
    ax.set_ylabel("R$^2$", labelpad=8)
    ax.set_title("Model R$^2$")
    ax.legend(frameon=False, fontsize=14, loc="upper left")

    # ---- panel 2: residual bias ----------------------------------------
    ax = fig.add_subplot(gs[0, 1])
    cats = ["GC center", "no GC"]
    base = [bias[c][0] for c in cats]
    aug = [bias[c][1] for c in cats]
    x = np.arange(2)
    ax.bar(x - 0.19, base, 0.38, color=RED)
    ax.bar(x + 0.19, aug, 0.38, color=TEAL)
    ax.axhline(0, color="black", lw=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.set_ylabel("Mean residual", labelpad=10)
    ax.set_title("Residual bias")

    # ---- panel 3: per-centre improvement --------------------------------
    ax = fig.add_subplot(gs[0, 2])
    top = centers.sort_values("abs_change", ascending=False).head(TOP_CENTERS)
    colors = [RED if g else BLUE for g in top["has_GC"].astype(bool)]
    y = np.arange(len(top))
    ax.barh(y, top["abs_change"], color=colors)
    ax.set_yticks(y)
    ax.set_yticklabels(top["center"], fontsize=13)
    ax.invert_yaxis()
    ax.set_xlabel("|baseline| $-$ |aug|", fontsize=15)
    ax.set_title(f"Per-center $\\Delta$ (top {TOP_CENTERS})")
    ax.legend(handles=[Patch(color=RED, label="GC step"),
                       Patch(color=BLUE, label="no GC step")],
              frameon=False, fontsize=12, loc="lower right")

    # ---- panel 4: MI of the top consensus features ----------------------
    ax = fig.add_subplot(gs[0, 3])
    feat = rank.sort_values("consensus_rank").head(TOP_FEATURES)
    y = np.arange(len(feat))
    ax.barh(y, feat["mi_score"], color=GREEN)
    ax.set_yticks(y)
    ax.set_yticklabels(feat.index, fontsize=13)
    ax.invert_yaxis()
    ax.set_xlabel("MI score", fontsize=15)
    # chosen by the MI + SHAP consensus rank, drawn at their MI score
    ax.set_title(f"Top {TOP_FEATURES} features\n(MI + SHAP consensus)", fontsize=15)

    for a in fig.axes:
        a.spines[["top", "right"]].set_visible(False)

    FIGDIR.mkdir(exist_ok=True)
    fig.savefig(OUT, facecolor="white")
    print("wrote", OUT)


def audit(summary, centers, rank, bias):
    rows = [
        ("panel1", "CV", "baseline", summary["baseline_cv_r2"]),
        ("panel1", "CV", "+stacking", summary["augmented_cv_r2"]),
        ("panel1", "Validation", "baseline", summary["baseline_val_r2"]),
        ("panel1", "Validation", "+stacking", summary["augmented_val_r2"]),
    ]
    for c in ("GC center", "no GC"):
        rows.append(("panel2", c, "baseline", bias[c][0]))
        rows.append(("panel2", c, "+stacking", bias[c][1]))
    top = centers.sort_values("abs_change", ascending=False).head(TOP_CENTERS)
    for _, r in top.iterrows():
        rows.append(("panel3", r["center"], "abs_change", r["abs_change"]))
    feat = rank.sort_values("consensus_rank").head(TOP_FEATURES)
    for name, r in feat.iterrows():
        rows.append(("panel4", name, "mi_score", r["mi_score"]))
    df = pd.DataFrame(rows, columns=["panel", "item", "series", "value"])
    FIGDIR.mkdir(exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    print("wrote", OUT_CSV)
    print(df.head(8).to_string(index=False))


if __name__ == "__main__":
    s, c, r, b = load()
    draw(s, c, r, b)
    audit(s, c, r, b)
