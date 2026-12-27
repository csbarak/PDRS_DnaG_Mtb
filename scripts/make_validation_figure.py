"""
make_validation_figure.py
--------------------------
Regenerate the RL-design experimental-validation figure
(fig_exp_validation_quantified) directly from the raw lab data, so every
number in the figure is traceable to a source file (no hand-edited image).

Inputs (all under ../data/):
  data/lab_gel_quantification/densitometry_750nM_refined.csv
        per-lane densitometry of the 750 nM primer-extension gel
        (long_au = long-product synthesis intensity, arbitrary units).
  data/lab_gel_quantification/panelA_gel_labeled.png
        the labelled gel image used as panel A.
  data/lab_validation_candidates.csv
        the 12 RL-designed templates with their predicted RL median
        binding score (Predicted_Score for every template).

Output:
  figures/fig_exp_validation_quantified.jpg

Panel B bars   = long_au / 1000  (k a.u.)
Panel C x/y    = predicted RL score  vs  long_au / 1000
All statistics (3.3x ratio, Mann-Whitney p, Spearman rho) are COMPUTED
here from the data, not typed in by hand.

Run:  python scripts/make_validation_figure.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.patches import Patch
from scipy.stats import mannwhitneyu, spearmanr

ROOT = Path(__file__).resolve().parent.parent
DENS = ROOT / "data" / "lab_gel_quantification" / "densitometry_750nM_refined.csv"
PANELA = ROOT / "data" / "lab_gel_quantification" / "panelA_gel_labeled.png"
CAND = ROOT / "data" / "lab_validation_candidates.csv"
OUT = ROOT / "figures" / "fig_exp_validation_quantified.jpg"

# ---- palette (sampled from the original figure) ----
GRAY, GREEN, TEAL, ORANGE, INK, GRID = "#888888", "#29AE62", "#2E86AA", "#E67F22", "#162032", "#DDDDDD"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "axes.edgecolor": "#333333"})

# ---- load data ----
d = pd.read_csv(DENS)
# lanes in order: -c, M13, Top1..Top8, Worst9..Worst12
long_k = d["long_au"].to_numpy() / 1000.0
xlabels = ["−c", "M13", "T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8", "W9", "W10", "W11", "W12"]
colors = [GRAY, GREEN] + [TEAL] * 8 + [ORANGE] * 4
top8 = long_k[2:10]
worst4 = long_k[10:14]
top8_mean, worst4_mean = top8.mean(), worst4.mean()
ratio = top8_mean / worst4_mean
# one-sided: directional hypothesis (predicted Top 8 > predicted Worst 4)
_, mwu_p = mannwhitneyu(top8, worst4, alternative="two-sided")
_, mwu_p_one = mannwhitneyu(top8, worst4, alternative="greater")

# Panel C: one score definition for all twelve templates.
# RL_Median is a centre-level median across optimisation episodes and is NaN for every
# control, so using it where available would put the eight maximizers and the four
# controls on two different scales. Predicted_Score is the per-sequence prediction and
# is defined for all twelve.
c = pd.read_csv(CAND)
top = c[c["Type"] == "TOP"].sort_values("Rank")
wor = c[c["Type"] == "WORST"].sort_values("Rank")
assert wor["RL_Median"].isna().all(), "controls unexpectedly carry a centre-level median"
xc = np.concatenate([top["Predicted_Score"].to_numpy(float), wor["Predicted_Score"].to_numpy(float)])
yc = np.concatenate([top8, worst4])
rho, sp_p = spearmanr(xc, yc)

print(f"Top 8 mean = {top8_mean*1000:,.0f} AU ({top8_mean:.0f}k)")
print(f"Worst 4 mean = {worst4_mean*1000:,.0f} AU ({worst4_mean:.0f}k)")
print(f"ratio = {ratio:.2f}x | MWU two-sided p = {mwu_p:.3f} (one-sided {mwu_p_one:.3f}) | Spearman rho = {rho:+.2f} p = {sp_p:.3f}")

# ---- figure ----
fig = plt.figure(figsize=(16, 6.05), dpi=165)
gs = fig.add_gridspec(1, 3, width_ratios=[0.72, 1.1, 1.1], wspace=0.26,
                      left=0.02, right=0.99, top=0.90, bottom=0.11)

# Panel A - gel image (the "(A)" label + title are baked into the image)
axA = fig.add_subplot(gs[0]); axA.imshow(mpimg.imread(PANELA), aspect="auto"); axA.axis("off")

# Panel B - per-template long-product bars
axB = fig.add_subplot(gs[1])
xpos = np.arange(len(xlabels))
axB.bar(xpos, long_k, color=colors, edgecolor="#1c1c1c", linewidth=0.8, width=0.72)
axB.set_xticks(xpos); axB.set_xticklabels(xlabels, fontsize=11)
axB.set_ylim(0, 500); axB.set_xlabel("Template", fontsize=13)
axB.set_ylabel("Long-product intensity (k a.u.)", fontsize=13)
axB.set_title("Per-template long-product synthesis", fontsize=15, fontweight="bold", color=INK, pad=10)
axB.yaxis.grid(True, color=GRID, linewidth=0.8); axB.set_axisbelow(True)
for s in ("top", "right"): axB.spines[s].set_visible(False)
# headline stat
axB.text(0.5, 0.94, f"{ratio:.1f}× higher in Top 8", transform=axB.transAxes, ha="center",
         fontsize=20, fontweight="bold", color=INK)
axB.plot([0.30, 0.70], [0.887, 0.887], transform=axB.transAxes, color=INK, lw=2)
axB.text(0.5, 0.85, f"(Mann-Whitney two-sided  p = {mwu_p:.3f})", transform=axB.transAxes, ha="center",
         fontsize=14, fontweight="bold", color=INK)
# mean lines (each spans only its own group -> no cross-panel overflow)
axB.hlines(top8_mean, 1.5, 9.5, color=TEAL, ls="--", lw=2.4)
axB.text(5.5, top8_mean + 16, f"Top 8 mean = {top8_mean:.0f}k", color=TEAL, fontsize=13,
         fontweight="bold", ha="center", va="bottom")
axB.hlines(worst4_mean, 9.5, 13.5, color=ORANGE, ls="--", lw=2.4)
axB.text(11.5, worst4_mean + 78, f"Worst 4 mean = {worst4_mean:.0f}k", color=ORANGE, fontsize=13,
         fontweight="bold", ha="center", va="bottom")
axB.annotate("", xy=(11.5, worst4_mean + 4), xytext=(11.5, worst4_mean + 74),
             arrowprops=dict(arrowstyle="-", color=ORANGE, lw=1.6, ls=(0, (1, 1))))
leg = [Patch(fc=GRAY, ec="#1c1c1c", label="Negative ctrl"),
       Patch(fc=GREEN, ec="#1c1c1c", label="M13 ssDNA (+ ctrl)"),
       Patch(fc=TEAL, ec="#1c1c1c", label="Top 8 (predicted)"),
       Patch(fc=ORANGE, ec="#1c1c1c", label="Worst 4 (predicted)")]
axB.legend(handles=leg, loc="upper right", bbox_to_anchor=(1.0, 0.80),
           fontsize=10.5, framealpha=0.95, edgecolor="#cccccc")
axB.text(-0.06, 1.02, "(B)", transform=axB.transAxes, fontsize=22, fontweight="bold", color=INK, ha="left", va="bottom")

# Panel C - predicted score vs measured intensity
axC = fig.add_subplot(gs[2])
axC.scatter(xc[:8], yc[:8], s=150, color=TEAL, edgecolor="#123", zorder=3, label="Top 8")
axC.scatter(xc[8:], yc[8:], s=150, color=ORANGE, edgecolor="#123", zorder=3, label="Worst 4")
# per-label offsets to keep the two clusters readable
off = {"T1": (8, 4), "T2": (8, 4), "T3": (9, -14), "T4": (-34, -13), "T5": (9, -3),
       "T6": (-36, 3), "T7": (9, 6), "T8": (9, 4), "W9": (9, 6), "W10": (-44, 2),
       "W11": (9, -14), "W12": (10, 4)}
for xi, yi, lab in zip(xc, yc, ["T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8", "W9", "W10", "W11", "W12"]):
    col = TEAL if lab.startswith("T") else ORANGE
    axC.annotate(lab, (xi, yi), textcoords="offset points", xytext=off[lab], fontsize=10, color=col, fontweight="bold")
m, b = np.polyfit(xc, yc, 1)
xs = np.linspace(0.2, 0.8, 50); axC.plot(xs, m * xs + b, "--", color="#999999", lw=1.8, zorder=1)
axC.set_xlim(0.2, 0.8); axC.set_xlabel("Predicted binding score", fontsize=13)
axC.set_ylabel("Long-product intensity (k a.u.)", fontsize=13)
axC.set_title("Model prediction vs gel quantification", fontsize=15, fontweight="bold", color=INK, pad=10)
axC.grid(True, color=GRID, linewidth=0.8); axC.set_axisbelow(True)
for s in ("top", "right"): axC.spines[s].set_visible(False)
axC.text(0.30, 0.62, f"Spearman ρ = {rho:+.2f}\np = {sp_p:.3f}  (n = {len(xc)})",
         transform=axC.transAxes, fontsize=13, fontweight="bold", color=INK,
         bbox=dict(boxstyle="round,pad=0.4", fc="#FFFDE7", ec="#D4C97A"))
axC.legend(loc="upper left", fontsize=11, framealpha=0.95, edgecolor="#cccccc")
axC.text(-0.08, 1.02, "(C)", transform=axC.transAxes, fontsize=22, fontweight="bold", color=INK, ha="left", va="bottom")

OUT.parent.mkdir(exist_ok=True)
fig.savefig(OUT, dpi=165, format="jpg", pil_kwargs={"quality": 95})
print("wrote", OUT)
