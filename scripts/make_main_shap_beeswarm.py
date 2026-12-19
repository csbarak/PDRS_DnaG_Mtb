"""
make_main_shap_beeswarm.py
--------------------------
SHAP beeswarm for the MAIN model (330 features), the same chart grammar as
make_shape_shap_beeswarm.py uses for the shape-augmented model, so the two SHAP
slides of the defense deck can be read the same way.

The model here is deliberately the one the pipeline used for the 330-feature
ranking in results/.../feature_reduction/consensus_ranking.csv
(XGBRegressor n_estimators=200, max_depth=6, learning_rate=0.1, seed 42, see
feature_workflows.py), so the ordering in this figure is the same ordering the
bar version shows, and the script asserts that before drawing.

The figure is sized to the picture frame of slide 17 (5.765 x 6.217 in), so the
image can be swapped in without PowerPoint stretching it.

Output: figures/fig_shap_beeswarm_main.png

Run:  python scripts/make_main_shap_beeswarm.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import xgboost as xgb
import shap
from sklearn.metrics import r2_score

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results" / "primase_MT_500_train_data"
ENH = RES / "enhanced_best_model"
RANK = RES / "feature_reduction" / "consensus_ranking.csv"
OUT = ROOT / "figures" / "fig_shap_beeswarm_main.png"
TOPN = 20
FRAME_ASPECT = 5.765 / 6.217          # slide 17 picture frame

# the two signals of the thesis: flanking GT and the central GC step
SIGNALS = {"dinuc_GT", "dinuc_GC"}
ORANGE = "#E67F22"

Xtr = pd.read_csv(ENH / "X_train_combined.csv")
Xva = pd.read_csv(ENH / "X_val_combined.csv")
ytr = pd.read_csv(ENH / "y_train.csv").values.ravel()
yva = pd.read_csv(ENH / "y_val.csv").values.ravel()
feats = Xtr.columns.to_numpy()
print(f"features: {len(feats)} | train {Xtr.shape[0]} | val {Xva.shape[0]}")

# same quick model the feature_reduction flow used for its SHAP ranking
model = xgb.XGBRegressor(n_estimators=200, max_depth=6, learning_rate=0.1,
                         random_state=42, n_jobs=-1)
model.fit(Xtr.values, ytr)
print(f"val R2 = {r2_score(yva, model.predict(Xva.values)):.4f}")

# xgboost stores base_score as a bracketed string ('[5.3E-1]') that shap's
# float() cast chokes on; same monkeypatch the pipeline uses.
import builtins
_orig_float = builtins.float
def _safe_float(x):
    if isinstance(x, str) and x.startswith('[') and x.endswith(']'):
        return _orig_float(x.strip('[]'))
    return _orig_float(x)
builtins.float = _safe_float
try:
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(Xva.values, check_additivity=False)
finally:
    builtins.float = _orig_float

mean_abs = np.abs(shap_values).mean(axis=0)

# ---- check this reproduces the ranking the pipeline already published ----
ref = pd.read_csv(RANK, index_col=0)["shap_score"]
mine = pd.Series(mean_abs, index=feats)
diff = (mine - ref.reindex(mine.index)).abs().max()
print(f"max |difference| vs {RANK.name}: {diff:.2e}")
assert diff < 1e-6, "this run does not reproduce the published 330-feature ranking"
top_mine = list(mine.sort_values(ascending=False).head(TOPN).index)
top_ref = list(ref.sort_values(ascending=False).head(TOPN).index)
assert top_mine == top_ref, "top-N order differs from the published ranking"
print(f"top {TOPN} order matches the published ranking")

order = np.argsort(mean_abs)[::-1][:TOPN]
print(f"\nTop {TOPN} by mean|SHAP|  (* = one of the two signals):")
for r, j in enumerate(order, 1):
    print(f"  {r:2d}. {feats[j]:<24s} {mean_abs[j]:.4f}{'  *' if feats[j] in SIGNALS else ''}")

# ---- beeswarm, sized to the slide frame ----
plt.rcParams.update({"font.family": "DejaVu Sans"})
shap.summary_plot(shap_values[:, order], Xva.iloc[:, order],
                  feature_names=list(feats[order]), max_display=TOPN,
                  show=False, color_bar_label="Feature value", sort=True)
fig = plt.gcf()
H = 9.0
fig.set_size_inches(H * FRAME_ASPECT, H)
ax = fig.axes[0]
ax.set_title(f"SHAP - main model (330 features)\nthe two signals in orange",
             fontsize=13, fontweight="bold", pad=12)
for lab in ax.get_yticklabels():
    if lab.get_text() in SIGNALS:
        lab.set_color(ORANGE); lab.set_fontweight("bold")
# Save with a tight box so nothing is clipped, then letterbox onto a white
# canvas of the frame aspect, so PowerPoint does not stretch the picture.
import io
from PIL import Image
buf = io.BytesIO()
fig.savefig(buf, dpi=250, facecolor="white", bbox_inches="tight")
buf.seek(0)
im = Image.open(buf).convert("RGB")
w, h = im.size
if w / h > FRAME_ASPECT:
    W2, H2 = w, int(round(w / FRAME_ASPECT))
else:
    W2, H2 = int(round(h * FRAME_ASPECT)), h
canvas = Image.new("RGB", (W2, H2), "white")
canvas.paste(im, ((W2 - w) // 2, (H2 - h) // 2))
OUT.parent.mkdir(exist_ok=True)
canvas.save(OUT)
print(f"\nwrote {OUT}  {W2}x{H2}  aspect {W2 / H2:.4f} (frame {FRAME_ASPECT:.4f})")
