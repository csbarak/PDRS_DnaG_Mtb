"""
make_shape_shap_beeswarm.py
---------------------------
Combined SHAP beeswarm for the SHAPE-AUGMENTED model (372 features), so the
structural (stacking-geometry) features are shown ranked ALONGSIDE the
sequence features - answering "where do the shape features land when they
compete with everything else?"

Reuses the already-saved augmented feature matrices from the shape_model flow
(results/primase_MT_500_train_data/shape_augmented_model/) so nothing is
recomputed from raw sequence; we just retrain XGBoost on those columns and
run TreeSHAP on the validation set.

Output: figures/fig_shap_beeswarm_augmented.png  (top-N, structural in orange)

Run:  python scripts/make_shape_shap_beeswarm.py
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
AUG = RES / "shape_augmented_model"
ENH = RES / "enhanced_best_model"
OUT = ROOT / "figures" / "fig_shap_beeswarm_augmented.png"
TOPN = 20

# stacking-geometry / structural feature name markers
STRUCT_KW = ("Slide", "Twist", "Roll", "Stacking", "center_has_GC", "_step")
def is_struct(f): return any(k in f for k in STRUCT_KW)

# ---- load the saved augmented matrices (372 features) ----
Xtr = pd.read_csv(AUG / "X_train_augmented.csv")
Xva = pd.read_csv(AUG / "X_val_augmented.csv")
ytr = pd.read_csv(ENH / "y_train.csv").values.ravel()
yva = pd.read_csv(ENH / "y_val.csv").values.ravel()
print(f"features: {Xtr.shape[1]} | train {Xtr.shape[0]} | val {Xva.shape[0]}")

# ---- XGBoost params (tuned-style; ranking is robust to the exact values) ----
params = dict(n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.85,
              colsample_bytree=0.7, min_child_weight=5, gamma=0.1,
              reg_alpha=0.1, reg_lambda=1.0, random_state=42, n_jobs=-1)
model = xgb.XGBRegressor(**params)
model.fit(Xtr.values, ytr)
print(f"val R2 = {r2_score(yva, model.predict(Xva.values)):.4f}")

# ---- SHAP on the validation set ----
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
order = np.argsort(mean_abs)[::-1][:TOPN]
feats = Xtr.columns.to_numpy()

print(f"\nTop {TOPN} by mean|SHAP|  (* = structural):")
for r, j in enumerate(order, 1):
    print(f"  {r:2d}. {feats[j]:<28s} {mean_abs[j]:.4f}{'  *' if is_struct(feats[j]) else ''}")

# ---- beeswarm (top-N), structural features flagged in orange ----
plt.rcParams.update({"font.family": "DejaVu Sans"})
shap.summary_plot(shap_values[:, order], Xva.iloc[:, order],
                  feature_names=list(feats[order]), max_display=TOPN,
                  show=False, color_bar_label="Feature value", sort=True)
fig = plt.gcf(); fig.set_size_inches(10, 9)
ax = fig.axes[0]
ax.set_title("SHAP - shape-augmented model (372 features): structural features in orange",
             fontsize=13, fontweight="bold", pad=12)
# recolour y-tick labels of structural features
for lab in ax.get_yticklabels():
    if is_struct(lab.get_text()):
        lab.set_color("#E67F22"); lab.set_fontweight("bold")
OUT.parent.mkdir(exist_ok=True)
fig.savefig(OUT, dpi=200, bbox_inches="tight", facecolor="white")
print("\nwrote", OUT)
