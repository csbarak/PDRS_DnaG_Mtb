"""
make_shape_shap_bar.py
----------------------
Bar version of the shape-augmented SHAP figure, drawn in the SAME style as the
main-model slide (top-N horizontal bars, mean|SHAP| printed next to each bar,
highlighted features in orange), so the two SHAP slides of the defense deck can
be read side by side instead of asking the viewer to switch chart grammar.

Same model and same numbers as make_shape_shap_beeswarm.py: it reuses the saved
augmented feature matrices from the shape_model flow, retrains XGBoost on those
columns and runs TreeSHAP on the validation set. The beeswarm shows direction
and feature value; this one shows magnitude only, which is what the slide claims.

Outputs
  figures/fig_shap_bar_augmented.png   the figure
  figures/shap_augmented_mean_abs.csv  every feature's mean|SHAP|, for auditing

Run:  python scripts/make_shape_shap_bar.py
      python scripts/make_shape_shap_bar.py --from-csv   (restyle only, no recompute)
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results" / "primase_MT_500_train_data"
AUG = RES / "shape_augmented_model"
ENH = RES / "enhanced_best_model"
FIGDIR = ROOT / "figures"
OUT = FIGDIR / "fig_shap_bar_augmented.png"
OUT_CSV = FIGDIR / "shap_augmented_mean_abs.csv"
TOPN = 15                      # same depth as the main-model slide

# stacking-geometry / structural feature name markers (same rule as the beeswarm)
STRUCT_KW = ("Slide", "Twist", "Roll", "Stacking", "center_has_GC", "_step")
def is_struct(f): return any(k in f for k in STRUCT_KW)

# style of the main-model slide, so the two figures match
TEAL, ORANGE = "#0f8f84", "#e07b22"


def compute():
    """Retrain on the saved augmented matrices and run TreeSHAP on validation."""
    import xgboost as xgb
    import shap
    from sklearn.metrics import r2_score

    Xtr = pd.read_csv(AUG / "X_train_augmented.csv")
    Xva = pd.read_csv(AUG / "X_val_augmented.csv")
    ytr = pd.read_csv(ENH / "y_train.csv").values.ravel()
    yva = pd.read_csv(ENH / "y_val.csv").values.ravel()
    print(f"features: {Xtr.shape[1]} | train {Xtr.shape[0]} | val {Xva.shape[0]}")

    # XGBoost params identical to the beeswarm script
    params = dict(n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.85,
                  colsample_bytree=0.7, min_child_weight=5, gamma=0.1,
                  reg_alpha=0.1, reg_lambda=1.0, random_state=42, n_jobs=-1)
    model = xgb.XGBRegressor(**params)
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

    feats = Xtr.columns.to_numpy()
    mean_abs = np.abs(shap_values).mean(axis=0)
    FIGDIR.mkdir(exist_ok=True)
    pd.DataFrame({"feature": feats, "mean_abs_shap": mean_abs,
                  "structural": [is_struct(f) for f in feats]}) \
      .sort_values("mean_abs_shap", ascending=False) \
      .to_csv(OUT_CSV, index=False)
    print("wrote", OUT_CSV)
    return feats, mean_abs


def load_csv():
    """Redraw from an earlier full run, so restyling costs nothing."""
    tab = pd.read_csv(OUT_CSV)
    print(f"redrawing from {OUT_CSV.name}: {len(tab)} features")
    return tab["feature"].to_numpy(), tab["mean_abs_shap"].to_numpy()


def draw_bars(feats, mean_abs, title, footer, out, highlight, topn=TOPN):
    """The shared house style of the two SHAP slides.

    feats/mean_abs: parallel arrays over all features.
    highlight: predicate(name) -> True to paint the bar orange.
    """
    order = np.argsort(mean_abs)[::-1][:topn]
    print(f"\nTop {topn} by mean|SHAP|  (* = highlighted):")
    for r, j in enumerate(order, 1):
        print(f"  {r:2d}. {feats[j]:<28s} {mean_abs[j]:.4f}{'  *' if highlight(feats[j]) else ''}")

    names = [feats[j] for j in order][::-1]
    vals = [mean_abs[j] for j in order][::-1]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 15})
    fig, ax = plt.subplots(figsize=(7.2, 7.2 * 6.22 / 5.76), dpi=250)
    ax.barh(names, vals, color=[ORANGE if highlight(n) else TEAL for n in names], height=0.68)
    pad = max(vals) * 0.013
    for y, v in enumerate(vals):
        ax.text(v + pad, y, f"{v:.4f}", va="center", fontsize=12.5, color="#333")
    ax.set_xlabel("mean |SHAP| (impact on predicted binding)", fontsize=13.5)
    ax.set_xlim(0, max(vals) * 1.20)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(title, fontsize=14.5, fontweight="bold", pad=12)
    fig.text(0.98, 0.01, footer, ha="right", fontsize=11, color="#555")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, facecolor="white")
    print("\nwrote", out)


def draw(feats, mean_abs):
    draw_bars(feats, mean_abs,
              title=f"Shape-augmented model ({len(feats)} features)\n"
                    f"top {TOPN} features by mean |SHAP|",
              footer="orange = structural (stacking-geometry) features\n"
                     "TreeSHAP on the validation set",
              out=OUT, highlight=is_struct)


if __name__ == "__main__":
    if "--from-csv" in sys.argv:
        if not OUT_CSV.exists():
            sys.exit(f"{OUT_CSV} does not exist; run without --from-csv first")
        draw(*load_csv())
    else:
        draw(*compute())
