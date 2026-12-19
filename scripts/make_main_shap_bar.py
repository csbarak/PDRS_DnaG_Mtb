"""
make_main_shap_bar.py
---------------------
The main-model SHAP slide: top-15 features of the 330-feature model by
mean|SHAP|, in the same house style as make_shape_shap_bar.py so the two SHAP
slides of the defense deck read the same way.

Values are READ FROM THE PIPELINE, results/.../feature_reduction/consensus_ranking.csv,
which carries MI and SHAP for all 330 features of the model of record. Nothing
is recomputed and nothing is typed in by hand.

Note: results/.../advanced_eda/shap_importance.csv is NOT used here. That table
covers only 270 features, because run_advanced_eda() reads its matrix from
baseline_comparison_cv/ (see its own docstring, "all 270 features"), which is
the feature set from before the 60 enhanced features were added. The 330-feature
ranking below is the one that matches the model the thesis reports.

Output: figures/fig_shap_bar_main.png

Run:  python scripts/make_main_shap_bar.py
"""
from pathlib import Path
import pandas as pd

from make_shape_shap_bar import draw_bars, TOPN   # shared style

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "results" / "primase_MT_500_train_data" / "feature_reduction" / "consensus_ranking.csv"
OUT = ROOT / "figures" / "fig_shap_bar_main.png"
N_FEATURES = 330

# the two signals of the thesis: flanking GT and the central GC step
SIGNALS = {"dinuc_GT", "dinuc_GC"}

tab = pd.read_csv(SRC, index_col=0)
assert len(tab) == N_FEATURES, f"expected {N_FEATURES} features, got {len(tab)}"
print(f"read {len(tab)} features from {SRC.name}")
draw_bars(tab.index.to_numpy(), tab["shap_score"].to_numpy(),
          title=f"Main model ({N_FEATURES} features)\ntop {TOPN} features by mean |SHAP|",
          footer="orange = the two signals (GT flank, GC step)\n"
                 "TreeSHAP over all 330 features",
          out=OUT, highlight=lambda f: f in SIGNALS)
