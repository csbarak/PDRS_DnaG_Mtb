# Executive Summary

- Objective: Predict binding score from DNA sequences; analyze motif patterns, select features, and compare models.
- Pipeline: EDA → Feature engineering (One‑Hot, k‑mers, ratios, middle k‑mers) → Feature selection → XGBoost training → Comparative evaluation → Swap analysis.
- Key Results:
  - Best performance: Full feature set (lowest validation RMSE).
  - Reduced (k‑mer selected) is second; Selected (comprehensive) third.
  - Regularization and tuned_params.json reduced overfitting and stabilized validation curves.
- Artifacts:
  - EDA plots: results/eda/*
  - Features: results/features/*.csv
  - Models & plots: results/models/* (learning curves, feature importance, comparison CSV/plot, best_model.json)
  - Swap analyses: results/swap/*.csv
- Reproducibility: Run compare via `--flow compare`; full pipeline via `--flow all`.
- Next steps: GroupKFold by Experiment, DART booster, richer features, automated hyperparameter optimization.
