
---
title: DNA Sequence Modeling Project – Results & Methods
subtitle: End-to-end pipeline, features, models, EDA, tests, and outcomes

---

# Project Objectives
- Predict DNA primase binding score from sequence.
- Analyze motif patterns (k-mers), including middle-of-sequence motifs.
- Perform efficient feature selection (forward/backward/union, MI, fast RF importance).
- Compare models across feature sets: Full, k-mer Reduced, and Comprehensively Selected.

---
# Data & Configuration
- Files: `data/mtb_train_new.csv`, `data/mtb_val_new.csv`
- Key columns: `Sequence` (features), `score` (target)
- Config: `config/DNASequenceAnalysisConfiguration.yaml`
- Intermediate artifacts saved under `results/` (eda, features, models, swap)

---
# Workflow Summary
1. EDA: statistics, distributions, nucleotide logos/counts.
2. Feature engineering: One‑Hot, k‑mers, C/G and T/A ratios, middle k‑mers.
3. Feature selection: basic (variance/correlation/collinearity) + advanced (forward/backward/union, fast, MI).
4. Modeling: XGBoost baseline and comparative evaluation across feature sets.
5. Swap analysis: sensitivity to nucleotide replacements.
6. Cache-aware loading for fast iteration without re-extraction.

---
# EDA – Key Findings
- Score distribution and summary stats (see `results/eda/score_distribution.png`, `score_statistics.csv`).
- Nucleotide counts and position-specific profiles (`nucleotide_counts.png`, `position_specific_counts.png`).
- Logos and PWM heatmaps for high vs. low binding sets (`sequence_logo_*`, `pwm_heatmap_*`).

## Middle k-mer EDA (detailed)
- Method: extract the centered k-mer (configurable k, default k=3) from each sequence; compare frequency and enrichment between high-binding and low-binding subsets (threshold from config).
- Outputs: tables/plots saved under `results/eda/mid_kmers/` (top-N middle k-mers by group, frequency bars, optional CSVs).
- Usage in pipeline: optional augmentation step creates middle k-mer features (`FeatureAdder.generate_middle_kmers`) with columns prefixed by `mid_` and `middle_kmer` label.
- Interpretation: highlights central motifs associated with binding differences; informative for feature selection and domain insight.

Data snapshot (top 5 by mean score; from `middle_kmers_statistics.csv`):
- CCT (count=79): mean≈0.468, std≈0.269
- TGT (count=83): mean≈0.457, std≈0.310
- TTG (count=101): mean≈0.432, std≈0.278
- CCC (count=118): mean≈0.430, std≈0.247
- CTC (count=75): mean≈0.421, std≈0.235

More figures:
![Top middle k-mers](../results/eda/mid_kmers/top_middle_kmers_scores.png)
![Bottom middle k-mers](../results/eda/mid_kmers/bottom_middle_kmers_scores.png)
![Middle k-mers heatmap](../results/eda/mid_kmers/middle_kmers_heatmap.png)
![Middle k-mers distribution](../results/eda/mid_kmers/middle_kmers_count_distribution.png)
![Middle k-mers boxplot](../results/eda/mid_kmers/middle_kmers_boxplot.png)

Example figures:
![Score distribution](../results/eda/score_distribution.png)
![Nucleotide counts](../results/eda/nucleotide_counts.png)

---
# Feature Engineering
- One‑Hot for sequences (`results/features/X_train_onehot.csv`, `X_val_onehot.csv`).
- k‑mer features over configured k range.
- Ratios: `C_to_G_Ratio`, `T_to_A_Ratio`.
- Middle k‑mer features focused on the central motif.
- Full feature matrices exported: `X_train_full.csv`, `X_val_full.csv`.

---
# Feature Selection
- Basic: remove collinearity; variance filter; correlation to target.
- Advanced:
  - Sequential Forward/Backward + Union (auto n_features heuristic; speed-optimized CV/tolerance).
  - Fast method via Random Forest importances.
  - Mutual Information for non-linear dependence.
- Artifacts: `X_train_selected.csv`, `X_val_selected.csv`, `selected_kmer_features.csv`.

---
# Modeling & Evaluation
- Model: XGBoost (regression, `reg:squarederror`; metric: `rmse`).
- Baseline: XGBoost on One‑Hot.
- Comparative evaluation: Full / Reduced (k‑mer selected) / Selected (comprehensive).
- Tuned parameters (optional): `results/models/tuned_params.json` merged into base params at runtime.

Figures:
- Learning curves: `results/models/learning_curve_full.png`, `_reduced.png`, `_selected.png`, `learning_curves_comparison.png`.
- Feature importances (normalized to percent): `feature_importance_full.png`, `_reduced.png`, `_selected.png`.
- Comparison: `model_comparison.csv` + `model_comparison_plot.png`.

![Learning curves comparison](../results/models/learning_curves_comparison.png)

---
# Results – Highlights
- Based on curves and comparison CSV:
  - Full feature set achieves the lowest validation RMSE (best generalization).
  - Reduced set is second; Selected is third.
- Train–Validation gaps indicate mild overfitting; tuning (regularization + subsampling) mitigated it.

See: `results/models/model_comparison.csv`.

Numbers (validation set):
- Full (n_features=553): RMSE≈8,904.83, R²≈0.691, MAE≈6,459.05
- Reduced (n_features=193): RMSE≈9,150.19, R²≈0.674, MAE≈6,649.18
- Selected (n_features=25): RMSE≈9,543.90, R²≈0.645, MAE≈6,943.50

---
# Testing – What we ran and how to read results
- Flows:
  - Baseline (`--flow baseline`): trains on One‑Hot; saves `baseline_model.json` and metrics.
  - Comparative (`--flow compare`): trains three XGBoost boosters on Full/Reduced/Selected; saves learning curves, feature importances, `model_comparison.csv`, and `best_model.json`.
  - End-to-end (`--flow all`): runs EDA → Baseline → Features → Analyze → Select → Compare → Swaps.
- Metrics reported (regression): RMSE, R², and optionally MAE.
- Where to look:
  - Per‑model metrics are consolidated in `results/models/model_comparison.csv`.
  - The chosen best model and metadata are in `results/models/best_model_info.json`.

---
# Reducing Overfitting – What helped
- Stronger regularization: `max_depth=4`, `min_child_weight≈20`, `gamma≈2`, `reg_alpha≈0.3`, `reg_lambda≈2`.
- Stochasticity: `subsample≈0.7`, `colsample_bytree≈0.5`.
- Shrinkage: `eta≈0.03` with longer training and early stopping; parameters loaded from `tuned_params.json` when present.

---
# Swap Analysis
- Individual and group swaps evaluate score sensitivity to nucleotide changes.
- Results in `results/swap/`: `individual_swap_results.csv`, `group_swap_results.csv`.
- Plots generated by the swap analyzer (score distributions, deltas, boxplots).

---
# External Predictions Evaluation (Filtered_Oligo_Data_predictions.csv)
- File: `results/predictions/Filtered_Oligo_Data_predictions.csv`
- Key columns: `Sequence`, `Binding Affinity`, `Predicted_Score`.

## Metrics (Binding Affinity vs Predicted_Score)
- RMSE: 23,393.32
- R²: -0.034

Interpretation guide (without rerunning):
- If R² is close to validation (~0.69) and RMSE is in the same ballpark as the validation RMSE (~8.9k), the model generalizes well to these oligos.
- If R² drops significantly (e.g., < 0.3) or RMSE inflates well above validation, generalization is weak and there is likely a distribution shift.

## Generalization Verdict (narrative)
- Did the model learn new data? No.
- Evidence: performance on the external oligos is worse than validation (R² negative; RMSE≈23.4k vs ≈8.9k on validation). Length distribution is shifted: external mean≈33.34 bp (median 33; IQR 31–34.25; min 29; max 51) vs. train/val fixed at 36 bp.
- Likely causes and where the problem is:
  - Sequence-length mismatch (many oligos shorter/longer than training set ranges).
  - Motif composition shift (different k-mer spectrum, e.g., more AT-rich vs GC-rich than training).
  - Measurement scale mismatch (dynamic range differences; e.g., saturation around 65,535 vs. normalized training targets).
  - Preprocessing differences (trimming/casing, ambiguous bases, unexpected characters).

Recommended improvements (short):
- Add explicit length feature and normalize k-mer stats by sequence length; re-train.
- Augment training with shorter/variable-length sequences matching external distribution.
- Calibrate predictions on the new domain (isotonic/Platt) and/or fine-tune with a small labeled subset.
- Re-check target scaling and ensure consistent preprocessing.

## Quick Diagnostics (no rerun required)
- Length distribution check: compare histogram of `len(Sequence)` for this file vs. training/validation (expect ~36–40 bp in MTB sets; marked shifts can hurt performance).
- Value range check: ensure `Binding Affinity` scale is consistent with training target scaling.
- Spot-check a few examples: high predicted vs. high measured; low vs. low; look for systemic bias (e.g., underprediction at extremes).

## What to Report (slide-ready)
- “External-set metrics: RMSE=23,393.32, R²=-0.034.”
- “Verdict: model does not generalize to these oligos.”
- 1–2 bullets on why (length/composition/scale) and next action (recalibrate, augment with middle k-mers, tune regularization).

---
# Swap Insights (concise)
- Across individual swaps, TA/AT substitutions typically score higher than CG/GC, indicating a preference captured by the model.
- Example artifacts: `results/swap/individual_swap_results.csv`, `group_swap_results.csv` (see `Score_TA`, `Score_AT`, `Score_CG`, `Score_GC`, and delta columns).
- Use these to motivate targeted motif edits in candidate sequences (e.g., central TA insertions where biologically plausible).

---
# Middle 3-mer significance & threshold
- Data: training set (`data/mtb_train_new.csv`), k=3, top/bottom sets taken from the top/bottom-20 bars in the mid-kmer plots.
- Stats (top vs bottom middle 3-mers):
  - n_top=1,980; n_bottom=1,899
  - mean_top≈0.386; mean_bottom≈0.216
  - Mann–Whitney U=2,643,791.5; p≈2.31e−106 (highly significant)
  - Effect size (Cohen’s d)≈0.72 (medium–large)
- Best separating score threshold (predict “top” if score≥t):
  - t≈0.0742 → F1≈0.700; Accuracy≈0.604; Precision≈0.571; Recall≈0.906
- Artifacts: `results/features/mid_kmer_significance.json`, `results/features/mid_kmer_score_split.png`.

# Reproducibility (Commands)
- Run comparison:
  - `python mainClass.py --flow compare --config config/DNASequenceAnalysisConfiguration.yaml`
- Full pipeline:
  - `python mainClass.py --flow all`
- Data/config paths can be overridden via CLI arguments.

---
# K‑mer count thresholds (best separation)
- Setup: For each *_Count feature in `results/features/X_train_kmers.csv`, we searched a threshold t that best separates high vs low by score (label: score ≥ 0.3 = high). Ranking by F1, ties by accuracy.
- Artifacts: `results/features/count_thresholds.csv` (full table), `count_thresholds_top.json` (top-N summary).

Top examples (feature → best t, F1 / Acc / Prec / Rec; group means high vs low; Mann–Whitney p):
- C_Count → t=0.0, F1≈0.577 / Acc≈0.406 / Prec≈0.406 / Rec=1.000; means 11.46 vs 9.12; p≈7.41e−68
- G_Count → t=0.0, F1≈0.577 / Acc≈0.406 / Prec≈0.406 / Rec=1.000; means 9.21 vs 11.20; p≈2.47e−70
- CC_Count → t=0.0, F1≈0.577 / Acc≈0.406 / Prec≈0.406 / Rec=1.000; means 2.89 vs 1.58; p≈5.37e−74
- CT_Count → t=0.0, F1≈0.577 / Acc≈0.406 / Prec≈0.406 / Rec=1.000; means 2.51 vs 1.49; p≈2.36e−49
- CG_Count → t=0.0, F1≈0.577 / Acc≈0.406 / Prec≈0.406 / Rec=1.000; means 2.54 vs 3.66; p≈4.41e−47

Notes:
- Many single/dimer counts achieve their best at t=0 (classify all as “high”), yielding perfect recall but modest precision—useful as weak signals but not strong stand‑alone separators.
- Still, several counts show significant distribution shifts (very small p‑values), aligning with the mid‑3‑mer findings (e.g., enrichment of CC/CT and depletion of CG in high‑scoring sequences).

# Conclusions
- After tuning, the Full feature set generally delivers the strongest validation performance.
- Feature selection remains valuable for interpretability and compactness, even if RMSE isn’t always improved.
- Cache-first design speeds iteration and ensures reproducibility.

---
# Next Steps
- GroupKFold by `Experiment` to avoid cross-experiment leakage.
- Try DART booster to further reduce overfitting.
- Feature engineering: positional patterns, interactions, longer/variable motifs.
- Automated tuning (Optuna/Skopt) and model ensembling.

## Testing improvements with current data
- Stratified GroupKFold: group by `Experiment` and stratify by sequence-length bins (e.g., ≤33, 34–36, ≥37) to better match the external distribution; report mean±std across folds.
- External-length emulation: reweight or resample the validation set to match the external length histogram and report RMSE/R² on this "emulated external" split.
- Slice metrics: compute RMSE/R² by length bins, GC%, middle k-mer category, and by `Experiment`; add residuals vs. length and calibration curves.
- Negative controls: shuffled-label baseline and sequence-scrambled controls to confirm signal vs. leakage.
- Leakage checks: deduplicate exact and reverse-complement duplicates across train/val; ensure no cross-experiment contamination.
- Confidence intervals: bootstrap the validation set (1,000× if fast; 200× minimal) to report 95% CIs for RMSE/R²; sweep 5–10 random seeds.
- Nested CV for tuning: inner loop for hyperparameters, outer loop for unbiased performance.
- Robustness: ablate top-N important features and add small input noise to test stability; report ΔRMSE/ΔR².
- Data-quality: flag saturated `Binding Affinity` (=65535) rows; analyze separately or cap/normalize consistently with training.
- Tests for preprocessing: unit tests for feature extractors and a data-contract test that validates expected columns/scales before training.
