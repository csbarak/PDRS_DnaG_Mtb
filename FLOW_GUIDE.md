# Pipeline Flow Guide

How to run each flow, what it does, where results go, and how flows connect.

## Quick Start

```bash
cd "/mnt/c/Users/Gal/Desktop/Ben Gurion/Barak/Project/project to github"
python mainClass.py --flow <flow_name> --config config/DNASequenceAnalysisConfiguration.yaml
```

You can chain multiple flows:
```bash
python mainClass.py --flow eda stats baseline_comp_withCV
```

---

## Architecture After Refactor

```
mainClass.py                          <-- Entry point, dispatches --flow to methods
  |
  v
SequenceAnalysisManager               <-- src/core/PrimaseDataWorkflow.py (991 lines)
  |   Core: __init__, load_data, _train_model, _evaluate_model, save_results
  |
  |-- inherits EdaWorkflowsMixin       <-- src/core/workflows/eda_workflows.py
  |-- inherits FeatureWorkflowsMixin   <-- src/core/workflows/feature_workflows.py
  |-- inherits ModelWorkflowsMixin     <-- src/core/workflows/model_workflows.py
  |-- inherits SequenceWorkflowsMixin  <-- src/core/workflows/sequence_workflows.py
  |-- inherits ValidationWorkflowsMixin<-- src/core/workflows/validation_workflows.py
```

All methods are accessible the same way as before. `manager.run_eda_flow()` works whether
the method lives in `PrimaseDataWorkflow.py` or in `eda_workflows.py`.

---

## Flow Map: The Full Pipeline

```
PHASE 1: UNDERSTAND THE DATA
  eda ──> stats ──> bio_eda ──> deep_eda / advanced_eda
   |
   v
PHASE 2: FEATURE ENGINEERING
  extract ──> features ──> analyze ──> select
   |
   v
PHASE 3: MODEL TRAINING & COMPARISON
  baseline ──> baseline_comp ──> baseline_comp_withCV ──> optuna_tuning
   |                                                          |
   v                                                          v
  enhanced_best                                     (best XGB params)
   |                                                          |
   v                                                          v
  model_comparison ──> shape_model ──> feature_reduction
   |
   v
PHASE 4: CLUSTERING
  pca_clustering ──> assign_val_clusters ──> cluster_training ──> improved_cluster
   |
   v
  cluster_viz
   |
   v
PHASE 5: DEEP ANALYSIS (uses trained model)
  model_analysis ──> k-mer_window ──> residuals ──> synthesis ──> robust_centers
   |
   v
  shape_eda ──> swaps
   |
   v
PHASE 6: SEQUENCE GENERATION & VALIDATION
  generate_seq ──> center_validation ──> candidate_comparison
   |                                          |
   v                                          v
  feature_ranking                    experimental_validation
```

---

## All Flows — Detailed Reference

### PHASE 1: Understand the Data

| Flow | Command | Method | File |
|------|---------|--------|------|
| `eda` | `--flow eda` | `run_eda_flow()` | eda_workflows.py |
| `stats` | `--flow stats` | `run_statistical_tests_flow()` | eda_workflows.py |
| `bio_eda` | `--flow bio_eda` | `run_biological_eda_analysis()` | eda_workflows.py |
| `deep_eda` | `--flow deep_eda` | `run_deep_eda()` | eda_workflows.py |
| `advanced_eda` | `--flow advanced_eda` | `run_advanced_eda()` | eda_workflows.py |
| `swaps` | `--flow swaps` | `run_nucleotide_swap_analysis_flow()` | eda_workflows.py |

**`eda`** — First flow to run. Generates score distributions, k-mer frequencies, position-specific
analysis, nucleotide composition plots. No dependencies.
- Input: `data/primase_MT_500_train_data.csv`
- Output: `results/primase_MT_500_train_data/eda/`

**`stats`** — Runs Mann-Whitney U tests, Cliff's delta, multiple-testing correction on motifs found in EDA.
- Input: loaded data (call `load_data()` first, which mainClass.py does automatically)
- Output: `results/.../eda/` (statistical test results)

**`bio_eda`** — Center trinucleotide analysis, flanking composition, position-specific preferences.
- Output: `results/.../eda/`

**`deep_eda`** — Extended EDA: dinucleotide correlations, k-mer scatter, mid-kmer heatmaps.
- Output: `results/.../eda/`

**`advanced_eda`** — More granular analysis: per-position nucleotide effects, sequence logos.
- Output: `results/.../eda/`

**`swaps`** — Nucleotide swap analysis: what happens to predicted binding if you swap one nucleotide?
- Output: `results/.../swap/`

---

### PHASE 2: Feature Engineering

| Flow | Command | Method | File |
|------|---------|--------|------|
| `extract` | `--flow extract` | `run_feature_extraction_flow()` | feature_workflows.py |
| `features` | `--flow features` | (alias, same as extract) | feature_workflows.py |
| `analyze` | `--flow analyze` | `run_analyze_features_flow()` | feature_workflows.py |
| `select` | `--flow select` | `run_feature_selection_flow()` | feature_workflows.py |
| `feature_ranking` | `--flow feature_ranking` | `run_feature_ranking()` | feature_workflows.py |
| `select_tune` | `--flow select_tune` | `run_feature_selection_with_tuning()` | feature_workflows.py |

**`extract`** — Builds all features: one-hot encoding, k-mer counts (1-4), composition features, structural features. Creates the feature matrix used by all models.
- Output: `results/.../features/`

**`analyze`** — Analyzes feature distributions, correlations, mutual information with binding score.
- Output: `results/.../features/`

**`select`** — Feature selection: removes redundant/low-importance features.
- Output: `results/.../features/`

**`feature_ranking`** — Ranks top N features by importance across multiple methods (MI, SHAP, XGB importance).
- Extra arg: `--top-n 20` (default)
- Output: `results/.../features/`

**`select_tune`** — Feature selection + Optuna hyperparameter tuning combined.
- Output: `results/.../features/`

---

### PHASE 3: Model Training & Comparison

| Flow | Command | Method | File |
|------|---------|--------|------|
| `baseline` | `--flow baseline` | `run_baseline_flow()` | model_workflows.py |
| `baseline_comp` | `--flow baseline_comp` | `run_baseline_comparison_flow()` | model_workflows.py |
| `baseline_comp_withCV` | `--flow baseline_comp_withCV` | `run_baseline_comparison_with_cv()` | model_workflows.py |
| `enhanced_best` | `--flow enhanced_best` | `run_enhanced_features_on_best_model()` | feature_workflows.py |
| `optuna_tuning` | `--flow optuna_tuning` | `run_optuna_tuning()` | model_workflows.py |
| `model_comparison` | `--flow model_comparison` | `run_model_comparison()` | model_workflows.py |
| `quality_features_training` | `--flow quality_features_training` | `run_quality_filtered_model()` | model_workflows.py |
| `top_k_important_features_training` | `--flow top_k_important_features_training` | `run_top_k_important_features_model()` | feature_workflows.py |
| `shape_model` | `--flow shape_model` | `run_shape_augmented_model()` | model_workflows.py |
| `feature_reduction` | `--flow feature_reduction` | `run_feature_reduction_experiment()` | feature_workflows.py |
| `compare` | `--flow compare` | `run_comparative_model_evaluation()` | model_workflows.py |
| `train` | `--flow train` | `run_train_test_flow()` | PrimaseDataWorkflow.py (core) |

**`baseline`** — Trains XGBoost with default params on k-mer counts. The starting point.
- Output: `results/.../models/`, `results/.../baseline_comparison/`

**`baseline_comp`** — Compares XGBoost vs Ridge vs other models on same features.
- Output: `results/.../baseline_comparison/`

**`baseline_comp_withCV`** — Same comparison but with 5-fold cross-validation (more reliable).
- Output: `results/.../baseline_comparison/`

**`optuna_tuning`** — Bayesian hyperparameter optimization (100 trials). Biggest single improvement.
- Output: `results/.../models/` (saves best model + params)
- MT_500 result: R² 0.621 -> 0.725

**`model_comparison`** — Compares Linear/EBM/XGBoost across feature subsets. Uses Optuna params.
- Output: `results/.../models/`

**`shape_model`** — Adds 45 DNA shape features (Minor Groove Width, Roll, etc.) on top of k-mers.
- Output: `results/.../models/`

---

### PHASE 4: Clustering

| Flow | Command | Method | File |
|------|---------|--------|------|
| `pca_clustering` | `--flow pca_clustering` | `run_pca_clustering_analysis()` | eda_workflows.py |
| `assign_val_clusters` | `--flow assign_val_clusters` | `assign_validation_to_clusters()` | model_workflows.py |
| `cluster_training` | `--flow cluster_training` | `run_cluster_aware_training()` | model_workflows.py |
| `cluster_viz` | `--flow cluster_viz` | `run_cluster_visualization()` | model_workflows.py |
| `improved_cluster` | `--flow improved_cluster` | `run_improved_cluster_training()` | model_workflows.py |

**`pca_clustering`** — PCA dimensionality reduction + K-means clustering. Tests 4 encoding methods, finds optimal k.
- Output: `results/.../eda/` (PCA plots, cluster assignments)

**`assign_val_clusters`** — Assigns validation set sequences to the clusters found above.
- Depends on: `pca_clustering` (needs cluster assignments)

**`cluster_training`** — Trains separate XGBoost model per cluster.
- Depends on: `pca_clustering` + `assign_val_clusters`
- Output: `results/.../models/`

**`cluster_viz`** — Visualizes cluster properties: consensus motifs, score distributions.
- Depends on: `pca_clustering`

---

### PHASE 5: Deep Analysis

| Flow | Command | Method | File |
|------|---------|--------|------|
| `model_analysis` | `--flow model_analysis` | `run_model_deep_analysis()` | eda_workflows.py |
| `k-mer_window` | `--flow k-mer_window` | `analyze_sliding_window_kmers()` | eda_workflows.py |
| `residuals` | `--flow residuals` | `analyze_center_effect_via_residuals()` + `validate_centers_by_rescue_mutagenesis()` | eda_workflows.py + sequence_workflows.py |
| `synthesis` | `--flow synthesis` | `run_synthesis_analysis()` | eda_workflows.py |
| `robust_centers` | `--flow robust_centers` | `run_robust_centers_analysis()` | eda_workflows.py |
| `shape_eda` | `--flow shape_eda` | `run_shape_feature_eda()` | eda_workflows.py |

**`model_analysis`** — SHAP analysis, feature importance, prediction error analysis on trained model.
- Depends on: a trained model (run `baseline` or `optuna_tuning` first)

**`k-mer_window`** — Slides a window across the 30nt sequence to find which positions matter most.
- Output: `results/.../eda/`

**`residuals`** — Analyzes model prediction errors grouped by center trinucleotide. Then runs rescue mutagenesis (swap centers, see what happens).
- Output: `results/.../eda/`

**`synthesis`** — The two-signal analysis: GC-step center signal + GT flanking signal. Key paper result.
- Output: `results/.../eda/`

**`robust_centers`** — Tests which center trinucleotides maintain high binding regardless of flanking context.
- Output: `results/.../eda/`

**`shape_eda`** — Analyzes 161 DNA shape features and their correlation with binding.
- Output: `results/.../eda/`

---

### PHASE 6: Sequence Generation & Validation

| Flow | Command | Method | File |
|------|---------|--------|------|
| `generate_seq` | `--flow generate_seq` | `run_sequence_generation()` | sequence_workflows.py |
| `center_validation` | `--flow center_validation` | `run_center_validation()` | validation_workflows.py |
| `experimental_validation` | `--flow experimental_validation` | `run_experimental_validation()` | validation_workflows.py |
| `candidate_comparison` | `--flow candidate_comparison` | `run_candidate_comparison()` | sequence_workflows.py |

**`generate_seq`** — RL agent designs new DNA sequences optimized for high/low binding per center trinucleotide.
- Uses Optuna-tuned XGBoost as reward function
- Output: `results/.../models/` (candidate sequences CSV)

**`center_validation`** — Cross-primase comparison of center trinucleotide preferences (e.g., MT vs T7).
- Extra arg: `--compare-config config/T7_config.yaml`
- Output: `results/.../models/`

**`experimental_validation`** — Compares pipeline predictions against wet-lab gel electrophoresis results (59 oligos).
- Extra args: `--experimental-csv data/Filtered_Oligo_Data.csv`
- Output: `results/.../models/`

**`candidate_comparison`** — Compares RL-generated candidates against experimental results.
- Extra args: `--experimental-csv ... --candidates-csv ...`
- Output: `results/.../models/`

---

## Recommended Run Order (Full Pipeline)

For a **new primase** or **full re-run**, follow this order:

```bash
# Phase 1: Understand data
python mainClass.py --flow eda stats bio_eda

# Phase 2: Features
python mainClass.py --flow extract analyze

# Phase 3: Models (each depends on the previous)
python mainClass.py --flow baseline_comp_withCV
python mainClass.py --flow optuna_tuning
python mainClass.py --flow model_comparison
python mainClass.py --flow shape_model

# Phase 4: Clustering
python mainClass.py --flow pca_clustering
python mainClass.py --flow assign_val_clusters cluster_training

# Phase 5: Deep analysis
python mainClass.py --flow synthesis robust_centers shape_eda
python mainClass.py --flow k-mer_window residuals

# Phase 6: Generate & validate
python mainClass.py --flow generate_seq
python mainClass.py --flow center_validation
python mainClass.py --flow experimental_validation --experimental-csv data/Filtered_Oligo_Data.csv
```

Or run everything at once:
```bash
python mainClass.py --flow all
```

---

## Output Directory Structure

All results go under `results/primase_MT_500_train_data/` (name derived from config data_path):

```
results/primase_MT_500_train_data/
  eda/                    <-- EDA plots, stats, k-mer analysis, synthesis, shape
    mid_kmers/            <-- Mid-kmer heatmaps and rankings
  features/               <-- Feature matrices, importance rankings
  models/                 <-- Trained models (.pkl), predictions, RL candidates
  swap/                   <-- Nucleotide swap analysis
  baseline_comparison/    <-- Model comparison plots and tables
```

---

## Changing Primase / Data

Edit `config/DNASequenceAnalysisConfiguration.yaml`:
```yaml
data_path: "data/primase_MT_500_train_data.csv"      # <-- change this
val_data_path: "data/primase_MT_500_val_data.csv"     # <-- and this
```

Or pass via command line:
```bash
python mainClass.py --flow eda --data data/primase_T7_700_train_data.csv --val data/primase_T7_700_val_data.csv
```

Results will automatically go to a separate folder based on the data file name.

---

## Paper Figure Sources

Every figure in the paper comes from a pipeline flow:

| Paper Figure | Flow | Output File |
|-------------|------|-------------|
| Fig 1 — Pipeline schematic | (manual) | `fig_pipeline_schematic.jpg` |
| Fig 1b,c,d — T7 validation | `eda` (with T7 config) | `fig_t7_*` |
| Fig 2 — QC + distribution | `eda` | `fig_qc_panel.jpg`, `fig_score_distribution.jpg` |
| Fig 3 — GC step recognition | `synthesis` / `robust_centers` | `fig_top10_centers.jpg`, `fig_center_*` |
| Fig 4 — PCA + clusters | `pca_clustering` | `fig_pca_clusters_3d.jpg`, `fig_umap_*` |
| Fig 5 — XGBoost model | `model_comparison` / `model_analysis` | `fig_model_comparison.jpg`, `fig_shap_*` |
| Fig 6 — Two-signal model | `synthesis` | `fig_two_signal_model.jpg`, `fig_center_dinuc_step.jpg` |
| Fig 7 — RL + DNA shape | `generate_seq` / `shape_eda` | `fig_rl_*.jpg`, `fig_shape_*.jpg` |
| Fig 8 — Experimental validation | `experimental_validation` | `fig_exp_*.jpg`, `fig_gel_*.jpg` |
