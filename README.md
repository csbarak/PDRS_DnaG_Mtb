# Primases-Project

Bioinformatics pipeline for comparative analysis of DNA primase sequence recognition. Combines high-throughput protein binding microarray (PBM) data with machine learning (XGBoost, SHAP, MI) and reinforcement-learning sequence generation to decode the DNA recognition preferences of bacterial DNA primases.

Primary organism: *Mycobacterium tuberculosis* DnaG. Additional primases analysed: *S. aureus*, *Y. pestis*, *B. anthracis*, *F. tularensis*, and bacteriophage T7 (pipeline-validation control).

## Installation

Requires Python 3.10.

```bash
git clone https://github.com/galeng1/Primases-Project.git
cd Primases-Project
pip install -r requirements.txt
```

All dependencies are pinned to the versions used to produce the manuscript figures. Different versions may shift numeric outputs even with the same random seed.

## Quickstart

Run a single flow:

```bash
python mainClass.py --flow eda --config config/DNASequenceAnalysisConfiguration.yaml
```

Chain multiple flows in one invocation:

```bash
python mainClass.py --flow eda stats baseline_comp_withCV
```

Use a different primase config:

```bash
python mainClass.py --flow eda --config config/T7_700_new_config.yaml
```

## Reproducibility

Every flow accepts a `--seed N` flag (default `42`) that pins all random number generators (Python `random`, NumPy, Optuna sampler, XGBoost `random_state`). With pinned dependencies (`requirements.txt`) and a fixed seed, CPU runs produce byte-identical output. GPU runs (`use_gpu=True` in the flow API) may show sub-1e-7 numerical drift from CUDA atomic-add ordering; use CPU for strict reproducibility.

```bash
# Reproduce paper results
python mainClass.py --flow eda stats pca_clustering optuna_tuning shape_model --seed 42
```

## Flow catalogue

The pipeline exposes ~40 flows covering preprocessing, EDA, feature engineering, modelling, sequence generation, and experimental-validation analyses. See [`FLOW_GUIDE.md`](FLOW_GUIDE.md) for what each flow does, what files it produces, and how the flows depend on each other.

Headline flows used for the paper:

| Flow | Purpose |
|---|---|
| `eda` | Sequence-composition analysis (nucleotide, dinucleotide, k-mer correlations) |
| `pca_clustering` | PCA + K-means (k=8) on k-mer space |
| `optuna_tuning` | XGBoost hyperparameter search (100 trials) |
| `baseline_comp_withCV` | Train + 5-fold CV comparison of Linear Regression / EBM / XGBoost on held-out validation set |
| `model_comparison` | Full Linear / EBM / XGBoost comparison across feature subsets (produces Table 2) |
| `shape_model` | Train the stacking-augmented model (372 features) and evaluate on validation set |
| `cluster_diagnostics` | Per-cluster residual analysis (PBM dynamic-range ceiling) |
| `generate_seq` | RL-based candidate sequence generation |
| `experimental_validation` | 59-oligo genomic activity panel analysis |
| `candidate_comparison` | RL Top-8 vs Worst-4 quantitative comparison |

**Train / validation split.** The 60/20/20 train/val/test split is precomputed and committed to the repo: `data/primase_{ORGANISM}_{NUMBER}_train_data.csv`, `..._val_data.csv`, `..._test_data.csv`. All training flows read these files directly (no on-the-fly resplitting), so re-running any flow with the same `--seed` and the same input CSVs yields identical models. To analyse a new primase, drop new train/val/test CSVs into `data/` and point a config YAML at them.

## Data

PBM data, train/val/test splits, and QC outputs live under `data/`. The repo's `data/.gitignore` allowlists the train/val/test CSVs (`primase_*_train_data.csv`, `primase_*_val_data.csv`, `primase_*_test_data.csv`) and the `Primase_QC/` processed outputs. Large raw `*_gpr_files/` and intermediate `*_aggregated*.csv` files are excluded.

## Configuration

YAML configs in `config/` control which primase to analyse, output paths, hyperparameters, and per-flow parameters. The default is `config/DNASequenceAnalysisConfiguration.yaml` (MT DnaG primase).

## Repository layout

```
mainClass.py                 Entry point, dispatches --flow to manager methods
src/
  core/
    PrimaseDataWorkflow.py   Main manager class (mixins below)
    workflows/               Mixin modules grouping related flows
      eda_workflows.py
      feature_workflows.py
      model_workflows.py
      sequence_workflows.py
  preprocessing/             PBM QC, feature engineering, correlation filtering
  modeling/                  XGBoost training, cluster-aware ensemble, RL
  analysis/                  EDA, statistical tests, PCA, plotting
  utils.py                   Shared utilities (seeds, journal-style plots)
config/                      YAML configs (one per primase)
data/                        PBM data, train/val/test splits, QC outputs
results/                     Per-primase analysis outputs (created at runtime)
docs/                        Additional documentation
FLOW_GUIDE.md                Detailed flow reference
```

## Documentation

- [`FLOW_GUIDE.md`](FLOW_GUIDE.md) - every flow, its inputs, outputs, and dependencies
- [`docs/junior_guide_flows.md`](docs/junior_guide_flows.md) - friendlier walk-through for new contributors
- [`docs/executive_summary.md`](docs/executive_summary.md) - high-level project summary

## Citation

Manuscript in preparation. Update with citation once accepted.
