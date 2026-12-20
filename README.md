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

Run the whole analysis for one primase, from the raw array file to the last figure:

```bash
python run_pipeline.py --primase MT               # everything (about 4.7 h; two stages take most of it)
python run_pipeline.py --primase MT --skip-slow   # about 50 min, without the two long stages
python run_pipeline.py --primase MT --dry-run     # show what would run
python run_pipeline.py --list                     # available primases and stages
```

Each primase is described by one file in `config/primases/`. The stages, their
order, their prerequisites and the files each one must produce are listed in
[`docs/PIPELINE.md`](docs/PIPELINE.md). Every run writes a report
(`<results>/<dataset>_train_data/_pipeline/RUN_REPORT.md`) and one log per stage.

A single flow can still be run directly:

```bash
python mainClass.py --flow eda --config config/DNASequenceAnalysisConfiguration.yaml
python mainClass.py --flow eda stats baseline_comp_withCV
python mainClass.py --flow eda --config config/T7_700_new_config.yaml
```

## Reproducibility

What reproduces, and how closely:

- **Deterministic steps** (QC, the train/validation/test split, EDA statistics,
  the GC-step statistic, clustering, the bench-validation statistics) reproduce
  the reported numbers exactly.
- **Seeded models** (XGBoost with the locked hyperparameters, seed 42) reproduce
  on the same library versions (`requirements.txt`). A few baseline rows of
  the model table differ from the reported values in the third decimal.
- **Corrected since the thesis:** the per-cluster validation R2 values and the
  cluster-intervention deltas were originally computed with outdated validation
  cluster labels. The pipeline now derives the labels from the saved clustering,
  so these numbers differ from the reported ones (the overall R2 does not).
  `python -m tests.thesis_report` lists every such difference.
- **Not reproducible by construction:** the original Optuna hyperparameter search
  was run without a fixed seed, so the search itself cannot be replayed. Its
  result is stored as the locked parameters (`LOCKED_XGB_PARAMS` in
  `src/utils.py`), which is what every flow uses. RL sequence generation on a
  GPU also varies slightly between runs.

Check a finished run against the numbers in the thesis:

```bash
python -m tests.thesis_report --results results
PRIMASE_RESULTS=results pytest tests
```

**The held-out test split is not touched by `run_pipeline.py`.** The final model
is checked on the validation split only (`final_test --val-only`).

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
run_pipeline.py              One command per primase: runs every stage in order
mainClass.py                 Dispatches a single --flow to manager methods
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
  pipeline/                  Stage list, primase profiles, runner (used by run_pipeline.py)
config/                      Analysis configs; config/primases/ holds one profile per primase
tests/                       Unit tests and thesis-number regression checks
data/                        PBM data, train/val/test splits, QC outputs
results/                     Per-primase analysis outputs (created at runtime)
docs/                        Additional documentation
FLOW_GUIDE.md                Detailed flow reference
```

## Documentation

- [`FLOW_GUIDE.md`](FLOW_GUIDE.md) - every flow, its inputs, outputs, and dependencies
- [`docs/junior_guide_flows.md`](docs/junior_guide_flows.md) - friendlier walk-through for new contributors
- [`docs/PIPELINE.md`](docs/PIPELINE.md) - the unified run: stages, prerequisites, outputs (generated from the code)
- [`REPRODUCE.md`](REPRODUCE.md) - which stage produces which figure and table

## Citation

Manuscript in preparation. Update with citation once accepted.
