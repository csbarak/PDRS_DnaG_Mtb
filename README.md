# Primases-Project

Bioinformatics pipeline for comparative analysis of DNA primase sequence recognition. Combines high-throughput protein binding microarray (PBM) data with machine learning (XGBoost, SHAP, MI) and greedy local search over sequence space to decode the DNA recognition preferences of bacterial DNA primases.

Primary organism: *Mycobacterium tuberculosis* DnaG, with bacteriophage T7 as a
pipeline-validation control (the pipeline recovers T7's known GTC recognition
site from the data alone). Other primases (*S. aureus*, *Y. pestis*,
*B. anthracis*, *F. tularensis*) have been run in the lab; their data is not in
this repository yet.

One command runs the whole analysis for one primase:

```bash
python run_pipeline.py --primase MT
```

## Documentation

Start with the document that matches why you are here.

| If you are | Read | It gives you |
|---|---|---|
| **reviewing the science** | [docs/REVIEWER_GUIDE.md](docs/REVIEWER_GUIDE.md) | the workflow, the principal findings with the function behind each, safe per-finding commands, and an honest reproducibility status |
| **checking a specific number** | [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) | every quantitative claim traced to function, input, output, command and verification status |
| **reproducing a figure or table** | [REPRODUCE.md](REPRODUCE.md) | figure-by-figure and table-by-table commands |
| **following the pipeline** | [docs/PIPELINE.md](docs/PIPELINE.md) | all 29 stages in order, with inputs, outputs and expected results (generated from the stage definitions) |
| **auditing a change in a reported value** | [docs/internal/SCIENTIFIC_CHANGELOG.md](docs/internal/SCIENTIFIC_CHANGELOG.md) | the internal audit record: what changed during manuscript preparation, and why |
| **changing the code** | [docs/DEVELOPER_GUIDE.md](docs/DEVELOPER_GUIDE.md) | the mixin architecture, where new analysis belongs, the look-alike quantities that must not be conflated, and the known open issues |

The reserved test split is never evaluated by `run_pipeline.py`, and no reproduction step
requires it. Validation R-squared is a selection-time figure, not an independent test score.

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
python run_pipeline.py --primase MT --status      # what this results folder already holds
python run_pipeline.py --primase MT --resume      # run only what is still missing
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
python mainClass.py --flow eda stats baseline_comp_withCV --seed 42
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
  `src/utils.py`), which is what every flow uses. Sequence optimization on a
  GPU also varies slightly between runs.

**Verified on 2026-12-21.** The branch was cloned from GitHub into an empty
directory and run with `--skip-slow`: 24 stages finished OK, `qc` and `split`
reported `NOT VERIFIED` because the raw array file is not in git, nothing
failed, and all 68 comparable numbers were identical to the run in the original
working copy. The genome-stage outputs were byte-identical.

Check a finished run against the numbers in the thesis:

```bash
python -m tests.thesis_report --results results
PRIMASE_RESULTS=results pytest tests
```

**The held-out test split is not touched by `run_pipeline.py`.** The final model
is checked on the validation split only (`final_test --val-only`).

## What a run produces

Every stage, what it does, which files to open afterwards and what a healthy
run looks like, with figures from a full run, is in
[`docs/PIPELINE.md`](docs/PIPELINE.md). That document is generated from the
code, so it cannot drift from what actually runs.

Short version of the 28 stages:

| Group | Stages |
|---|---|
| From the array to a dataset | `qc`, `split` |
| What the data looks like | `eda`, `stats`, `deep_eda`, `robust_centers` |
| Features and clusters | `baseline_comp_withCV`, `enhanced_best`, `pca_clustering`, `cluster_viz` |
| Models | `model_comparison`, `final_test_val`, `advanced_eda`, `feature_reduction`, `shape_eda`, `shape_model` |
| Do the clusters matter? | `cluster_diagnostics`, `improved_cluster`, `cluster_weighted`, `cluster_id_onehot`, `cluster_id_ordinal` |
| The two-signal model | `synthesis`, `center_validation` |
| Sequence design and bench validation | `generate_seq`, `experimental_validation`, `candidate_comparison` |
| Genome | `kmer_genome_distribution`, `genome_recognition_frequency` |

A single flow can also be run on its own with `mainClass.py --flow <name>`.
`mainClass.py` accepts a few further flows that are not part of the unified run
(earlier experiments and the one-time test evaluation); they are listed at the
end of `docs/PIPELINE.md`.

## Pulling an array from MongoDB

The lab keeps every scanned spot of every array in MongoDB
(`scripts/import_data_to_db.py`). No stage reads that database directly: a
result that depends on the state of a live database cannot be regenerated
later. The optional `db_export` stage is the bridge. Give a primase profile a
`source.mongo` section (there is a commented example in
`config/primases/MT.yaml`), and the stage runs one query, writes the answer as
a GenePix file, and records the query, the server, the document count and the
SHA-256 of what it wrote. Everything after it reads that file.

```bash
pip install pymongo                                   # optional dependency
export PRIMASE_MONGO_URI='mongodb://user:pass@host:27017'
python run_pipeline.py --primase MT --stages db_export qc split
```

Credentials are read from the environment variable the profile names; they are
never written into the profile, the report or the log.

## Data

Train, validation and test splits, QC outputs and the bench-validation files
live under `data/`. Only the two primases of the manuscript, *M. tuberculosis*
and the T7 control, are tracked in git; data of the other primases that have
been run in the lab stay local until they are published. Large raw array files
(`*_gpr_files/`) are never tracked, so a clone can run every stage except `qc`,
which reports `NOT VERIFIED` and lets the run continue on the committed splits.

**The split is frozen.** `data/primase_MT_500_{train,val,test}_data.csv` is the
exact split the thesis used. The `split` stage regenerates it from the raw array
file and compares, but never rewrites it.

## Configuration

Two levels:

- `config/primases/<NAME>.yaml` - one file per primase: raw array file, sequence
  list, QC thresholds, bench-data inputs, which stages to skip. This is what
  `run_pipeline.py --primase` reads, and adding a primase means adding one of
  these (see the last section of `docs/PIPELINE.md`).
- `config/DNASequenceAnalysisConfiguration.yaml` and
  `config/T7_700_new_config.yaml` - the analysis settings (feature engineering,
  model and flow parameters) that the profile points at and that
  `mainClass.py --config` takes directly.

## Repository layout

```
run_pipeline.py              One command per primase: runs every stage in order
mainClass.py                 Dispatches a single --flow to manager methods
src/
  pipeline/                  The unified run: stage list, primase profiles,
                             preprocessing stages, runner, doc generator
  core/
    PrimaseDataWorkflow.py   Manager class; the flows live in the mixins below
    workflows/               eda_, feature_, model_, sequence_, validation_,
                             genome_frequency_workflows.py
  preprocessing/             Array QC, feature engineering, correlation filtering
  modeling/                  XGBoost training, cluster-aware models, sequence design
  analysis/                  EDA, statistical tests, PCA, plotting
  utils.py                   Seeds, the locked XGBoost parameters, plot style
config/                      Analysis configs; config/primases/ one profile per primase
tests/                       Unit tests and the thesis-number regression
scripts/                     Stand-alone figure and helper scripts
data/                        Splits, QC outputs, bench-validation data
docs/                        PIPELINE.md and its figures
results/                     Analysis outputs (created at runtime)
```

## Documentation

- [`docs/PIPELINE.md`](docs/PIPELINE.md) - how to run it, what every stage does,
  what to expect, with figures. Start here.
- [`REPRODUCE.md`](REPRODUCE.md) - which stage produces which figure and table of
  the manuscript.

## Tests

```bash
pytest tests/test_pipeline_unit.py          # fast, no run needed
PRIMASE_RESULTS=<results-dir> pytest tests   # also checks the numbers of a finished run
python -m tests.thesis_report --results <results-dir>
```

The unit tests also fail if a stage is added without documenting it, or if
`docs/PIPELINE.md` is out of date.

## Citation

Manuscript in preparation. Update with citation once accepted.
