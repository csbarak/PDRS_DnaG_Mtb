# DNA primase sequence recognition

How does a bacterial DNA primase choose where to start a primer? This repository holds the
computational analysis behind that question for *Mycobacterium tuberculosis* DnaG: protein
binding microarray measurements, the models trained on them, the sequences those models
designed, and the bench experiments that tested the predictions.

```bash
python run_pipeline.py --primase MT
```

## The question

DnaG primase must find a start site on single-stranded DNA. A short recognition
trinucleotide is known to matter, but it does not explain which sites are actually used:
identical trinucleotides behave very differently depending on what surrounds them.

This analysis separates the two contributions and measures each one:

- **The centre.** Probes whose central trinucleotide contains a 5'-GC-3' dinucleotide step
  show binding **11.3%** higher than probes with neither a GC nor a CG step
  (p = 5.2e-24, Cohen's d = 0.26). For a CG-only centre, the internal control, **no
  statistically significant difference from the neither-step group was detected**
  (+0.3%, p = 0.757). This is an association across probes, not a requirement: a GC step
  is enriched among strong binders, not obligatory for binding.
- **The flanks.** G+T-rich flanking composition is also associated with higher binding.
  Both properties are associated with binding; this analysis does not establish that their
  contributions are independent, additive, or mutually compensating.

![GC step, CG-only control and all other centers](docs/img/pipeline/synthesis_1.jpg)

*GC step, CG-only control and all other centres. M. tuberculosis DnaG, full run of
2026-12-20.*

*M. tuberculosis* DnaG is the subject. Bacteriophage **T7 is the positive control**: the
pipeline recovers T7's known GTC recognition site from the data alone, without being told
to look for it.

## The data

Protein binding microarray, *M. tuberculosis* DnaG at 5 µM, scanned on a GenePix 4400 at
488 nm with three PMT gain settings (500, 600 and 700), written as GenePix `.gpr`.

| | |
|---|---|
| Raw spots per array | 180,880 |
| Designed library | 175,104 (29,184 unique probes x 6 replicates) |
| After replicate aggregation | 29,184 |
| After quality control | **25,169** |
| Frozen split (train / validation / reserved) | **15,102 / 5,034 / 5,033** |

Each probe is a 30-mer: 15 nt of 5' flank, a 3 nt centre, 12 nt of 3' flank. The two
flanks are of unequal length, so a 5'/3' difference in the results is confounded with that
difference and does not establish a reading direction.

The three PMT gain settings are **separate measurement conditions, not replicates**, and
are never pooled.

## The workflow

```mermaid
flowchart TD
    A["Raw GenePix array<br/>180,880 spots"] --> B["qc<br/>corners, controls, saturation,<br/>replicate aggregation, outlier filtering"]
    B --> C["split<br/>deterministic 3:1:1 by rank<br/>15,102 / 5,034 / 5,033"]
    C --> D["eda · stats · deep_eda · robust_centers<br/>composition, per-centre statistics,<br/>enrichment with BH correction"]
    C --> E["features and clusters<br/>k-mer counts, stacking descriptors,<br/>MinMaxScaler to KMeans k=8"]
    D --> F["models<br/>XGBoost, locked hyperparameters, seed 42<br/>validation R2 0.7240"]
    E --> F
    E --> G["cluster-specific models<br/>one model per cluster"]
    F --> H["synthesis · center_validation<br/>the two-signal result"]
    G --> H
    H --> I["generate_seq<br/>model-guided greedy optimisation<br/>8 maximizers + 4 minimization controls"]
    I --> K["candidate_comparison<br/>the 12 designed templates at the bench<br/>Spearman rho +0.622, p 0.031"]
    C --> J["experimental_validation<br/>retrospective: 59 genomic oligonucleotides<br/>Mann-Whitney p 0.0096"]

    L["reserved split<br/>5,033 probes"]:::sealed
    classDef sealed fill:#fff,stroke:#c00,stroke-dasharray:4 3,color:#c00
```

The **reserved split is sealed**: no stage of this workflow opens, inspects or evaluates it.
Reported model performance is **validation** performance, a selection-time figure, and is
never described as independent test performance.

The default workflow is **26 stages** in 7 groups. [`docs/PIPELINE.md`](docs/PIPELINE.md)
lists every one with its inputs, outputs and expected result, and is generated from the
stage definitions so it cannot drift from what runs.

| Group | Stages |
|---|---|
| From the array to a dataset | `qc`, `split` |
| What the data looks like | `eda`, `stats`, `deep_eda`, `robust_centers` |
| Features and clusters | `baseline_comp_withCV`, `enhanced_best`, `pca_clustering`, `cluster_viz` |
| Models | `model_comparison`, `final_test_val`, `advanced_eda`, `feature_reduction`, `shape_eda`, `shape_model` |
| Do the clusters matter for prediction? | `cluster_diagnostics`, `improved_cluster`, `cluster_weighted`, `cluster_id_onehot`, `cluster_id_ordinal` |
| The two-signal model | `synthesis`, `center_validation` |
| Sequence design and bench experiments | `generate_seq` and `candidate_comparison` (the 12 designed templates); `experimental_validation` (the retrospective 59 genomic oligonucleotides, which the design did not produce) |

Three further stages are **optional**: whole-genome scanning and a MongoDB export. They
reproduce no reported result, are left out of a default run, and are documented in
[`docs/OPTIONAL_INFRASTRUCTURE.md`](docs/OPTIONAL_INFRASTRUCTURE.md).

## Sequence design

The designed sequences come from **steepest-ascent hill climbing against the frozen
model**, not reinforcement learning, whatever the archived column names suggest. Every single-nucleotide neighbour of the free
positions is enumerated (27 free positions x 3 substitutions = 81, with the centre fixed),
scored, and the best taken only if it strictly improves; the search stops at a local
optimum. The historical names `simple_rl` and `RL_Median` are kept so archived output
stays readable.

Twelve designed templates, eight maximizers and four minimization controls, were
synthesised and tested by primer extension (`candidate_comparison`). Predicted binding and
measured activity correlate at **Spearman rho = +0.622, p = 0.031** (permutation p = 0.034,
bootstrap 95% CI [-0.004, +0.936]). With 12 templates that interval is wide, and the result
is stated with the interval rather than without it. This is a prospective test of
predictions, and the correlation is an association between predicted binding and measured
activity rather than a demonstration of mechanism.

A separate, **retrospective** analysis (`experimental_validation`) covers a panel of 59
oligonucleotides taken from the *M. tuberculosis* genome. That panel predates this work and
was **not** produced by the sequence design above; it tests whether the centre signal is
visible in sequences the design never touched (Mann-Whitney p = 0.0096,
rank-biserial +0.394).

## Installation

Python 3.10.

```bash
git clone https://github.com/galeng1/Primases-Project.git
cd Primases-Project
pip install -r requirements.txt
```

Versions are pinned to those used for the manuscript figures; other versions can shift
numeric output even with the same seed. No database and no `pymongo` are needed.

## Reproducing a result

```bash
python run_pipeline.py --primase MT --status      # what this results folder holds
python run_pipeline.py --primase MT --resume      # run only what is missing
python run_pipeline.py --primase MT --skip-slow   # about 41 min, without the two long stages
python run_pipeline.py --primase MT --dry-run     # show what would run

python -m tests.thesis_report --results <results-dir>   # run vs the reported numbers
PRIMASE_RESULTS=<results-dir> pytest tests
```

A full default run takes about 4.5 h; two stages account for most of it. Every run writes
`<results>/<dataset>_train_data/_pipeline/RUN_REPORT.md` and one log per stage.

## Documentation

| If you are | Read |
|---|---|
| reviewing the science | [docs/REVIEWER_GUIDE.md](docs/REVIEWER_GUIDE.md) - workflow, principal findings, per-finding commands, honest reproducibility status |
| looking for the code behind a result | [docs/FUNCTION_REFERENCE.md](docs/FUNCTION_REFERENCE.md) - 21 topics, each function with its inputs, assumptions and command |
| checking a specific number | [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) - every claim traced to function, input, output, command, verification status |
| reproducing a figure or table | [REPRODUCE.md](REPRODUCE.md) - figure by figure, table by table |
| following the pipeline | [docs/PIPELINE.md](docs/PIPELINE.md) - every stage, generated from the code |
| changing the code | [docs/DEVELOPER_GUIDE.md](docs/DEVELOPER_GUIDE.md) - architecture, where new analysis belongs, look-alike quantities |
| running the optional analyses | [docs/OPTIONAL_INFRASTRUCTURE.md](docs/OPTIONAL_INFRASTRUCTURE.md) - genome scanning, MongoDB |
| auditing a changed value | [docs/internal/SCIENTIFIC_CHANGELOG.md](docs/internal/SCIENTIFIC_CHANGELOG.md) - the internal audit record |
| reading the research as a walkthrough | [notebooks/README.md](notebooks/README.md) - eight Jupyter notebooks, outputs saved, readable without running anything |

## Research notebooks

[`notebooks/`](notebooks/) holds a chronological walkthrough of the analysis: eight
Jupyter notebooks that state a research question, call the project's own functions from
`src/`, show the numbers and figures those calls produce, and interpret them with their
limitations. **The outputs are saved in the notebooks**, so they can be read on GitHub
without installing or running anything.

| # | Notebook | Topic |
|---|---|---|
| 01 | [Data and Quality Control](notebooks/01_Data_and_Quality_Control.ipynb) | array composition, replicate aggregation, QC, the frozen split |
| 02 | [T7 Positive Control](notebooks/02_T7_Positive_Control.ipynb) | recovering the known GTC recognition trinucleotide |
| 03 | [Central GC Recognition](notebooks/03_Central_GC_Recognition.ipynb) | the strict GC step, the CG-only control, group statistics |
| 04 | [GT and Flanking Context](notebooks/04_GT_and_Flanking_Context.ipynb) | four distinct GT quantities, non-monotonic flanking marginals |
| 05 | [Features and Clustering](notebooks/05_Features_and_Clustering.ipynb) | 336 k-mer counts, ATGC ordering, k = 8, the label correction |
| 06 | [Machine Learning](notebooks/06_Machine_Learning.ipynb) | cross-validation, four distinct refits, feature importance |
| 07 | [Sequence Optimization](notebooks/07_Sequence_Optimization.ipynb) | steepest-ascent hill climbing, candidates, seed stability |
| 08 | [Experimental Validation](notebooks/08_Experimental_Validation.ipynb) | the 12 prospectively designed templates, kept separate from the retrospective 59 genomic oligonucleotides, which the design did not produce |

Every result is labelled **RECOMPUTED**, **ARCHIVE-VERIFIED** or **EXISTING FIGURE**, so
a freshly computed number is never mistaken for an archived one. A missing artifact is
reported rather than substituted. Notebooks 01, 03, 04 and 08 run on committed data
alone; the rest read archived result trees via `PRIMASE_RESULTS` and `PRIMASE_RUNS`.

Optional dependencies: `pip install -r requirements-notebooks.txt`. Reading them needs
nothing. The notebooks add no scientific code: they call the same functions the pipeline
does, and the reserved split is not opened by any of them.

## Data availability

Tracked here: the frozen splits, quality-control outputs and bench-validation files for
*M. tuberculosis* and the T7 control, under `data/`.

Not tracked: raw array files (`data/*_gpr_files/`, about 1.9 GB) and the data of other
primases run in the lab (*S. aureus*, *Y. pestis*, *B. anthracis*, *F. tularensis*,
*M. smegmatis*, *E. coli*, *V. cholerae*), which stay local until published. Raw arrays are
available from the authors on request.

A clone therefore runs every stage except `qc` and `split`, which report `NOT VERIFIED` and
let the run continue from the committed splits.

To run from raw arrays you hold, point the primase profile at them. The committed profiles
use relative paths, and the profile loader expands `$VAR`, `${VAR}` and `~` in path values,
so raw data can stay outside the working copy without a machine-specific path being
committed:

```bash
export PRIMASE_RAW_DIR=/mnt/external/primase_raw
```

```yaml
# config/primases/MT.yaml
preprocessing:
  gpr_file:     ${PRIMASE_RAW_DIR}/MT_gpr_files/20250820_..._488_500_50_results_1-4- Mt.gpr
  sequence_map: ${PRIMASE_RAW_DIR}/Agilent_data/.../087730_D_SequenceList_20250429.txt
```

An undefined variable is left as written rather than expanding to nothing, so a missing
setting shows up as `${PRIMASE_RAW_DIR}/...` in the error instead of a path at the
filesystem root. The expandable keys and this behaviour are covered by
[`tests/test_external_data_paths.py`](tests/test_external_data_paths.py).

**The split is frozen.** `data/primase_MT_500_{train,val,test}_data.csv` is the exact split
behind every reported number. The `split` stage regenerates and compares it, and never
rewrites it.

## Reproducibility, honestly

- **Deterministic steps** - quality control, the split, EDA statistics, the GC-step
  statistic, clustering, the bench-validation statistics - reproduce the reported numbers
  exactly.
- **Seeded models** reproduce on the pinned library versions. A few baseline rows of the
  model table differ in the third decimal.
- **The Optuna search cannot be replayed.** It was originally run without a fixed seed. Its
  outcome is stored as locked parameters (`LOCKED_XGB_PARAMS` in `src/utils.py`), which is
  what every flow uses, so the *fit* reproduces even though the *search* does not.
- **One historical value is not fully explained.** A cluster-specific validation R² of
  0.045 in an early run has not been reproduced. The defect behind it is understood and
  fixed: validation cluster labels had gone stale. With the correct labels the figure is
  0.7166, a complete historical run gives 0.7095, and the thesis reports 0.703. The
  residual gap is recorded rather than explained away. See
  [docs/CLUSTER_LABEL_VERIFICATION.md](docs/CLUSTER_LABEL_VERIFICATION.md).
- **From-raw reproduction needs the raw arrays**, which are not in this repository. With a
  clone alone, `qc` and `split` verify against the committed splits instead of rebuilding
  from the instrument files.
- **Validation R² is not test performance.** The reserved split is sealed; `run_final_test`
  refuses to evaluate it unless explicitly unsealed with an environment variable.

`python -m tests.thesis_report` lists every difference between a finished run and the
reported numbers, including those described above.

## Tests

```bash
pytest tests/test_pipeline_unit.py                      # fast, no run needed
PRIMASE_RESULTS=<results-dir> pytest tests              # also checks a finished run
```

The suite fails if a stage is added without documentation, if `docs/PIPELINE.md` is stale,
if the function reference cites something that no longer exists, if a genome or database
stage reappears in the default workflow, or if the reserved split is opened.

## Citation

Manuscript in preparation. This section will carry the citation once it is accepted.

## License

See [LICENSE](LICENSE).
