# Reproducing the paper's results

This document maps every figure and table in the manuscript and supplementary
material to the exact pipeline command that produces the underlying result.

> **Note for reviewers.** This repository is a full research pipeline; only the
> flows listed here are needed to reproduce the paper. The published figures are
> the publication-polished versions of these outputs - the commands below
> regenerate the same data, statistics and plots that the figures are built from.
>
> **[CONFIRM]** tags mark flow assignments the authors should double-check before
> release (drafted from the Results-section structure; a few supplementary panels
> may come from a sibling flow).

## Setup

```bash
pip install -r requirements.txt            # pinned dependencies
# MT_500 (main organism):  config/DNASequenceAnalysisConfiguration.yaml
# T7 control:              config/T7_700_new_config.yaml
```

General form (deterministic with the fixed seed):

```bash
python mainClass.py --flow <FLOW> --config <CONFIG> --seed 42
```

Outputs are written under `results/<dataset>/<flow>/`. Data splits live in `data/`
(`primase_MT_500_{train,val,test}_data.csv`; 15,102 / 5,034 / 5,033 probes).

---

## One command

```bash
python run_pipeline.py --primase MT      # all stages, see docs/PIPELINE.md
python run_pipeline.py --primase T7      # the control primase
python -m tests.thesis_report --results results   # run vs reported numbers
```

The tables below say which stage (flow) is behind each figure, for running one
part on its own.

## Preprocessing

Stages `qc` and `split` of `run_pipeline.py` (code in `src/pipeline/preprocess.py`,
which calls `src/preprocessing/Pbm_preprocessing_pipeline.py` and
`src/preprocessing/preprocessing_for_flow.py`).

| Stage | Produces |
|------|----------|
| `qc` | Raw GPR -> QC'd per-probe scores and the QC figures (controls, saturation, STD+median filtering, composition), in `<results>/<dataset>/preprocessing/` |
| `split` | 60/20/20 split by rank modulo 5. For M. tuberculosis the split committed in `data/` is frozen: the stage regenerates it from the raw file, checks it is identical, and never rewrites it |

The lab-validated RL candidates (`lab_validation_candidates.csv`) were produced by
the earlier generator `src/core/generate_sequences.py`; `--flow generate_seq`
is the current implementation of the same design loop.

---

## Main figures

| Fig | Label | What it shows | Flow / command | Notes |
|-----|-------|---------------|----------------|-------|
| 1 | `fig:t7_validation` | T7 pipeline validation (recovers GTC; RL -> 93-97% G+T) | `--flow eda generate_seq --config config/T7_700_new_config.yaml` | Run on the **T7** config |
| 2 | `fig:dataset` | PBM dataset overview; binding-score distribution (panel b) | `--flow eda` | Panel a is a FigureLab schematic (not code) |
| 3 | `fig:clustering` | PCA, k=8 selection, UMAP, per-cluster violins | `--flow pca_clustering` | |
| 4 | `fig:model` | Model architecture comparison (a) + stacking-augmented model (b) | `--flow model_comparison` (a) + `--flow shape_model` (b) | a = Table 1 source too |
| 5 | `fig:twosignal` | GC-step center ranking + two-signal decomposition (5x5 heatmap) | `--flow synthesis` (decomposition) + `--flow center_validation` (center ranking/enrichment, panel b) | |
| 6 | `fig:rl_composition` | RL design loop (a) + candidate nucleotide composition (b) | `--flow generate_seq` | Also produces the RL-candidates table |
| 7 | `fig:exp_validation_rl` | Direct validation of 12 RL candidates (gel + AU quantification) | `--flow candidate_comparison` (stage `candidate_comparison`; writes `rl_template_validation*.csv/.png`) | Reads `gel_densitometry_csv` from the primase profile |

## Tables

| Table | What it shows | Flow / command |
|-------|---------------|----------------|
| 1 | Model comparison (5-fold CV + holdout R^2 across feature sets) | `--flow model_comparison` |
| RL candidates | 8 maximizers + 4 minimizers (centers, RL median scores) | `--flow generate_seq` |
| Final held-out test | Test R^2/RMSE/MAPE with locked Optuna params (run **once**) | `--flow final_test`. **Not part of `run_pipeline.py`**, which only runs `final_test --val-only` |
| EDA vs RL re-ranking | EDA rank, RL rank and measured activity of the 8 RL centers | `--flow candidate_comparison` (`eda_vs_rl_rerank.csv`) |

---

## Supplementary figures

| Label | What it shows | Flow / command |
|-------|---------------|----------------|
| `fig:s_qc_controls` | QC: control spots | `Pbm_preprocessing_pipeline.py` |
| `fig:s_qc_saturation` | QC: saturation check | `Pbm_preprocessing_pipeline.py` |
| `fig:s_qc_filtering` | QC: STD+median filtering | `Pbm_preprocessing_pipeline.py` |
| `fig:s_qc_filtering_comparison` | QC: pre/post filter comparison | `Pbm_preprocessing_pipeline.py` |
| `fig:s_composition` | Per-probe A/C/G/T composition | `Pbm_preprocessing_pipeline.py` / `--flow eda` |
| `fig:s_seq_composition` | Nucleotide boxplots, high-vs-low, seq logos | `--flow eda` / `advanced_eda` (`eda_workflows.py`) |
| `fig:s_dinuc_correlations` | k-mer / dinucleotide-binding correlations | `--flow eda` / `advanced_eda` (`eda_workflows.py`) |
| `fig:s_kmer_scatter` | Top k-mer score scatter | `--flow eda` / `advanced_eda` (`eda_workflows.py`) |
| `fig:s_center_heatmap` | All 64 central trinucleotides ranked | `--flow center_validation` (`center_trinuc_all64.png`, `all_centers_ranked64.csv`) |
| `fig:s_enrichment_robustness` | Center enrichment (top10/bot10) vs robustness | `--flow center_validation` (`validation_workflows.py`) |
| `fig:s_positional_heatmap` | Positional binding heatmap | `--flow eda` / `advanced_eda` (`eda_workflows.py`) |
| `fig:s_pca_3d` | 3D PCA projection (PC1-3) | `--flow pca_clustering` |
| `fig:s_cluster_diagnostics` | Cluster prediction diagnostics | `--flow cluster_diagnostics` |
| `fig:s_feature_reduction` | Feature-reduction curve | `--flow feature_reduction` |
| `fig:s_feature_correlation` | Feature correlation structure | `--flow feature_reduction` / `model_comparison` |
| `fig:s_stacking_profiles` | Stacking-parameter profiles along the 30-mer | `--flow shape_eda` (`eda_workflows.py`) |
| `fig:s_dinuc_geometry` | Idealized GC-vs-AA step geometry | `--flow shape_eda` (`eda_workflows.py`) |
| `fig:s_gc_center_signal` | GC center signal (GC step vs CG control vs neither) | `--flow synthesis` (`gc_center_signal.png`, `gc_step_statistics.csv`) |
| `fig:s_gc_vs_aa` | GC vs AA step stacking mechanism | `--flow shape_eda` (`eda_workflows.py`) |
| `fig:s_cross_primase` | Cross-primase comparison (T7 vs MT) | `--flow center_validation --compare-config config/T7_700_new_config.yaml` |
| `fig:s_directional_gt` | Directional 5'/3' GT reading | `--flow synthesis` (`eda_workflows.py`) |
| `fig:s_gel_overview` | Genomic-validation gel overview | `--flow experimental_validation` |
| `fig:s_exp_validation` | 59-oligo experimental validation | `--flow experimental_validation` |
| `fig:s_rl_top8_per_motif` | RL top-8 per-motif | `--flow experimental_validation` (`rl_top8_per_motif.png/.csv`) |
| `fig:s_rl_au_heatmap` | RL AU heatmap | `--flow candidate_comparison` |
| `fig:s_density_quartiles` | Candidate density vs binding quartiles | `--flow experimental_validation` |
| `fig:s_59oligos_composite` | All 59 oligos composite (gels + heatmaps) | `--flow experimental_validation` |
| `fig:s_section38_robustness` | RL-candidate correlation robustness (n=12) | `--flow candidate_comparison` |

---

## Source-file map

| Area | Flows | File |
|------|-------|------|
| PBM QC (raw GPR -> scores + QC figures) | *(standalone script)* | `src/preprocessing/Pbm_preprocessing_pipeline.py` |
| Train / val / test split | *(standalone script)* | `src/preprocessing/preprocessing_for_flow.py` |
| EDA, statistics, two-signal synthesis, shape EDA | `eda`, `advanced_eda`, `stats`, `synthesis`, `shape_eda` | `src/core/workflows/eda_workflows.py` |
| Modeling, feature reduction, shape-augmented model, **final test** | `model_comparison`, `feature_reduction`, `shape_model`, `final_test` | `src/core/workflows/model_workflows.py` |
| Center & cross-primase validation, experimental gels | `center_validation`, `experimental_validation` | `src/core/workflows/validation_workflows.py` |
| RL candidate design / comparison | `generate_seq`, `candidate_comparison` | `src/core/generate_sequences.py`, `src/core/workflows/sequence_workflows.py` |
| PCA / clustering | `pca_clustering`, `cluster_diagnostics` | `src/core/workflows/` (cluster workflow) |

---

## "Paper flows" (the reviewer-relevant subset)

Of the ~40 flows in `mainClass.py`, only these are needed for the manuscript:

`eda` · `stats` · `advanced_eda` · `pca_clustering` · `cluster_diagnostics` ·
`feature_reduction` · `model_comparison` · `final_test` · `shape_eda` · `shape_model` ·
`synthesis` · `center_validation` · `generate_seq` · `experimental_validation` ·
`candidate_comparison`

Also used for numbers quoted in the text: `baseline_comp_withCV` (baseline rows
of the model table), `improved_cluster` (per-cluster model) and the three cluster
interventions `cluster_weighted`, `cluster_id_feature --cluster-encoding onehot`
and `... ordinal`. All of them are stages of `run_pipeline.py`.

The remaining flows (`residuals`, `swaps`, `k-mer_window`, etc.) are exploratory
and are not required to reproduce any published result.

---

## Authoring notes (delete before release)

- Flow/file mappings confirmed against the code (`mainClass.py` dispatch -> workflow
  methods) and with the authors; every figure maps to a flow or a preprocessing script.
- Paper figures are the polished versions of these outputs (decoupled from the raw
  pipeline plots), so a figure's filename won't always match a single `savefig`, but
  the listed flow regenerates the same underlying result.
- To spot-check a flow: run it and look in `results/primase_MT_500_train_data/<flow>/`.
