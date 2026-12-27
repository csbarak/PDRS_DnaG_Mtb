# Scientific function reference

For the same material as a narrative walkthrough with executed outputs, see
[notebooks/README.md](../notebooks/README.md). The notebooks call the functions
catalogued here and show what they return.

Which function computes which reported result, where it lives, what it expects, and how
to run it. Every entry was read off the implementation; nothing here is a proposed or
planned API.

Links point at the file and line in this branch. Line numbers drift with edits; the
function name is the durable reference, so search for the name if a link lands slightly
off.

Two conventions used throughout:

- **Probe geometry.** A probe is a 30-mer: 15 nt of 5' flank, a 3 nt centre, 12 nt of
  3' flank. The centre is `Sequence[15:18]` in zero-based Python, which is biological
  positions 16-18. The two flanks are of unequal length, so a 5'/3' difference in the
  results is confounded with that difference and does **not** by itself establish
  directional recognition.
- **Two score quantities, never mixed.** `Predicted_Score` is the model's prediction for
  one sequence and exists for all 12 validation templates. `RL_Median` is the median over
  optimisation restarts for one centre and is **NaN for the 4 minimisation controls**.
  Across-template correlations use `Predicted_Score`; centre-level rankings use
  `RL_Median`. Mixing them silently changes the published correlation.

## Contents

| | Topic | | Topic |
|---|---|---|---|
| 1 | [PBM ingestion](#1-pbm-ingestion) | 12 | [Clustering and cluster-specific modelling](#12-clustering-and-cluster-specific-modelling) |
| 2 | [QC and normalization](#2-qc-and-normalization) | 13 | [Model training and validation](#13-model-training-and-validation) |
| 3 | [Dataset splitting](#3-dataset-splitting) | 14 | [Feature importance](#14-feature-importance) |
| 4 | [Nucleotide and k-mer representations](#4-nucleotide-and-k-mer-representations) | 15 | [Stacking descriptors](#15-stacking-descriptors) |
| 5 | [Feature engineering and filtering](#5-feature-engineering-and-filtering) | 16 | [Model-guided greedy optimization](#16-model-guided-greedy-optimization) |
| 6 | [Exploratory data analysis](#6-exploratory-data-analysis) | 17 | [Experimental validation](#17-experimental-validation) |
| 7 | [Central trinucleotide analysis](#7-central-trinucleotide-analysis) | 18 | [Correlation and robustness](#18-correlation-and-robustness-analysis) |
| 8 | [Strict GC step vs CG vs neither](#8-strict-gc-step-vs-cg-vs-neither) | 19 | [Retrospective 59 oligonucleotides](#19-retrospective-analysis-of-59-oligonucleotides) |
| 9 | [GT dinucleotide and G+T composition](#9-gt-dinucleotide-and-gt-composition) | 20 | [Statistical tests and multiple testing](#20-statistical-tests-and-multiple-testing-correction) |
| 10 | [Flanking and positional analyses](#10-flanking-and-positional-analyses) | 21 | [Figure generation](#21-figure-generation) |
| 11 | [Combined sequence signals](#11-combined-sequence-signals) | | |

---

## 1. PBM ingestion

### `load_gpr_file`
[`src/preprocessing/Pbm_preprocessing_pipeline.py:89`](../src/preprocessing/Pbm_preprocessing_pipeline.py#L89)

Reads one GenePix `.gpr` scan into a dataframe and attaches the Agilent sequence list.

- **In:** path to a `.gpr`; optionally `primase_name` and `defect_coords`.
- **Out:** dataframe of all spots, one row per spot.
- **Assumption:** the raw file holds **180,880 spots**. They decompose as 175,104 designed
  library spots (29,184 unique probes x 6 replicates), 720 ERCC spike-in controls
  (12 probes x 60), 1,806 named controls, 2,328 DarkCorner and 922 unassigned. Both
  175,824 and 175,104 appear in the manuscripts and are both correct: they count
  different populations, the first including the ERCC spike-ins.
- **Feeds:** the probe counts reported in Methods.

### `half_array_comparison`
[`src/preprocessing/Pbm_preprocessing_pipeline.py:29`](../src/preprocessing/Pbm_preprocessing_pipeline.py#L29)

Compares the two halves of one array. On the *M. tuberculosis* array the halves agree; on
T7 they do not, which is why the T7 analysis uses the upper half only.

- **Checked by:** [`tests/test_half_array.py`](../tests/test_half_array.py), which reads the
  real arrays, so it passes only with the raw data present.

### `process_primase_folder`
[`src/preprocessing/Pbm_preprocessing_pipeline.py:1674`](../src/preprocessing/Pbm_preprocessing_pipeline.py#L1674)

Runs ingestion and QC over every scan in one organism's folder.

```bash
python run_pipeline.py --primase MT --stages qc
```

## 2. QC and normalization

### `run_qc`
[`src/pipeline/preprocess.py:71`](../src/pipeline/preprocess.py#L71)

The QC stage entry point: loads the array, runs the checks below, filters and writes
`preprocessing/` outputs plus a SHA-256 report.

- **Out:** 29,184 aggregated probes, **25,169** after outlier filtering (4,015 removed,
  13.8%).

### `check_corners` · `check_controls` · `check_saturation`
[`:162`](../src/preprocessing/Pbm_preprocessing_pipeline.py#L162) ·
[`:270`](../src/preprocessing/Pbm_preprocessing_pipeline.py#L270) ·
[`:663`](../src/preprocessing/Pbm_preprocessing_pipeline.py#L663)

Corner spots, positive/negative controls and signal saturation.

- **Measured:** positive control mean 14,424, negative 4,194, ratio **3.44-fold**; control
  CV median 7.6%; **saturated count 0**, saturation rate 0.00%.
- **Assumption, stated plainly:** the saturation check is a check. It reported **zero**
  saturated measurements, so the quality-control exclusions are **not** detector
  saturation and must not be described as such.

### `aggregate_replicates` · `filter_outliers`
[`:836`](../src/preprocessing/Pbm_preprocessing_pipeline.py#L836) ·
[`:883`](../src/preprocessing/Pbm_preprocessing_pipeline.py#L883)

Collapses the 6 replicates of each probe to a median of medians, then removes probes with
extreme median or spread.

- **Definition:** a probe's score is the median across its replicate medians; filtering
  keeps probes below the 95th percentile of median and the 90th of standard deviation.
- **Assumption:** the three PMT gain settings (500, 600, 700) are **separate measurement
  conditions, not replicates**, and are never pooled. The gain is a unitless instrument
  setting; the 488 nm in the filenames is the laser wavelength, not the gain.

### `load_defect_coordinates`
[`:1758`](../src/preprocessing/Pbm_preprocessing_pipeline.py#L1758)

Loads the slide-defect mask from [`data/slide_defects/Mt-defective.json`](../data/slide_defects/Mt-defective.json).

- **Kept off on purpose.** `defects.enabled: false` in the profile: enabling the mask moves
  the probe count from 25,169 to 25,170 and so rewrites every split assignment. The frozen
  split predates the mask.

## 3. Dataset splitting

### `run_split`
[`src/pipeline/preprocess.py:176`](../src/pipeline/preprocess.py#L176)

Builds the frozen train/validation/reserved split.

- **Definition:** stable sort by `score` descending, then `index % 5`: remainders
  {0,1,2} train, {3} validation, {4} reserved. Deterministic, no RNG.
- **Out:** **15,102 / 5,034 / 5,033**.
- **Frozen.** `frozen_split: true` means preprocessing re-runs into the results folder and
  is *compared* with the committed split; the committed files are never rewritten.
  `_compare_split` [`:162`](../src/pipeline/preprocess.py#L162) does the comparison.
- **The reserved split is sealed.** It is not opened, inspected or evaluated. The seal is
  enforced behaviourally, not by convention: `run_final_test` refuses unless
  `PRIMASE_ALLOW_TEST_EVAL=1` is set, checked at the top of the function before any data
  is loaded. See [`tests/test_reserved_split_is_sealed.py`](../tests/test_reserved_split_is_sealed.py)
  and [`tests/test_overlap_check_refuses_test_split.py`](../tests/test_overlap_check_refuses_test_split.py).
- **Reproduced ID-for-ID by** [`tests/test_pbm_counts_and_splits.py`](../tests/test_pbm_counts_and_splits.py).

## 4. Nucleotide and k-mer representations

### `extract_kmer_count_features`
[`src/analysis/EDAClass.py:1802`](../src/analysis/EDAClass.py#L1802)

Counts every k-mer for k = 2, 3, 4: 16 + 64 + 256 = **336 features**.

- **The one trap in this codebase.** K-mers are enumerated with `product('ATGC', k)`,
  **not** `'ACGT'`. Base order fixes column order, and `MinMaxScaler` is per column, so the
  wrong order silently misaligns all 336 features. Reconstructing the archived clustering
  with `'ACGT'` reproduces the archived labels at ARI 0.69; with `'ATGC'`, at
  **ARI 1.000000**.
- **Pinned by** [`tests/test_cluster_label_verification.py`](../tests/test_cluster_label_verification.py).

### `count_kmers_overlapping`
[`src/analysis/EDAClass.py:1773`](../src/analysis/EDAClass.py#L1773)

Overlapping k-mer occurrences. Overlapping, not tiled: `GCGC` contains `GC` twice.

### `calculate_nucleotide_composition`
[`src/analysis/EDAClass.py:36`](../src/analysis/EDAClass.py#L36)

Per-probe base fractions.

- **Scope, and the wording it governs:** these are computed **across the PBM probe
  sequences**, not genome-wide.

## 5. Feature engineering and filtering

### `create_features_from_sequence`
[`src/preprocessing/features_from_pipeline.py:5`](../src/preprocessing/features_from_pipeline.py#L5)

Builds one probe's full feature vector, with the centre at `center_start=15,
center_end=18` by default.

### `FeatureSelector`
[`src/preprocessing/FeatureSelectionClass.py:12`](../src/preprocessing/FeatureSelectionClass.py#L12)

Collinearity (`remove_collinear_features`, threshold 0.9), variance, correlation, RFE,
mutual information, and forward/backward selection.

**The three feature counts, which are different fits and not roundings of one number:**

| Features | What it is | Validation R² |
|---|---|---|
| 270 | locked Optuna fit, `final_test/val_sanity_summary.csv` | **0.7240** |
| 330 | baseline arm of the shape-augmented comparison | **0.7247** |
| 372 | augmented arm: 330 baseline + 42 stacking + 1 binary GC indicator | **0.7304** |

The augmented arm adds **43** columns, of which **42 are stacking descriptors and 1 is the
binary `center_has_GC_step` indicator**; 329 of the 330 baseline columns survive. The
improvement over baseline is **0.005718** and must not be attributed to geometry alone,
because the binary indicator is part of it. Pinned by
[`tests/test_model_feature_counts.py`](../tests/test_model_feature_counts.py).

## 6. Exploratory data analysis

### `ExploratoryDataAnalysis`
[`src/analysis/EDAClass.py:15`](../src/analysis/EDAClass.py#L15)

The EDA container. Entry point `perform_eda` [`:301`](../src/analysis/EDAClass.py#L301);
`generate_basic_statistics` [`:1100`](../src/analysis/EDAClass.py#L1100);
distribution, base-count and position plots at
[`:1154`](../src/analysis/EDAClass.py#L1154),
[`:1205`](../src/analysis/EDAClass.py#L1205),
[`:1243`](../src/analysis/EDAClass.py#L1243).

```bash
python run_pipeline.py --primase MT --stages eda
```

### `run_eda_flow` · `run_deep_eda` · `run_advanced_eda`
[`src/core/workflows/eda_workflows.py:64`](../src/core/workflows/eda_workflows.py#L64) ·
[`:714`](../src/core/workflows/eda_workflows.py#L714) ·
[`:1104`](../src/core/workflows/eda_workflows.py#L1104)

The pipeline-facing EDA stages.

## 7. Central trinucleotide analysis

### `extract_center_from_sequence`
[`src/analysis/EDAClass.py:2502`](../src/analysis/EDAClass.py#L2502)

Returns the centre, `positions=(15, 16, 17)`. This is the single definition of "centre"
used throughout; [`tests/test_center_definitions.py`](../tests/test_center_definitions.py)
pins it so an off-by-one cannot pass silently.

### `analyze_centers` · `get_top_centers` · `get_worst_centers`
[`src/analysis/sequence_analyzer.py:68`](../src/analysis/sequence_analyzer.py#L68) ·
[`:277`](../src/analysis/sequence_analyzer.py#L277) ·
[`:283`](../src/analysis/sequence_analyzer.py#L283)

Per-centre score statistics across all 64 trinucleotides, and the top/bottom slices.

### `plot_background_boxplots_for_all_centers`
[`src/analysis/EDAClass.py:452`](../src/analysis/EDAClass.py#L452)

Score distribution per centre against its sequence background.

## 8. Strict GC step vs CG vs neither

### `_gc_step_three_group_statistics`
[`src/core/workflows/eda_workflows.py:2310`](../src/core/workflows/eda_workflows.py#L2310)

The reported centre signal: the three-group comparison.

- **Definition.** A "GC step" is strictly **5'-GC-3'**, which is **8 trinucleotides**:
  GCA, GCC, GCG, GCT, AGC, CGC, GGC, TGC. CGC and GCG contain GC and belong here.
  **CG-only is 6**; neither is **50**. 8 + 6 + 50 = 64.
- **Result.** Strict GC vs neither: **+11.3%, p = 5.2e-24, Cohen's d = 0.26**.
  CG-only vs neither: **+0.3%, p = 0.757** — **no statistically significant difference
  from the neither-step group was detected**. That is a failure to detect a difference at
  this sample size, not a demonstration that none exists, so it is not called a null
  result. The CG group is the internal control: the measured association is with the GC
  step specifically, rather than with G and C merely being adjacent.
- **Do not state that GC is obligatory.** It is an enrichment, not a requirement.
- **Pinned by** [`tests/test_center_definitions.py`](../tests/test_center_definitions.py)
  and [`tests/test_gt_enrichment_grouping.py`](../tests/test_gt_enrichment_grouping.py).

### `has_gc_step` · `gc_step_enrichment`
[`src/analysis/generation_stability.py:43`](../src/analysis/generation_stability.py#L43) ·
[`:127`](../src/analysis/generation_stability.py#L127)

The same strict predicate applied to optimiser output, and its rank enrichment.

## 9. GT dinucleotide and G+T composition

**Four distinct quantities that are easy to conflate.** They are separate measurements and
are kept apart deliberately; [`tests/test_gt_quantity_separation.py`](../tests/test_gt_quantity_separation.py)
fails if they are mixed.

| Quantity | Scope | Where |
|---|---|---|
| `dinuc_GT` | the GT dinucleotide over the whole 30-mer | k-mer features, §4 |
| GT + TG combined | both orientations | enrichment tables |
| G+T base fraction | single-base composition over the whole probe | `calculate_nucleotide_composition` |
| flanking G+T | the 27 flanking positions only | `_flank_gt_frac` |

### `_flank_gt_frac` · `_flank_ag_frac`
[`src/analysis/EDAClass.py:815`](../src/analysis/EDAClass.py#L815) ·
[`:820`](../src/analysis/EDAClass.py#L820)

Flanking G+T and A+G fractions. AG is the comparator for GT.

- **Measured:** `dinuc_GT` against score, Pearson r = **0.519**, Spearman rho = **0.426**.
- **The flanking relationship is not monotonic**, and the reference does not pretend it is.

### `plot_score_background_GT_AG`
[`src/analysis/EDAClass.py:658`](../src/analysis/EDAClass.py#L658)

GT versus AG background distributions.

## 10. Flanking and positional analyses

### `analyze_backgrounds` · `analyze_position_specific`
[`src/analysis/sequence_analyzer.py:145`](../src/analysis/sequence_analyzer.py#L145) ·
[`:219`](../src/analysis/sequence_analyzer.py#L219)

Per-background statistics and per-position base composition.

- **Interpretation limit.** The library has 15 nt of 5' flank and 12 nt of 3' flank. The
  two flanks are of unequal length, so any 5'/3' difference in these outputs is confounded
  with that difference and does not establish a reading direction.

### `background_enrichment_test`
[`src/analysis/EDAClass.py:832`](../src/analysis/EDAClass.py#L832)

Enrichment of a background class among high scorers, with Cliff's delta
(`_cliffs_delta` [`:825`](../src/analysis/EDAClass.py#L825)).

## 11. Combined sequence signals

### `run_synthesis_analysis`
[`src/core/workflows/eda_workflows.py:2524`](../src/core/workflows/eda_workflows.py#L2524)

Brings the centre signal and the flanking signal together: the two-signal result.

- **What it supports, and what it does not.** Both the centre 5'-GC-3' step and the
  flanking G+T composition are **associated with binding**. This analysis does **not**
  establish that the two contributions are independent, additive, or mutually
  compensating. What it reports is the two associations and their marginal ranges, side
  by side.
- **Out:** `synthesis_analysis/gc_step_statistics.csv`.

```bash
python run_pipeline.py --primase MT --stages synthesis
```

### `analyze_center_kmer_fraction_combined`
[`src/analysis/EDAClass.py:2534`](../src/analysis/EDAClass.py#L2534)

Centre identity crossed with flanking k-mer fraction: which centre benefits from which
background.

## 12. Clustering and cluster-specific modelling

### `assign_sequences_to_clusters`
[`src/modeling/cluster_aware_model.py:21`](../src/modeling/cluster_aware_model.py#L21)

Assigns sequences to the eight clusters with the fitted scaler and k-means.

- **Method, recovered from the archive and verified:** 336 k-mer counts (ATGC order) ->
  `MinMaxScaler` -> `KMeans(k=8)`. `encoding_method.pkl` is `'Counts_MinMax'`. **No PCA in
  the selected path.** Fitted on the training split only; validation is transformed with
  those same fitted objects, never refitted.

### `ClusterAwareModel`
[`src/modeling/cluster_aware_model.py:156`](../src/modeling/cluster_aware_model.py#L156)

One model per cluster: `fit` [`:225`](../src/modeling/cluster_aware_model.py#L225),
`predict_hard` [`:486`](../src/modeling/cluster_aware_model.py#L486),
`predict_soft` [`:521`](../src/modeling/cluster_aware_model.py#L521),
`fit_with_optuna` [`:873`](../src/modeling/cluster_aware_model.py#L873).

### Cache integrity

[`src/core/cluster_assignment_cache.py`](../src/core/cluster_assignment_cache.py)

A cached assignment is reused only when its provenance still matches. `SCHEMA_VERSION = 2`.

| Function | Purpose |
|---|---|
| [`assignment_digest`](../src/core/cluster_assignment_cache.py#L57) | order-independent digest over the sequence-to-label mapping, so editing the labels without updating provenance is rejected |
| [`fingerprint_clustering`](../src/core/cluster_assignment_cache.py#L101) | digests the k-means, the scaler, the feature order and any fitted transform |
| [`fingerprint_transform`](../src/core/cluster_assignment_cache.py#L81) | digests a fitted PCA or scaler; returns `verifiable=False` when it finds no learned attribute |
| [`validate_cached_assignment`](../src/core/cluster_assignment_cache.py#L187) | returns the labels, or a refusal reason. **Refuses outright when a transform is unverifiable**, rather than trusting it |
| [`align_labels_by_sequence`](../src/core/cluster_assignment_cache.py#L257) | joins by sequence identifier, raising on missing, ambiguous, surplus or blank identifiers, so row order can never silently decide the join |

Behaviour pinned by [`tests/test_cluster_assignment_cache.py`](../tests/test_cluster_assignment_cache.py)
(stale cache, shuffled rows, feature ordering, identifier alignment).

### Label verification

[`src/analysis/cluster_label_verification.py`](../src/analysis/cluster_label_verification.py):
`kmer_count_matrix` [`:54`](../src/analysis/cluster_label_verification.py#L54),
`compare_labelings` [`:83`](../src/analysis/cluster_label_verification.py#L83),
`centroid_distance_mapping` [`:138`](../src/analysis/cluster_label_verification.py#L138),
`evaluate_cluster_specific_models` [`:197`](../src/analysis/cluster_label_verification.py#L197).

- **Why it exists.** Two archived validation assignments disagreed. The correct one
  reproduces the archived training labels at ARI 1.000000; the stale one does not.
  Running the same models, same locked per-cluster parameters, same 330 features, with
  only the labels differing: **stale labels give overall validation R² 0.1279 with six of
  eight clusters negative; correct labels give 0.7166, every cluster positive.**
- **What this does and does not settle.** It substantiates the thesis value of 0.703, and
  a complete historical run reports 0.7095. It does **not** reproduce the historical 0.045
  exactly, and that residual is recorded rather than explained away. The earlier claim that
  the two labelings were a pure permutation is **withdrawn**: both mappings agree, but the
  contingency table shows splits and a merge (ARI 0.748), so it is a different fit, not a
  renaming.
- **Cluster mappings are never chosen using binding scores.** Both the centroid-distance
  and contingency mappings are score-blind.

## 13. Model training and validation

### `run_model_comparison` · `run_optuna_tuning`
[`src/core/workflows/model_workflows.py:2168`](../src/core/workflows/model_workflows.py#L2168) ·
[`:1906`](../src/core/workflows/model_workflows.py#L1906)

Model family comparison, and Optuna search with a fixed seed. Seeds and hyperparameters
are locked; [`tests/test_optuna_seed.py`](../tests/test_optuna_seed.py) pins the seeding.

### `run_final_test`
[`src/core/workflows/model_workflows.py:2549`](../src/core/workflows/model_workflows.py#L2549)

The validation sanity fit. **Gated:** refuses to touch the reserved split unless
`PRIMASE_ALLOW_TEST_EVAL=1`, checked before any data is loaded.

- **Reported:** validation R² **0.7240** on 270 features, train 0.9515, CV 0.7103 ± 0.0051.
- **Validation performance is not test performance** and is never described as such.

### `run_cluster_aware_training`
[`src/core/workflows/model_workflows.py:3467`](../src/core/workflows/model_workflows.py#L3467)

Trains the per-cluster models. Thesis Table 2's cluster row.

## 14. Feature importance

### `run_feature_ranking` · `run_top_k_important_features_model` · `run_feature_reduction_experiment`
[`src/core/workflows/feature_workflows.py:3156`](../src/core/workflows/feature_workflows.py#L3156) ·
[`:1416`](../src/core/workflows/feature_workflows.py#L1416) ·
[`:1153`](../src/core/workflows/feature_workflows.py#L1153)

Importance ranking, top-k refits, and the reduction sweep over
`top_n_values: [20, 30, 50, 70, 100]`.

SHAP figures: [`scripts/make_main_shap_beeswarm.py`](../scripts/make_main_shap_beeswarm.py),
[`scripts/make_main_shap_bar.py`](../scripts/make_main_shap_bar.py).

## 15. Stacking descriptors

### `BiologicalFeatureExplorer`
[`src/preprocessing/BiologicalFeatureExplorer.py:13`](../src/preprocessing/BiologicalFeatureExplorer.py#L13)

Classifies and reports on the descriptor block; `run_shape_feature_eda`
[`src/core/workflows/eda_workflows.py:3258`](../src/core/workflows/eda_workflows.py#L3258)
is the pipeline stage.

- **Terminology.** These are **dinucleotide stacking geometry** descriptors: Roll, Twist,
  Slide, Stacking Energy. They are intrinsic base-stacking parameters valid for
  single-stranded DNA. Minor Groove Width and Propeller Twist are double-stranded-only and
  are deliberately **not** used.
- **42 of them are retained**, alongside 1 binary GC indicator, for the 372-feature fit
  (§5). The gain over the 330-feature baseline is 0.005718 and belongs to the pair, not to
  geometry alone.

## 16. Model-guided greedy optimization

### `SimpleRLGenerator`
[`src/modeling/simple_rl.py:32`](../src/modeling/simple_rl.py#L32)

**This is steepest-ascent hill climbing, not reinforcement learning.** The historical
names `simple_rl`, `RL_Median` and "episode" are kept for compatibility with archived
columns and outputs; the method is model-guided greedy optimization. There is no reward
signal, value function, policy, exploration/exploitation trade-off or credit assignment.

The algorithm, as implemented:

1. `_get_neighbors` [`:142`](../src/modeling/simple_rl.py#L142) enumerates every
   single-nucleotide neighbour of the free positions. With the 3 nt centre fixed, that is
   27 free positions x 3 substitutions = **81 neighbours**.
2. `_predict_batch` [`:94`](../src/modeling/simple_rl.py#L94) scores them with the frozen model.
3. Take the `argmax`; move **only on strict improvement**; stop at a local optimum.

An "episode" is one restart from a fresh random start. `_predict_median`
[`:99`](../src/modeling/simple_rl.py#L99) is the median over restarts, which is what
`RL_Median` holds.

Strategies: `strategy_1_fixed_center` [`:149`](../src/modeling/simple_rl.py#L149),
its minimisation counterpart [`:226`](../src/modeling/simple_rl.py#L226) which produces the
4 controls whose `RL_Median` is NaN, `strategy_2_fixed_background`
[`:303`](../src/modeling/simple_rl.py#L303), `strategy_3_full_random`
[`:382`](../src/modeling/simple_rl.py#L382).

- **Terminology pinned by** [`tests/test_optimizer_terminology.py`](../tests/test_optimizer_terminology.py).
- **Seed caution.** Reseeding moves individual centres (CAG has been seen at greedy ranks
  8, 3, 7 and 19), while the 20-centre pool is stable 16/16. Do not quote a specific rank
  for a centre, and do not seed-hunt. See
  [`tests/test_generation_stability.py`](../tests/test_generation_stability.py).

### `run_sequence_generation` · `generate_top_binding_candidates`
[`src/core/workflows/sequence_workflows.py:1448`](../src/core/workflows/sequence_workflows.py#L1448) ·
[`:582`](../src/core/workflows/sequence_workflows.py#L582)

## 17. Experimental validation

### `run_experimental_validation`
[`src/core/workflows/validation_workflows.py:711`](../src/core/workflows/validation_workflows.py#L711)

Compares predicted binding with measured primer-extension activity.

- **Reported, on the uniform per-sequence score for all 12 templates:**
  Spearman rho = **+0.622, p = 0.031**; permutation p (two-sided) **0.034**; bootstrap 95%
  CI **[-0.004, +0.936]**; within-maximizer rho **+0.333, p = 0.42**; Mann-Whitney
  two-sided p **0.073**; experimental group mean ratio **3.33**.
- **The historical +0.573 is a defect, not an alternative result.** It came from one line
  that mixed `RL_Median` into the score column, leaving the 4 minimisation controls NaN.
  Use `Predicted_Score` for this correlation.
- **Gel conditions stay separate.** The densitometry gel is at **750 nM**; the PBM
  experiment is at **5 µM** (the GPR filenames read `5uMprotein`). The 1.5 µM condition is
  a different measurement and is never pooled with 750 nM; the structure that prevents
  pooling is pinned by [`tests/test_gel_densitometry.py`](../tests/test_gel_densitometry.py).

### `run_center_validation`
[`src/core/workflows/validation_workflows.py:245`](../src/core/workflows/validation_workflows.py#L245)

Centre-level validation. **This one ranks by `RL_Median`**, which is the correct quantity
for a centre-level ordering, and raises rather than silently ranking if a value is NaN.
Pinned by [`tests/test_ranking_definitions.py`](../tests/test_ranking_definitions.py).

## 18. Correlation and robustness analysis

### `correlation_robustness`
[`src/analysis/correlation_robustness.py:51`](../src/analysis/correlation_robustness.py#L51)

Spearman rho with a bootstrap percentile CI and a permutation null.

- **Definitions that are part of the result.** `numpy.random.default_rng(0)`; B = P = 10000;
  the **bootstrap is drawn first**, then the permutation from the same generator, so call
  order is part of the number. The permutation p uses the add-one estimator
  **`(hits + 1) / (n + 1)`**, which cannot return 0.
- **Two-sided throughout.** Where a one-sided test appears it is secondary and labelled.
- Pinned by [`tests/test_correlation_robustness.py`](../tests/test_correlation_robustness.py).

## 19. Retrospective analysis of 59 oligonucleotides

### `_retrospective_gc_step_comparison`
[`src/core/workflows/validation_workflows.py:619`](../src/core/workflows/validation_workflows.py#L619)

The retrospective panel of 59 *M. tuberculosis* genomic 36-mers.

- **Geometry:** 36-mer, 14 nt flank, an 8 nt centre window at `[14:22]`, 14 nt flank;
  occurrences counted overlapping.
- **Reported:** groups **28 / 31**, medians **22,392 / 15,736**, Mann-Whitney
  **p = 0.0096**, rank-biserial **+0.394**.
- **An earlier p = 0.001 remains withdrawn.** It came from an older 5-trinucleotide set and
  was attributed to activity rather than to binding. It is not restored, and neither are
  the 78.5% / 5% / 16.5% activity percentages.
- **These are genomic oligonucleotides, not a genome scan.** Whole-genome scanning is
  exploratory and separated out; see [`OPTIONAL_INFRASTRUCTURE.md`](OPTIONAL_INFRASTRUCTURE.md).
- Pinned by [`tests/test_retrospective_59_oligos.py`](../tests/test_retrospective_59_oligos.py).

## 20. Statistical tests and multiple-testing correction

### `benjamini_hochberg` · `adjust` · `add_adjusted_column`
[`src/analysis/multiple_testing.py:52`](../src/analysis/multiple_testing.py#L52) ·
[`:92`](../src/analysis/multiple_testing.py#L92) ·
[`:99`](../src/analysis/multiple_testing.py#L99)

Benjamini-Hochberg FDR, the default; Bonferroni at
[`:80`](../src/analysis/multiple_testing.py#L80).

```bash
python -m src.analysis.multiple_testing --results results/primase_MT_500_train_data
```

`run_by_family` [`:266`](../src/analysis/multiple_testing.py#L266) corrects within test
families rather than across everything at once.

### `StatisticalTester`
[`src/analysis/StatisticalTesterClass.py:9`](../src/analysis/StatisticalTesterClass.py#L9)

`compare_groups` [`:275`](../src/analysis/StatisticalTesterClass.py#L275),
`test_nucleotide_content_enrichment` [`:364`](../src/analysis/StatisticalTesterClass.py#L364),
`test_dinucleotide_content_enrichment` [`:565`](../src/analysis/StatisticalTesterClass.py#L565),
`test_motif_presence_enrichment` [`:781`](../src/analysis/StatisticalTesterClass.py#L781).

**Effect-size definitions as implemented:** Cohen's d uses the pooled sample standard
deviation with `ddof=1`; rank-biserial is `2U/(n1*n2) - 1`; Cliff's delta is at
[`EDAClass.py:825`](../src/analysis/EDAClass.py#L825).

**On the approximately 4.9 marginal-range ratio:** it is the ratio of the flanking marginal
range to the central marginal range (recomputed here as 4.84). It is **not** an effect-size
comparison, **not** a five-fold increase in binding, and **not** evidence that flanking
composition has a five-fold stronger biological effect. Two marginal ranges measured over
different numbers of positions are not comparable as effect sizes, and the ratio carries no
statistical test.

## 21. Figure generation

Figure scripts are decoupled from the pipeline on purpose: presentation changes do not
touch analysis code. They read committed result files and write images.

| Script | Figure |
|---|---|
| [`make_manuscript_figures.py`](../scripts/make_manuscript_figures.py) | the main set |
| [`make_gc_center_signal_figure.py`](../scripts/make_gc_center_signal_figure.py) | centre GC-step signal |
| [`make_flanking_context_figure.py`](../scripts/make_flanking_context_figure.py) | flanking context |
| [`make_shape_augmented_figure.py`](../scripts/make_shape_augmented_figure.py) | stacking-augmented comparison |
| [`make_validation_figure.py`](../scripts/make_validation_figure.py) | experimental validation, incl. the corrected rho = +0.622 panel |
| [`make_main_shap_beeswarm.py`](../scripts/make_main_shap_beeswarm.py) · [`make_main_shap_bar.py`](../scripts/make_main_shap_bar.py) | SHAP |
| [`generate_center_trinuc_heatmap.py`](../scripts/generate_center_trinuc_heatmap.py) | 64-centre heatmap |
| [`plot_median_center_composition.py`](../scripts/plot_median_center_composition.py) | median composition per centre |
| [`manuscript_figure_style.py`](../scripts/manuscript_figure_style.py) | shared style, not a figure |

**One figure cannot be regenerated computationally:** the densitometry gel is an
experimental image. Its quantification is reproducible; the photograph is not.

---

## Reproducing a specific number

[`docs/REPRODUCIBILITY.md`](REPRODUCIBILITY.md) maps each reported quantity to its command
and states whether it was recalculated, archive-verified, or is unavailable.
[`REPRODUCE.md`](../REPRODUCE.md) goes figure by figure and table by table.
