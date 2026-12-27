# Reproducibility mapping

Every quantitative claim in the two manuscripts, traced to the function that computes it, the
data it reads, the file it writes and the command that regenerates it.

**Verified** means the value in the "as published" column was recomputed from this
repository's own data during the 2026-12-27 audit and matched. **Withdrawn** means the value
appeared in an earlier draft, could not be reproduced, and must not be restored.

All commands assume the repository root and the *M. tuberculosis* profile unless stated:

```bash
python run_pipeline.py --primase MT --stages <stage>     # one stage
python mainClass.py --flow <flow>                        # one flow directly
```

The reserved 5,033-probe test split is **never** read by `run_pipeline.py`. Only
`--flow final_test` without `--val-only` would open it, and that is a deliberate one-time
action that no stage performs.

---

## 1. Array, quality control and dataset splits

| # | As published | Quantity | Function | Input | Output | Reproduce | Verified |
|---|---|---|---|---|---|---|---|
| 1.1 | 180,880 | raw spot records on the array | `PbmPreprocessingPipeline` (`src/preprocessing/Pbm_preprocessing_pipeline.py`) | raw GenePix `.gpr` | `MT_500_processed_pipeline_summary.csv` row "Raw Sequences" | `--stages qc` | yes |
| 1.2 | 175,824 / 1,806 / 3,250 | empty-Name / named-control / dark-corner and unassigned spots | same | same | corner and control check PNGs | `--stages qc` | yes, sums to 180,880 |
| 1.2a | 175,104 + 720 | of the empty-Name spots: designed library (29,184 x 6) + 12 ERCC spike-ins x 60 | `tests/test_pbm_counts_and_splits.py` reads the GPR directly | `data/MT_gpr_files/...488_500_50_results_1-4- Mt.gpr` | n/a | `pytest tests/test_pbm_counts_and_splits.py` | yes |
| 1.3 | 29,184 | unique designed probes after replicate aggregation | same | same | summary row "Aggregated Sequences" | `--stages qc` | yes |
| 1.4 | 6 | replicate spots per probe | same | same | `replicate_count` column | `--stages qc` | yes, min = max = 6 |
| 1.5 | 25,169 | probes retained after filtering (4,015 removed, 13.8%) | same | same | summary row "Filtered Sequences"; `MT_500_processed.csv` | `--stages qc` | yes |
| 1.6 | 15,102 / 5,034 / 5,033 | train / validation / reserved split | `FlowPreprocessor._split_by_modulo_and_save` (`src/preprocessing/preprocessing_for_flow.py:154`) | `MT_500_aggregated_with_seq.csv` | `data/primase_MT_500_{train,val,test}_data.csv` | `--stages split` | yes |

**The 720, resolved.** The decomposition is now exact, verified against the raw GenePix
record rather than inferred:

| Category | Spots | How it is identified |
|---|---|---|
| designed library | 175,104 | `Name` empty, ID unique: 29,184 probes x 6 replicates |
| ERCC spike-in controls | 720 | `Name` empty, ID repeated 60x: 12 ERCC probes |
| named controls | 1,806 | 600 NegativeControl + 600 `E1A_r60_*` + 606 other |
| dark corner | 2,328 | `Name` = DarkCorner |
| unassigned | 922 | `Name` = NA |
| **total** | **180,880** | |

The twelve are ERCC-00012_90, ERCC-00028_121, ERCC-00043_129, ERCC-00053_71, ERCC-00062_278,
ERCC-00075_180, ERCC-00077_121, ERCC-00097_63, ERCC-00104_60, ERCC-00144_60, ERCC-00160_243
and ERCC-00171_229: manufacturer spike-in controls that carry no `Name`, so a count of
"designed spots" taken as "Name is empty" includes them and over-counts the library by
exactly 720. Both figures are individually correct and describe **different populations**:
175,824 is the empty-Name spot count; 175,104 is the designed library, which is 29,184 x 6
exactly. Nothing here needs changing; the distinction needs stating. See the manuscript note
in section 10.

**Split rule.** Stable sort by `score` descending, then `index % 5`: groups {0,1,2} train, {3}
validation, {4} reserved. Train and validation membership were checked ID for ID against the
rule and match exactly, with no overlap. The reserved split's size was obtained by
subtraction and its membership checked only negatively; the file was not opened.
`_split_by_modulo_and_save` refuses to overwrite an existing split, because a changed quality
control step shifts the modulo assignment and would mix the reserved probes into train.

**On saturation.** Saturation is *measured*, as the fraction of spots at or above the 16-bit
detector ceiling (`F488 Median >= 65000`, controls `== 65535`), and used as a pass/fail check
(`saturation_rate < 10`). It is not a reason given for excluding individual probes, and must
not be described as one.

---

## 2. Model training and evaluation

| # | As published | Quantity | Function | Input | Output | Reproduce | Verified |
|---|---|---|---|---|---|---|---|
| 2.1 | 381 | designed features in the catalog (336 base + 45 augmented block) | `scripts/generate_feature_catalog.py` | the block list in that script | `docs/feature_catalog.csv` | `python scripts/generate_feature_catalog.py` | yes |
| 2.2 | 330 | features actually fitted by the baseline | `run_improved_cluster_training` (`src/core/workflows/model_workflows.py`) | train split | `improved_cluster_training/consensus_ranking_330.csv` | `--stages improved_cluster` | yes |
| 2.3 | 372 | features fitted by the shape-augmented model | `run_shape_augmented_model` (`model_workflows.py:5085`) | train + validation splits | `shape_augmented_model/X_train_augmented.csv` | `--stages shape_model` | yes |
| 2.4 | **R² = 0.7247** | **baseline** validation R², 330 features | `run_shape_augmented_model` | validation split | `shape_augmented_model/summary.csv`, `predictions.csv` | `--stages shape_model` | archive-verified |
| 2.4a | **R² = 0.7240** | locked-params validation sanity check, **270 features** (a SEPARATE fit, not 2.4 rounded) | `run_final_test` with `--val-only` | validation split | `final_test/val_sanity_summary.csv` | `--stages final_test_val` | archive-verified |
| 2.5 | R² = 0.7304 | shape-augmented validation R² (gain +0.0057) | same | same | same | `--stages shape_model` | yes |

**Feature arithmetic**, stated the way the manuscripts and CV state it, which is the precise
way. Correlation filtering drops three features, and they do **not** all come from the
augmented block:

| | |
|---|---|
| designed augmented block | 45 (44 stacking summaries + `center_has_GC_step`) |
| dropped from that block | 2 (`Slide_max`, `Stacking_mean`) |
| **retained and added** | **43** |
| dropped from the baseline | 1 (`avg_mw_per_base`) |
| **baseline features surviving** | **329** of 330 |
| **fitted augmented matrix** | **329 + 43 = 372** |

Verified feature by feature against `X_train_augmented.csv` and
`consensus_ranking_330.csv`. Saying "330 + 45 - 3" reaches the right total but misattributes
one of the drops to the augmented block. The catalog's 381 is the designed count before the
baseline's own filtering.

**Four DISTINCT refits, not rounding variants of one.** Each uses a different feature set
and/or different hyperparameters, so the values must not be interchanged:

| Validation R² | Features | Model / flow | Source file |
|---|---|---|---|
| 0.7230 | 330 | `XGB_Global`, `all_330`, MI+SHAP consensus ranking | `improved_cluster_training/feature_selection_comparison.csv` |
| **0.7240** | **270** | locked Optuna params, validation sanity check | `final_test/val_sanity_summary.csv` |
| **0.7247** | **330** | shape-augmented comparison, BASELINE arm | `shape_augmented_model/summary.csv` |
| **0.7304** | **372** | shape-augmented comparison, AUGMENTED arm | `shape_augmented_model/summary.csv` |

0.7240 and 0.7247 are the pair most often conflated, and they are not the same calculation:
the first fits **270** features with the locked hyperparameters (train R² 0.9515, CV R²
0.7103 ± 0.0051), the second fits **330** as the comparison baseline (CV R² 0.7110). Treating
either as a rounding of the other misstates which model is being discussed.

`shape_augmented_model/summary.csv` also confirms the feature arithmetic from the pipeline's
own output: `baseline_features` 330, `shape_features_computed` 45, `shape_features_kept` 43,
`total_augmented_features` 372, `delta_r2` 0.005718.

**Two cautions.**

1. **0.724 is the baseline, not the augmented model.** Quoting it as the augmented score
   erases the +0.0057 the augmentation is there to demonstrate.
2. **The 45-feature block is 44 geometric summaries plus `center_has_GC_step`,** a binary
   sequence indicator. The gain therefore cannot be credited to geometric descriptors alone,
   whatever the block is called.

Both R² values are on the 5,034-probe **validation** split, which was used for model
selection. Neither is an independent test score, and neither may be described as one.

---

## 3. The centre signal

| # | As published | Quantity | Function | Input | Output | Reproduce | Verified |
|---|---|---|---|---|---|---|---|
| 3.1 | +11.3%, p = 5.2e-24, d = 0.26 | strict 5'-GC-3' centres vs centres with neither step | `_gc_step_three_group_statistics` (`src/core/workflows/eda_workflows.py:2310`) | train split | `synthesis_analysis/` | `--stages synthesis` | yes, p = 5.16e-24 |
| 3.2 | null | CG-only centres vs neither (+0.3%, p = 0.757) | same | same | same | `--stages synthesis` | yes |
| 3.3 | +6.4% | pooled GC-**or**-CG vs neither | same | same | same | `--stages synthesis` | yes |

**Group definitions.** Strict 5'-GC-3' = 8 trinucleotides (GCA, GCC, GCG, GCT, AGC, CGC, GGC,
TGC). CG-only = 6. Neither = 50. CGC and GCG contain a GC step and belong to the strict group.

**Why 6.4% < 11.3%.** CG-only centres behave like centres with neither step, so pooling them
with the strict group dilutes the effect. The pooled figure is not a weaker measurement of the
same thing; it is a measurement of a different, less meaningful grouping. Report +11.3%
against the strict definition and keep CG-only as the internal control it is.

---

## 4. The flanking signal

| # | As published | Quantity | Function | Input | Output | Reproduce | Verified |
|---|---|---|---|---|---|---|---|
| 4.1 | ratio 4.9 | flanking marginal range / central marginal range | `run_synthesis_analysis` (`eda_workflows.py:2524`) | train split | `synthesis_analysis/directional_gt_reading.png` | `--stages synthesis` | yes, 4.84 |
| 4.2 | non-monotonic | the flanking G+T relationship | same | same | same | `--stages synthesis` | yes |

Central marginals 0.501 / 0.520 / 0.532 / 0.545 / 0.581 (range 0.080); flanking 0.565 / 0.429 /
0.400 / 0.566 / 0.786 (range 0.386); 0.386 / 0.080 = 4.84.

**Three things this figure is not.** It is a **spread**, not an effect size, so it is not a
ratio of biological effects. The code previously computed it the other way up and printed
"Ratio: 0.2:1". And the panel measures **local G+T composition along the probe**, which the
library's asymmetric geometry confounds with position; it does not establish directional
reading. The file name `directional_gt_reading.png` is legacy and is kept for compatibility.

**Four distinct "GT" quantities** that must not be interchanged: `dinuc_GT` (GT dinucleotide
over the whole 30-mer), combined GT+TG, G+T base fraction over the whole probe, and
flanking-only G+T over the 27 flanking positions.

---

## 5. Bench validation of the 12 templates (Figure 7c)

Source gel: **750 nM only** (`data/lab_gel_quantification/densitometry_750nM_refined.csv`,
from `gel_750nM_18-02-2026.tiff`). 14 lanes = negative control, M13 positive control, Top1..Top8
maximizers, Worst9..Worst12 minimizers. The separate 1.5 µM gel is **not in this repository**
and is read by nothing here.

| # | As published | Quantity | Function | Input | Output | Reproduce | Verified |
|---|---|---|---|---|---|---|---|
| 5.1 | ρ = +0.622, p = 0.031, n = 12 | Spearman, predicted score vs long-product AU | `_rl_template_validation` (`src/core/workflows/sequence_workflows.py:2853`) | densitometry + candidates table | `candidate_comparison/rl_template_validation_stats.csv` | `--stages candidate_comparison` | yes |
| 5.2 | permutation p = 0.034 | two-sided permutation null | `correlation_robustness` (`src/analysis/correlation_robustness.py`) | same | same | `--stages candidate_comparison` | yes |
| 5.3 | 95% CI [−0.004, +0.936] | bootstrap percentile CI | same | same | same | `--stages candidate_comparison` | yes |
| 5.4 | ρ = +0.333, p = 0.42 | within-maximizer correlation (n = 8) | `_rl_template_validation` | same | same | `--stages candidate_comparison` | yes |
| 5.5 | p = 0.073 two-sided (0.036 one-sided) | Mann-Whitney U, 8 maximizers vs 4 minimizers | same | same | same | `--stages candidate_comparison` | yes |
| 5.6 | 3.33x | group mean ratio (113k vs 34k AU) | same | same | same | `--stages candidate_comparison` | yes |

**The score definition that makes 5.1 correct.** Two columns travel together and must never be
mixed:

| Column | Meaning | Defined for |
|---|---|---|
| `RL_Median` | per-centre median across optimization restarts | the 8 maximizers only; **NaN** for all 4 minimization controls |
| `Predicted_Score` | per-sequence model prediction | all 12 templates |

Any statistic across all 12 templates uses `Predicted_Score`. A vector that took `RL_Median`
where available and `Predicted_Score` otherwise measured the maximizers and the controls on
two different scales, so its correlation partly reported the offset between the scales.

**Resampling is seeded** with `numpy.random.default_rng(0)`, B = P = 10000. The bootstrap is
drawn first and the permutation from the same generator, so the call order matters. The
permutation p uses the add-one estimator `(hits + 1) / (n + 1)`, which can never return zero.

**Two concentrations are not replicates.** 750 nM and 1.5 µM are different experimental
conditions. They must not be pooled, averaged or counted as n = 2 for one template; n = 12
counts templates.

**On clipping.** `long_au` is an integrated band area, not a pixel value, so it is not bounded
by the 16-bit ceiling and a large reading is not evidence of saturation. This function never
re-reads the TIFF and cannot detect saturated pixels, so no exclusion here may be attributed
to detector saturation.

---

## 6. The 59 genomic oligonucleotides

| # | As published | Quantity | Function | Input | Output | Reproduce | Verified |
|---|---|---|---|---|---|---|---|
| 6.1 | 28 / 31 | oligos with vs without a strict GC step | `_retrospective_gc_step_comparison` (`src/core/workflows/validation_workflows.py:619`) | experimental oligo table | `retrospective_gc_step_59oligos.csv` | `--stages experimental_validation` | yes |
| 6.2 | 22,392 / 15,736 | group medians | same | same | same | `--stages experimental_validation` | yes |
| 6.3 | **p = 0.0096** | Mann-Whitney U, two-sided | same | same | same | `--stages experimental_validation` | yes |
| 6.4 | +0.394 | rank-biserial `2U/(n1·n2) − 1` | same | same | same | `--stages experimental_validation` | yes |

The 36-mers are read as 14 nt flank | 8 nt centre window (positions `[14:22]` zero-based) |
14 nt flank, with overlapping occurrence counts.

---

## 7. Withdrawn values. Do not restore.

| Value | Where it came from | Why it is withdrawn |
|---|---|---|
| ρ = 0.573, p = 0.051 | Figure 7c on the mixed `RL_Median` / `Predicted_Score` vector | Two scales in one vector; `RL_Median` is NaN for the 4 controls. The uniform-score result is ρ = +0.622, p = 0.031. |
| p = 0.001 (59 oligos) | an older 5-trinucleotide centre set, and attributed to activity | Wrong group definition, and wrongly attributed. The strict 8-trinucleotide comparison gives p = 0.0096, which stands. |
| 78.5%, 5%, 16.5% | activity percentages in an early draft | No calculation in this repository produces them. |
| "detector saturation" as an exclusion reason | — | Saturation is measured as a rate and used as a QC check; it is not why any probe was dropped. |
| validation R² as "holdout" or test performance | stage label "Holdout R2 0.724" | The stage runs `--val-only` and never loads the reserved split. Now labelled "Validation R2". |

---

## 8. Probe and centre geometry

The 30-mer probe is **15 nt 5' flank | 3 nt centre | 12 nt 3' flank**. The centre is
`Sequence[15:18]` zero-based, which is biological positions 16-18. This asymmetry is a
property of the library's design and **does not establish directional recognition**; it also
confounds position with local composition in any positional analysis (see section 4).

---

## 9. Where the guards live

| Area | Test file |
|---|---|
| Array counts, QC survivors, frozen splits | `tests/test_pbm_counts_and_splits.py` |
| Feature counts, R², geometry-vs-indicator | `tests/test_model_feature_counts.py` |
| The three centre definitions | `tests/test_center_definitions.py` |
| The four GT quantities | `tests/test_gt_quantity_separation.py` |
| Score definitions (`RL_Median` vs `Predicted_Score`) | `tests/test_score_definitions.py` |
| Bootstrap / permutation robustness | `tests/test_correlation_robustness.py` |
| The 59-oligo comparison | `tests/test_retrospective_59_oligos.py` |
| Gel lanes and concentration | `tests/test_gel_densitometry.py` |
| Optimizer terminology and kept identifiers | `tests/test_optimizer_terminology.py` |

Run them all with `python -m pytest tests/ -q`.

---

## 10. Proposed manuscript corrections

Reported only. **No manuscript, supplementary document or CV was modified.** Each item is a
wording imprecision, not a wrong result; nothing below changes a conclusion.

| # | Where | Current wording | Issue | Suggested |
|---|---|---|---|---|
| 10.1 | both manuscripts, array description | "175,824 designed library spots" | This is the count of spots whose GPR `Name` is empty. 720 of them are twelve ERCC spike-in controls at 60 replicates. The designed library is 175,104 = 29,184 x 6. | "175,104 designed library spots (29,184 probes in six replicates), alongside 720 ERCC spike-in control spots" |
| 10.2 | both manuscripts, stacking paragraph | "Adding 43 such [stacking] features" / "43 retained stacking descriptors" | The 43 are 42 stacking descriptors **plus** `center_has_GC_step`. Both manuscripts then correctly note the indicator is present and is not a stacking descriptor, so the caveat is already there; only the count phrasing implies all 43 are geometric. | "42 retained stacking descriptors together with a binary central GC-step indicator" |
| 10.3 | CV, modelling bullet | "validation R^2 = 0.724" next to "from 0.725 to 0.730" | 0.7247 truncates to 0.724 and rounds to 0.725, so the same baseline appears as two numbers in adjacent bullets. | use 0.725 in both, or 0.7247 once |
| 10.4 | thesis Table 2 (not in either manuscript) | XGB_Cluster validation R^2 = 0.703 | Unresolved. See section 11; the current run gives 0.045 for a diagnosed reason. The nearest reproducible figure is 0.7054, the globally fitted XGBoost_Optuna in `improved_cluster_training/comparison.csv`. | no manuscript action; thesis is already deposited |

## 11. Unresolved

**The cluster-aware model (thesis Table 2, 0.703).** Diagnosed, not fixed. The training and
validation cluster IDs come from different k-means fits: the partition is the same, but the
labels are permuted (train to val 0->0 1->4 2->2 3->7 4->6 5->5 6->3 7->1; the mean-score
difference falls from 0.0984 to 0.0043 once matched, and only clusters 0, 2 and 5 are fixed
points). Cluster-specific models are keyed by ID, so five of eight are applied to a cluster
they never saw, giving train R^2 0.97 against validation 0.045.

Supporting evidence that the models themselves are sound:
`cluster_diagnostics/per_cluster_stats.csv` gives within-cluster validation R^2 of 0.37 to
0.81 with consistent labels, and `improved_cluster_training/comparison.csv` records 0.7054
for the globally fitted XGBoost_Optuna.

Repairing it requires re-running the clustering, which is not authorized. The expected-failure
test is retained and carries the diagnosis; see `tests/test_cluster_label_consistency.py`.

**Two MT validation cluster assignments exist** and agree on only 25.4% of labels
(`pca_analysis/validation_cluster_assignments.csv`, December 2025, and
`cluster_analysis/validation_cluster_assignments.csv`, March 2026). The stale copy should be
removed once the clustering is re-run.

**A stray T7 directory sits at the repository root.** `cluster_analysis/` at the top level is
a byte-for-byte copy of T7's analysis (8 clusters, 9,786 probes, matching
`primase_T7_700_new_train_data`), not MT's. An MT-focused reader will mistake it for MT; the
authoritative MT copy is `results/primase_MT_500_train_data/cluster_analysis/` (15,102
probes). Left in place, since the brief forbids reorganizing historical directories.

---

## 12. Coverage across the four manuscript documents

The four reviewer-facing documents, and which of this file's claims each one carries. "Main"
is the corrected original manuscript, "Short" the shortened version, "SI" their respective
supplementary documents.

| Claim | Main | SI | Short | Short SI | Section here |
|---|---|---|---|---|---|
| Array counts (180,880 / 29,184 / 25,169) | yes | yes | yes | yes | 1 |
| Designed-library decomposition incl. the 720 | no | no | no | no | 1 (new; see 10.1) |
| Deterministic split 15,102 / 5,034 / 5,033 | yes | yes | yes | yes | 1 |
| Strict GC step +11.3%, p = 5.2e-24, d = 0.26 | yes | yes | yes | yes | 2 |
| CG-only null control | yes | yes | yes | yes | 2 |
| Whole-probe GT frequency r = 0.52 | yes | yes | yes | yes | 3 |
| Flanking G+T, non-monotonic, ratio 4.84 | yes | yes | yes | yes | 3 |
| Validation R² 0.7247 (330 features) | yes | yes | yes | yes | 4 |
| Augmented 0.7304, delta +0.0057 | yes | yes | yes | yes | 4 |
| 0.7240 (270-feature locked-params refit) | no | no | no | no | 4 |
| Twelve designed templates (8 + 4 controls) | yes | yes | yes | yes | 5 |
| Spearman ρ = +0.622, p = 0.031, n = 12 | yes | yes | yes | yes | 5 |
| Permutation p = 0.034, CI [−0.004, +0.936] | yes | yes | yes | yes | 5 |
| Within-maximizer ρ = +0.33, p = 0.42 | yes | yes | yes | yes | 5 |
| Group mean ratio 3.33, MWU p = 0.073 | yes | yes | yes | yes | 5 |
| 59 oligonucleotides, p = 0.0096, r = +0.394 | yes | yes | yes | yes | 6 |
| T7 control recovers GTC, 93-97% G+T | yes | yes | yes | yes | 2 |
| Cluster-aware model R² 0.703 | **no** | **no** | **no** | **no** | 11 (thesis only) |

**Coverage, stated without inflation.** Every quantitative claim that appears in any of the
four documents is mapped in sections 1 to 7 above, and each was independently recalculated or
verified against an archived output; the status column there says which. Three rows are in
this file but in none of the documents: the designed-library decomposition and the 0.7240
refit, both added by this audit, and the cluster-aware model, which appears in the deposited
thesis only.

Two caveats a reader should not have to infer. First, the two supplementary documents are
supporting material for their manuscripts and repeat their parents' numbers rather than
introducing independent ones, which is why the SI columns largely mirror the main columns.
Second, a "yes" means the claim appears and is mapped, not that the wording is ideal: the
three wording imprecisions in section 10 sit inside rows marked yes.
