# Reviewer guide

A review path through this repository for someone checking the science, not the code. You
should be able to verify any reported finding without reading the implementation.

Three companion documents, in the order you are likely to want them:

| Document | What it is for |
|---|---|
| **this file** | what was done, what was found, and how to check one finding at a time |
| [REPRODUCIBILITY.md](REPRODUCIBILITY.md) | every quantitative claim traced to function, input, output, command and verification status |
| [PIPELINE.md](PIPELINE.md) | the 29 pipeline stages in order, generated from the stage definitions |
| [../REPRODUCE.md](../REPRODUCE.md) | figure-by-figure and table-by-table reproduction commands |
| [DEVELOPER_GUIDE.md](DEVELOPER_GUIDE.md) | only if you intend to change the code |

**Before anything else:** reproducing results never involves the reserved test split. It is
sealed, the pipeline cannot reach it, and scoring it requires an explicit opt-in. Validation
R² is a selection-time figure, not an independent test estimate.

---

## 1. The scientific workflow

```
  (1) PBM experiment                 single-stranded DNA protein binding microarray,
      180,880 spots                  M. tuberculosis DnaG at 5 uM; T7 as control
          |
  (2) Quality control                corner/control/saturation checks, replicate
      25,169 probes                  aggregation and outlier filtering
          |                          -> 29,184 unique probes -> 25,169 retained
          |
  (3) Deterministic split            stable sort by score, index % 5
      15,102 / 5,034 / 5,033         train / validation / RESERVED (never opened)
          |
  (4) Feature engineering            381 designed; 330 fitted after filtering
          |                          composition, positional encoding, stacking geometry
          |
  (5) Model training                 XGBoost with locked Optuna parameters,
      validation R2 0.72             five-fold CV on train, selection on validation
          |
  (6) Statistical analyses           centre GC-step effect, whole-probe GT frequency,
          |                          flanking composition, clustering
          |
  (7) Sequence optimization          greedy local search (steepest-ascent hill climbing)
      12 templates                   8 maximizers + 4 minimization controls
          |
  (8) Experimental evaluation        in vitro primer synthesis, gel densitometry
                                     at 750 nM enzyme (a DIFFERENT assay and a
                                     different concentration from the PBM above)
          |
```

Stages 1 to 3 are data preparation; 4 to 6 are the model and the statistics it supports;
7 and 8 are the prospective test. That is the whole of the reported work.

Whole-genome scanning and comparisons with the other primases run in the lab are **not**
part of it. They are exploratory, they support no reported claim, and they do not run in
a default workflow; see [OPTIONAL_INFRASTRUCTURE.md](OPTIONAL_INFRASTRUCTURE.md). The
retrospective panel of 59 genomic oligonucleotides in stage 8 is a bench experiment on
genome-derived 36-mers, not a scan of a genome.

**Three quantities that are easy to conflate, and are kept distinct throughout:**

| | What it is | Where it comes from |
|---|---|---|
| **measured binding** | PBM fluorescence, normalized | the array (stage 2) |
| **predicted binding** | model output for a sequence | the trained model (stage 5) |
| **primer synthesis** | long-product band intensity, arbitrary units | the gel (stage 8) |

A correlation between the second and the third is the prospective test. Neither is the first.

**Enzyme concentrations belong to their own assay.** The PBM ran at **5 uM** protein (the
source records are named `..._5uMprotein_...`). The primer-synthesis gels ran at **750 nM**,
with a second gel at 1.5 uM that is not in this repository. Do not carry a gel concentration
back onto the PBM, or treat the two gel concentrations as replicates of each other.

---

## 2. Principal findings, with the function that computes each

Every row is reproducible with the command given. The full table with inputs and outputs is
in [REPRODUCIBILITY.md](REPRODUCIBILITY.md). The status column takes exactly two values, and
the difference matters:

- **recomputed** — the audit recalculated the value from data in this repository and got the
  reported number. The statistics are in this class.
- **archive-verified** — the value was read back from the archived output the pipeline wrote
  and matches, but re-deriving it means **retraining the model**, which the audit did not do.
  Every model performance figure is in this class.

A reviewer who wants an independent check should start with a recomputed row; an
archive-verified row tells you the number is faithfully recorded, not that it was refitted.

| # | Finding | Result | Function | Command | Status |
|---|---|---|---|---|---|
| 1 | **T7 recognition control** recovers the known GTC preference | optimizer reaches 93-97% G+T | `run_eda_analysis`, `run_generate_sequences` | `--flow eda generate_seq --config config/T7_700_new_config.yaml` | recomputed |
| 2 | **Strict central GC step** raises binding | +11.3%, p = 5.2e-24, d = 0.26 | `_gc_step_three_group_statistics` | `--stages synthesis` | recomputed |
| 3 | **CG-only internal control**: no statistically significant difference from the neither-step group was detected | +0.3%, p = 0.757 | same function, third group | `--stages synthesis` | recomputed |
| 4 | **Whole-probe GT frequency** is the strongest single correlate | Pearson r = 0.52, Spearman ρ = 0.43 | `run_eda_analysis` (`dinuc_GT`) | `--stages eda` | recomputed |
| 5 | **Flanking G+T composition** is also associated with binding | marginal range ratio 4.84 (a ratio of ranges, not an effect size), non-monotonic | `run_synthesis_analysis` | `--stages synthesis` | recomputed |
| 6 | **Centre x flank decomposition** | see panel | `run_synthesis_analysis` | `--stages synthesis` | recomputed |
| 7 | **Predictive model** | validation R² 0.7247 (330 features) | `run_shape_augmented_model` | `--stages shape_model` | archive-verified |
| 7a | **Locked-params sanity check** | validation R² 0.7240 (**270** features; a separate fit, not 7 rounded) | `run_final_test` with `--val-only` | `--stages final_test_val` | archive-verified |
| 8 | **Augmented feature set** adds little | 0.7247 -> 0.7304 (+0.0057) | `run_shape_augmented_model` | `--stages shape_model` | archive-verified |
| 9 | **Twelve designed templates** | 8 maximizers + 4 controls | `run_generate_sequences` | `--stages generate_seq` | stochastic, see §4 |
| 10 | **Primer synthesis evaluation** | group mean ratio 3.33; MWU two-sided p = 0.073 | `_rl_template_validation` | `--stages candidate_comparison` | recomputed |
| 11 | **Predicted vs measured synthesis** | ρ = +0.622, p = 0.031, n = 12 | `_rl_template_validation` | `--stages candidate_comparison` | recomputed |
| 12 | **Bootstrap and permutation robustness** | permutation p = 0.034; 95% CI [−0.004, +0.936] | `correlation_robustness` | `--stages candidate_comparison` | recomputed |
| 13 | **Retrospective 59 oligonucleotides** | 28 vs 31, medians 22,392 / 15,736, p = 0.0096 | `_retrospective_gc_step_comparison` | `--stages experimental_validation` | recomputed |

**Two rankings that are not interchangeable** (finding 9 feeds both): the centre-level
optimization ranking uses `RL_Median`, while any statistic across all twelve templates uses
`Predicted_Score`, which is the only score defined for the minimization controls. They give
different orders. See §5 of [REPRODUCIBILITY.md](REPRODUCIBILITY.md).

---

## 3. Reviewer execution paths

Prefer one stage at a time. None of these opens the reserved split.

```bash
python run_pipeline.py --primase MT --stages <stage>     # one stage
python run_pipeline.py --primase MT --status             # what has already run
```

| Finding | Stage | Needs | Produces | Retrain? | Time |
|---|---|---|---|---|---|
| 2, 3, 5, 6 | `synthesis` | train split | `synthesis_analysis/` + `gc_step_statistics.csv` | no | ~1 min |
| 4 | `eda` | train split | `eda/` tables and figures | no | few min |
| 7, 8 | `shape_model` | train + validation splits | `shape_augmented_model/summary.csv`, `predictions.csv` | **yes** | long |
| 7a | `final_test_val` | train + validation splits | `final_test/val_sanity_summary.csv` | yes, locked params | ~1 min, reproduces to 16 digits |
| 9 | `generate_seq` | trained model | `candidate_generation/` | **yes** | long, GPU-dependent |
| 10, 11, 12 | `candidate_comparison` | gel densitometry + candidates table | `rl_template_validation*.csv/.png`, `eda_vs_rl_rerank.csv` | no | ~1 min |
| 13 | `experimental_validation` | `data/experimental_59_oligos.csv` | `retrospective_gc_step_59oligos.csv` | no | ~1 min |

**The cheapest meaningful check** is `--stages final_test_val`: about a minute, and it
reproduces to the last digit, so it tells you immediately whether your environment matches.

**The cheapest check of the central claim** is `--stages synthesis`, which recomputes the
GC-step statistics without touching a model.

**To verify the guards rather than the pipeline**, run the test suite: `python -m pytest
tests/ -q`. Several tests recompute published numbers from the committed data, so a green
suite is itself evidence. Read §4 before treating skips as verification.

Everything is also checkable without running anything: the audit recomputed each value and
`docs/REPRODUCIBILITY.md` records what matched.

---

## 4. Reproducibility status, stated honestly

**Independently recalculated from data in this repository.** Findings 2, 3, 4, 5, 6, 10, 11,
12 and 13; all array and quality-control counts; the split; every feature count; the four
validation R² values. These are the claims a reviewer can check directly.

**Verified against archived outputs rather than recomputed.** Finding 7's 0.7240 variant
(`final_test/val_sanity_summary.csv`) and finding 8 (`shape_augmented_model/summary.csv`).
Re-deriving them means retraining.

**Requires experimental files that are not in the repository.** The 1.5 µM gel. Only the
750 nM gel is here, so no statistic in this codebase covers the second enzyme concentration.
The two concentrations are different experimental conditions, not replicates.

**Depends on stochastic training.** Finding 9: the twelve templates come from a search with
random restarts, and GPU XGBoost varies slightly between runs. The 20-centre candidate pool
is stable under reseeding, but individual ranks are not; do not expect an exact rank to
reproduce.

**Resolved, with a residual.** The cluster-aware model (thesis Table 2, 0.703) reaches
validation R² **0.7166** once validation probes are assigned with the fitted training-split
scaler and k-means. That supports the reported value without exactly reproducing it, and no
hyperparameter was tuned to reach it. The figure appears in the **thesis only**, not in
either manuscript. Details: [CLUSTER_LABEL_VERIFICATION.md](CLUSTER_LABEL_VERIFICATION.md).

**Not computational at all.** Gel photographs and the experimental schematics are original
images. They cannot be regenerated from code; only the densitometry derived from them can.
Source assets are under `data/lab_gel_quantification/` and `figures/`.

---

## 5. Known limitations

- Stacking parameters are tabulated from double-stranded DNA and used here as proxies in a
  single-stranded context.
- The probe library is asymmetric (15 nt 5' flank, 3 nt centre, 12 nt 3' flank). This
  confounds position with local composition in positional analyses and **does not establish
  directional recognition**.
- The augmented-model gain (+0.0057) exceeds run-to-run variation (~0.003) but is small, and
  the augmented block contains a binary GC-step indicator as well as 42 geometric
  descriptors, so the gain cannot be credited to geometry alone.
- n = 12 for the prospective bench test counts templates, not repeats.
- A change in model residuals is a property of the model, not a measurement of the enzyme.
- Clustering and prediction use **different feature representations**: clustering uses 336
  k-mer counts (every 2-, 3- and 4-mer), the predictive model uses 330 engineered features.
  The near-identical counts are a coincidence, not a correspondence.
