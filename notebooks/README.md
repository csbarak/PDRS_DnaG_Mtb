# Research Notebooks

A chronological walkthrough of the computational analysis behind the *Mycobacterium
tuberculosis* DnaG primase study, written for reviewers, biologists, computational
researchers and future collaborators.

Each notebook states a research question, explains the method, **calls the project's own
functions from `src/`**, shows the numbers those calls produce, displays the existing
verified figures, and ends with an interpretation that separates what was measured from
what it means.

**Outputs are saved in the notebooks.** You can read all eight on GitHub, with their
tables and figures, without installing anything or running the pipeline.

---

## Reading order

The notebooks build on each other. Read them in order on a first pass.

| # | Notebook | Question it answers | Execution | Thesis figures |
|---|---|---|---|---|
| 01 | [Data and Quality Control](01_Data_and_Quality_Control.ipynb) | What turns a raw scan into 25,169 binding scores? | **Committed data only** | Fig 1-4, 6b-13 |
| 02 | [T7 Positive Control](02_T7_Positive_Control.ipynb) | Does the pipeline recover a recognition sequence that is already known? | Archived results tree | (pipeline validation) |
| 03 | [Central GC Recognition](03_Central_GC_Recognition.ipynb) | Does the central dinucleotide step change binding, and by how much? | **Committed data only** (+ archive cross-check) | Fig 22, 23, 24c; 5a, 5b, 11, 12 |
| 04 | [GT and Flanking Context](04_GT_and_Flanking_Context.ipynb) | Do the 27 positions outside the centre relate to binding? | **Committed data only** | Fig 22, 23 |
| 05 | [Features and Clustering](05_Features_and_Clustering.ipynb) | Does the library fall into sequence neighbourhoods, and are they useful? | Archived results tree | Fig 14, 15a-c, Table 1 |
| 06 | [Machine Learning](06_Machine_Learning.ipynb) | How much of binding is predictable from sequence? | Archived results tree | Table 2; Fig 16a, 16b, 17, 18, 20 |
| 07 | [Sequence Optimization](07_Sequence_Optimization.ipynb) | What sequences does the frozen model prefer, and are they stable? | Archived run tree | Table 4; Fig 5c, 26b |
| 08 | [Experimental Validation](08_Experimental_Validation.ipynb) | Do model-preferred sequences work at the bench? | **Committed data only** | Fig 28, 29; 31, 32, Table 5 |

Figure numbers are the **thesis** numbers recorded in
[`src/pipeline/stages.py`](../src/pipeline/stages.py), the only figure mapping this
repository carries. The manuscript renumbers its figures.

### If you only read one

- **For the central scientific claim:** notebook 03.
- **For how far the claims are tested:** notebook 08.
- **For the known defect and its correction:** notebook 05.

---

## Provenance: every result is labelled

A reader cannot otherwise tell a freshly computed number from an archived one, so each
result carries a badge:

| Badge | Meaning |
|---|---|
| **RECOMPUTED** | run when the notebook was executed, by a canonical function from `src/`, on committed inputs |
| **ARCHIVE-VERIFIED** | loaded from a verified historical artifact, with its source file and run named |
| **EXISTING FIGURE** | an existing verified figure, displayed as saved |

Where an artifact is missing, the notebook **says so and shows nothing**. No value is
substituted, approximated or quietly skipped.

### Which original functions each notebook uses

Every notebook imports from `src/`. The table separates functions that are **executed**
when the notebook runs from those **shown** with their real signature and call site but
not executed, because they fit a model, run an optimisation, or write to the results tree.

| # | Executed from `src/` | Shown, not executed |
|---|---|---|
| 01 | `src.pipeline.stages` registry | `FlowPreprocessor._split_by_modulo_and_save` |
| 02 | `src.pipeline.stages` registry | — |
| 03 | `ValidationWorkflowsMixin.GC_STEP_STRICT_8`, `StatisticalTester.test_motif_presence_enrichment` | — |
| 04 | `StatisticalTester.test_dinucleotide_content_enrichment` | — |
| 05 | `ExploratoryDataAnalysis.extract_kmer_count_features`, `.count_kmers_overlapping` | `PCAAnalyzer.prepare_features` |
| 06 | — | `ModelWorkflowsMixin.run_shape_augmented_model` |
| 07 | `generation_stability.has_gc_step` | `SequenceWorkflowsMixin.run_sequence_generation`, `generation_stability.pool_agreement` |
| 08 | `correlation_robustness`, `ValidationWorkflowsMixin._retrospective_gc_step_comparison` | — |

Notebook 07 also prints the hill-climbing loop by reading it out of the live source file
with `inspect`, so the code shown cannot drift from the code that runs.

### What the executed calls reproduce

| Quantity | Notebook | Recomputed | Published |
|---|---|---|---|
| GC step vs neither, two-sided p | 03 | 5.164e-24 | 5.16e-24 |
| GC step vs neither, mean difference | 03 | +11.33% | +11.3% |
| GC step vs neither, Cohen's d | 03 | +0.2620 | +0.26 |
| Flanking G+T quintile range | 04 | 0.386 | 0.386 |
| Marginal range ratio | 04 | 4.84 | 4.84 |
| k-mer feature count | 05 | 336 | 336 |
| 12 templates, Spearman rho | 08 | +0.6224 | +0.622 |
| 12 templates, parametric p | 08 | 0.0307 | 0.031 |
| Bootstrap 95% CI | 08 | [-0.004, +0.936] | [-0.004, +0.936] |
| Permutation p, two-sided | 08 | 0.0339 | 0.034 |
| 59 oligos, Mann-Whitney p | 08 | 0.0096 | 0.0096 |
| 59 oligos, rank-biserial r | 08 | +0.394 | +0.394 |

Values labelled **ARCHIVE-VERIFIED** are read from the historical run and results trees
rather than recomputed. No model is retrained, no clustering is refitted and no
optimisation is rerun by any notebook in this collection.

## Running them yourself

**You do not need to.** The outputs are saved. To re-execute:

```bash
pip install -r ../requirements-notebooks.txt
jupyter lab            # or: jupyter notebook
```

Notebooks 01, 03, 04 and 08 run on **committed data alone**. The others read archived
result trees, which are too large to commit and are found through environment variables:

```bash
export PRIMASE_RESULTS=/path/to/results
export PRIMASE_RUNS=/path/to/runs/seed_stability
```

Without them, those notebooks report each missing artifact and continue; the outputs
saved here were produced with both available.

To execute all eight from the command line:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/0*.ipynb
```

---

## Scope

**Included:** quality control, the T7 control, central GC recognition, flanking context,
features and clustering, modelling, sequence design, and both bench experiments.

**Deliberately excluded:**

- **Whole-genome scanning** and the **MongoDB export**: optional infrastructure that
  reproduces no reported result (see
  [docs/OPTIONAL_INFRASTRUCTURE.md](../docs/OPTIONAL_INFRASTRUCTURE.md)).
- **Cross-primase experiments.** Other primases were run on T7 arrays during method
  development. Those results are unpublished and appear nowhere in this collection.
- **The reserved 5,033-probe split.** Sealed, and never opened by any notebook. There is
  therefore **no independent test figure** in this project, and none is quoted.

---

## Related documentation

| Document | What it gives you |
|---|---|
| [docs/FUNCTION_REFERENCE.md](../docs/FUNCTION_REFERENCE.md) | every reported quantity traced to the function that computes it |
| [docs/REPRODUCIBILITY.md](../docs/REPRODUCIBILITY.md) | each published number with its input, output and reproduction command |
| [docs/REVIEWER_GUIDE.md](../docs/REVIEWER_GUIDE.md) | the claims and what supports each |
| [docs/PIPELINE.md](../docs/PIPELINE.md) | all 29 stages, 26 of them in the default workflow |
| [REPRODUCE.md](../REPRODUCE.md) | end-to-end reproduction instructions |

---

## A note on terminology

The code and archived columns use `simple_rl`, `greedy_rl`, `RL_Median` and "episode".
**These names are historical.** The algorithm is **steepest-ascent hill climbing**: no
reward signal, no value function, no policy, nothing learned between restarts. Notebook
07 sets this out. The names are kept so archived outputs stay readable.
