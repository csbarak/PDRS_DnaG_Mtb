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

### What is recomputed, and what it agrees with

Four notebooks recompute published statistics from committed data and check them against
the archived pipeline output. All agree exactly:

| Quantity | Recomputed | Archived / published |
|---|---|---|
| GC step vs neither: n, delta, d, p | 1,776; +11.33%; d 0.262; p 5.164e-24 | identical |
| CG-only vs neither | 1,451; +0.28%; d 0.0066; p 0.757 | identical |
| Flanking G+T quintile marginals | 0.565 / 0.429 / 0.400 / 0.566 / 0.786 | identical |
| Marginal range ratio | 0.386 / 0.080 = 4.84 | 4.84 (published as ~4.9) |
| 12 templates, Predicted_Score vs long product | rho +0.622, p 0.031 | identical |
| Bootstrap CI, permutation p | [-0.004, +0.936], p 0.034 | identical |
| 59 oligonucleotides, GC step | 28/31; medians 22,392/15,736; p 0.0096; r +0.394 | identical |

---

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
