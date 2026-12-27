# Developer guide

How this codebase is put together, written for the person who has to extend it rather than
run it once. If you want to *reproduce a number*, use [REPRODUCIBILITY.md](REPRODUCIBILITY.md).
If you want to *run the pipeline*, use [PIPELINE.md](PIPELINE.md) and
[../REPRODUCE.md](../REPRODUCE.md). This file is about where things live and why.

---

## 1. The shape of the thing

There is one entry point and one stage list:

```
run_pipeline.py          --primase MT --stages eda stats ...
  └── src/pipeline/stages.py        29 Stage() records: name, flow, args, requires, outputs
      └── mainClass.py --flow <f>   dispatches one flow
          └── src/core/PrimaseDataWorkflow.py
              └── class SequenceAnalysisManager(...the six mixins)
```

Note the mismatch: the file is `PrimaseDataWorkflow.py`, the class inside it is
**`SequenceAnalysisManager`**. It is assembled from six **mixins**, one per area, each a file
of `run_*` methods plus private helpers:

| Mixin file (`src/core/workflows/`) | What it owns |
|---|---|
| `eda_workflows.py` | exploratory analysis, centre statistics, the two-signal synthesis |
| `model_workflows.py` | XGBoost training, cluster-aware models, the shape-augmented comparison |
| `feature_workflows.py` | feature construction and reduction |
| `sequence_workflows.py` | candidate generation and the bench-validation comparison |
| `validation_workflows.py` | experimental validation, the 59-oligo analysis |
| `genome_frequency_workflows.py` | genome k-mer scans. **Optional**: exploratory, reproduces no reported result, and excluded from the default workflow ([OPTIONAL_INFRASTRUCTURE.md](OPTIONAL_INFRASTRUCTURE.md)) |

Because they are mixins, `self` inside any of them is the one workflow object, and
`self.config`, `self._path(...)` and the loaded data are shared. That is why a method in
`validation_workflows.py` can use `output_path` without being handed it explicitly, and it is
also why adding a method is cheap: define it on the mixin and it is available on the workflow.

**Where to put new work.** Analysis goes in the mixin that owns the area, as a method, not in
a standalone script. Scripts under `scripts/` are for one-off plotting and document generation,
and anything in them that produces a published number should be moved into a mixin so the
pipeline can regenerate it. `src/analysis/` holds small, dependency-free computational pieces
that several mixins can import (`correlation_robustness.py` is the model to copy).

---

## 2. Configuration

One profile per primase under `config/primases/` (`MT.yaml`, `T7_700_new_config.yaml`, ...).
A flow reads `self.config`, so adding a dataset usually means adding a profile, not adding
code. Keys that matter:

- `gel_densitometry_csv` — bench validation is **skipped with a message** when this is absent,
  which is how non-MT primases run the same flow without a gel.
- `random_state` — defaults to 42 when absent.
- `LOCKED_XGB_PARAMS` lives in `src/utils.py`, not in the profiles: the Optuna search is not
  re-run, and every flow uses the locked parameters.

---

## 3. The data path, and the one rule that matters

```
data/{PRIMASE}_gpr_files/        raw GenePix scans          (gitignored, large)
  -> data/Primase_QC/{PRIMASE}/  per-array QC output
     MT_500_processed.csv              25,169 probes, post-filter
     MT_500_aggregated_with_seq.csv    the same, with sequence and score
  -> data/primase_MT_500_{train,val,test}_data.csv   15,102 / 5,034 / 5,033
```

**The reserved split is sealed.** `data/primase_MT_500_test_data.csv` is not read by
`run_pipeline.py`. The only thing that would open it is `--flow final_test` *without*
`--val-only`, and no stage does that: stage 13 is `final_test_val`, which passes `--val-only`.
Validation R² (0.724) is therefore **not** a test score and must never be written up as one.

`_split_by_modulo_and_save` refuses to overwrite an existing split file. This is deliberate:
quality-control changes shift the `index % 5` assignment, so a silent rewrite would move
reserved probes into training and destroy the seal without any visible error.

`data/.gitignore` is an allowlist: it ignores `*` and re-admits specific small files with `!`.
That is why the 1.8 GB archive and the raw GPR files cannot be committed by accident, and why
a new data file you *want* tracked needs an explicit `!` line.

---

## 4. Quantities that look alike and are not

These are the distinctions that most need care when extending the pipeline. Four
traps, each now covered by a test.

**Two score columns.** `RL_Median` is a per-centre median across optimization restarts and is
**NaN for all four minimization controls**. `Predicted_Score` is a per-sequence prediction and
exists for all twelve templates. Any statistic over all twelve uses `Predicted_Score`. Mixing
them would mix two scales in one vector.

**Three centre groupings.** Strict 5'-GC-3' is **8** trinucleotides (GCA, GCC, GCG, GCT, AGC,
CGC, GGC, TGC); CG-only is **6**; neither is **50**. CGC and GCG contain a GC step and are in
the strict group. Strict vs neither gives +11.3%; the pooled GC-or-CG grouping gives +6.4%,
smaller because CG-only centres behave like centres with neither step. CG-only is the internal
control, not a weaker version of the signal.

**Four GT quantities.** `dinuc_GT` (GT over the whole 30-mer), combined GT+TG, G+T base
fraction over the whole probe, and flanking-only G+T over the 27 flanking positions. They are
not interchangeable and the figures use different ones.

**Two feature counts.** The baseline fits 330 features; the shape-augmented model fits 372.
The decomposition matters, because the three correlation-filtered features do not all come
from the same side: the augmented block is 45 designed, loses 2 (`Slide_max`,
`Stacking_mean`), so **43** are added; the baseline loses 1 (`avg_mw_per_base`), so **329**
survive; 329 + 43 = 372. The manuscripts and CV say "43 retained descriptors alongside 329 of
the 330 baseline features", which is the exact phrasing to copy. R² = 0.724 (more precisely
0.7247) belongs to the **baseline**; the augmented model reaches 0.7304. And the 45-feature
block is 44 geometric summaries plus `center_has_GC_step`, a binary **sequence** indicator, so
the gain is not a geometry result.

---

## 5. Names kept for compatibility

The optimizer is **steepest-ascent hill climbing**: enumerate every single-nucleotide
neighbour of the free positions (27 × 3 = 81 with the centre fixed), score them with the frozen
model, move to the argmax only on strict improvement, stop at a local optimum. No reward
signal, no value function, no policy, no credit assignment, nothing learned during the search.
An "episode" is one restart from a fresh random start.

These names are nevertheless kept, because archived results, committed figures and the
manuscripts' labels refer to them:

`simple_rl.py`, `SimpleRLGenerator`, `RL_Median`, `rl_template_validation*`,
`eda_vs_rl_rerank.csv`, `rl_top8_per_motif`, `fig:rl_*`, and the figure file
`directional_gt_reading.png` (whose panel actually shows local G+T composition).

Treat them as historical identifiers. Describe the method as greedy local search in anything
written for other people. `tests/test_optimizer_terminology.py` pins **both** directions: the
prose must not call it reinforcement learning, and the identifiers must not be renamed away.

---

## 6. Generated documentation

`docs/PIPELINE.md` is written by `python -m src.pipeline.docs` from `src/pipeline/stages.py`
and `src/pipeline/stage_guide.py`, and says so in its first lines. **Editing it by hand is
wasted work**: the next generation overwrites you. Change the stage record and regenerate.

`docs/feature_catalog.csv` is written by `scripts/generate_feature_catalog.py` from the block
list in that script. Same rule.

`README.md`, `REPRODUCE.md`, this file and `REPRODUCIBILITY.md` are hand-maintained.

---

## 7. Reproducibility mechanics

Seeded resampling uses `numpy.random.default_rng(0)` with B = P = 10000. In
`correlation_robustness` the bootstrap is drawn **first** and the permutation from the same
generator, so **call order is part of the result**: reordering those two blocks changes every
number without raising anything. The permutation p-value uses the add-one estimator
`(hits + 1) / (n + 1)`, which can never return 0, so a p of exactly zero in output is a bug
rather than a very strong result.

Degenerate bootstrap resamples (fewer than `min_unique` distinct values) are skipped rather
than counted, and the kept count is reported as `n_bootstrap_kept`. Check it when a CI looks
implausibly tight.

GPU XGBoost varies slightly between runs; CPU runs reproduce to the last digit. Stage 13
reproduces to 16 digits and is the fastest way to tell whether an environment change has moved
the model.

---

## 8. Working on this safely

- **Run the guards first.** `python -m pytest tests/ -q` before and after. They exist to catch
  exactly the class of confusion described in section 4, and several of them assert *wording* in
  docstrings and documents, so a rename can fail a test legitimately. Read the failure before
  changing the test.
- **Never weaken a test to make the suite pass.** If a guard fires, either the change is wrong
  or the guard's premise has genuinely changed; the second needs a commit message explaining
  why.
- **Don't re-measure from a plot.** A committed figure can be staler than the script that drew
  it. Regenerate from the stage and compare numbers, not images.
- **Pipeline code is not presentation code.** Don't edit a workflow to improve how a figure
  looks; the figure scripts exist for that.
- **Check `--status` and `--resume`** before re-running a long chain; the cluster cache can be
  stale, which is a known open issue.

---

## 9. Known open issues

| Issue | Where | Effect |
|---|---|---|
| Stale cluster cache | `pca_clustering` / `improved_cluster` | a resumed run can read clusters from a previous configuration |
| One-sided p reported alongside two-sided | bench validation stats | two-sided is primary; the one-sided value is secondary and should be labelled as such wherever it appears |
| 1.5 µM gel absent | `data/lab_gel_quantification/` | any claim resting on the second concentration is not reproducible from this repository |
| `db_export` untested | `src/pipeline/db_export.py` | optional stage, not exercised by the suite |
| Duplicate import block | `sequence_workflows.py` lines 20-22 and 37-39 | harmless, pre-existing; left alone deliberately |

---

## Cluster assignment caches

`assign_validation_to_clusters` caches its result, and the cache is validated by **content and
provenance**, not by modification time. Each saved assignment is written with a sidecar,
`<file>.provenance.json`, fingerprinting:

| Recorded | Why |
|---|---|
| k-means cluster centres, k, feature count | identifies the fit, not the file |
| the scaler's **learned** parameters | a refit scaler of the same class must not pass |
| any further fitted transformation, e.g. a PCA | same reason, for the whole chain |
| the feature ordering | scaling is per-column, so order is part of the definition |
| the set of sequences | the cache must describe this population |
| the sequence-to-cluster assignment | editing or swapping the labels is rejected |

On load the fingerprint is recomputed and any mismatch is rejected with a reason. Labels are
then joined to the caller's sequences **by sequence identifier**; the join must be unique and
complete, and fails loudly on duplicate, missing, blank or surplus identifiers. Row order is
never treated as identity, and reordering a file alone does not invalidate it: both the
sequence and assignment digests are order-independent.

**If you add a fitted step to the clustering chain**, pass it in `transforms` so it enters the
fingerprint. An object that exposes none of the recognised learned attributes
(`_FITTED_ATTRS`) is treated as unverifiable, and cache reuse is **disabled** for it rather
than assumed harmless. Extend `_FITTED_ATTRS` to support a new transformation properly.

Bumping `SCHEMA_VERSION` invalidates existing sidecars by design: the next run recomputes and
rewrites them, which is cheap, while silently accepting an old record is not.

Guards: `tests/test_cluster_assignment_cache.py`.
