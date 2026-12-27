# Cluster label verification, 2026-12-27

Authorized targeted rerun. Clustering was **not** refitted: the archived training-split
objects were reused and applied correctly. No hyperparameter was tuned, no methodology was
changed to chase 0.703, and the reserved test split was not opened.

Written to a new directory. No historical output was overwritten; checksums of the archived
artifacts were recorded before any work began
(`repo_backups/2026-12-27_pre_cluster_verification/archived_cluster_checksums.txt`).

---

## 1. The recovered representation reproduces the archived clustering exactly

| Check | Result |
|---|---|
| `encoding_method.pkl` | `Counts_MinMax` |
| archived scaler | `MinMaxScaler`, 336 features |
| archived k-means | k = 8, centers (8, 336) |
| **archived training labels reproduced** | **15,102 / 15,102, ARI = 1.000000, identity mapping** |

336 = 16 + 64 + 256: every 2-mer, 3-mer and 4-mer, counted with overlap.

**One detail decided this.** The pipeline builds k-mers with `product('ATGC', ...)`, not
`'ACGT'`. The base order fixes the column order, and `MinMaxScaler` is per-column, so the
wrong order silently misaligns all 336 features. Reconstructing with `ACGT` reproduced the
archived labels at only ARI 0.69, which looks like a near-miss rather than a bug. With
`ATGC` it is exact. Anything built on the wrong order would have been quietly wrong.

## 2. Two archived validation files disagree, and one of them is right

Both carry `Sequence`, so rows were matched by identifier, not by position.

| File | vs the correct assignment | Cluster sizes |
|---|---|---|
| `validation_cluster_assignments_counts_minmax_k8.csv` | **raw 1.000000, ARI 1.000000** | identical |
| `validation_cluster_assignments.csv` | raw 0.0763, ARI 0.7480 | **different** |

"Correct" means the only valid procedure for held-out data: transform with the **fitted**
scaler, predict with the **fitted** k-means. No k-means was fit on validation.

`..._counts_minmax_k8.csv` is exactly right. `validation_cluster_assignments.csv`, the file
the downstream code reads, is not.

## 3. GPT's caution was justified: this is NOT a pure label permutation

My earlier claim, that the partition is identical and only the IDs are permuted, was **too
strong and is withdrawn.** Two mappings computed **without any binding score** agree exactly:

| Method | Mapping |
|---|---|
| Euclidean distance between centroids, scaled feature space | `{0:5, 1:7, 2:6, 3:1, 4:3, 5:4, 6:2, 7:0}` |
| Hungarian on the contingency table (membership overlap) | `{0:5, 1:7, 2:6, 3:1, 4:3, 5:4, 6:2, 7:0}` |

So the relabeling is systematic and real. But the partition is **not** identical:

- matched centroid distance 0.4718 against 1.4895 to the next-best centroid, a ratio of
  0.317. A renaming of the same partition would put each centroid essentially on top of its
  match, not a third of the way to its neighbour.
- the contingency table shows splits and a merge, not a bijection: stale cluster 3 divides
  462/257 across correct clusters 1 and 5, stale cluster 4 divides 537/327 across 3 and 5,
  and stale clusters **0 and 7 both** land in correct cluster 0 (319 and 366).
- ARI 0.748, not 1.0.

**The accurate statement:** `validation_cluster_assignments.csv` comes from a *different
clustering fit*, which found broadly similar structure (ARI 0.748) under permuted names. It
is not the same partition renamed.

## 4. Causality, tested directly

One model per training cluster, archived per-cluster Optuna parameters, 330 features,
identical in both arms. **Only the validation labels differ.**

| Validation labels | Overall validation R² | Per-cluster range |
|---|---|---|
| stale (`validation_cluster_assignments.csv`) | **0.1279** | −0.78 to +0.71; **six of eight negative** |
| correct (archived objects applied properly) | **0.7166** | **+0.23 to +0.80; all positive** |

For reference: thesis Table 2 claims 0.703, and the archived globally fitted
`XGBoost_Optuna` reached 0.7054.

The labels are the cause. Nothing else changed.

## 5. Honest reading of the number

**0.7166 is slightly above the thesis's 0.703** (+0.0136), and nothing was tuned to get
there: the hyperparameters came from the archived table as stored. So thesis Table 2 is
substantiated, and the 0.703 figure is sound.

**One thing is not fully explained.** The historical collapse was recorded as **0.045**, and
reproducing the stale-label path here gives **0.1279**, not 0.045. The stale labels account
for most of the collapse but not all of it; the remaining gap belongs to some further
difference in that historical run which this verification did not identify. Reported rather
than smoothed over.

## 6. The actual defect, and what would fix it

`assign_validation_to_clusters` reads `validation_cluster_assignments.csv` and validates the
cache **by modification time**, not by content. Here the stale file is dated 2026-03-16 and
`cluster_assignments.csv` 2026-04-04, so the guard does fire and a current run would
recompute correctly. The file is nonetheless wrong on disk, and a timestamp guard cannot tell
a wrong file from a right one.

Suggested, not done (outside the authorized scope):

1. Delete `validation_cluster_assignments.csv`, or regenerate it from the archived objects,
   so the correct labels are what sits on disk.
2. Validate the cache **by content**: re-predict a sample with the fitted objects and confirm
   the labels match, rather than trusting mtime.
3. Store the labels beside the sequence identifier and join on it, so position can never
   silently stand in for identity.

## 7. Files

The numeric outputs live under
`results/primase_MT_500_train_data/cluster_label_verification_2026-12-27/`, which is
gitignored like the rest of `results/`, so they stay on the machine that produced them.
This document is the tracked copy of the findings.


| File | Contents |
|---|---|
| `summary.json` | the two overall R² values and the archived references |
| `per_cluster_correct_labels.csv` | per-cluster n and R², correct labels |
| `per_cluster_stale_labels.csv` | the same under the stale labels |
| `validation_labels_compared.csv` | 5,034 rows: sequence, stale label, correct label |
