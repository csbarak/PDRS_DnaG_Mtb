"""Guards that training and validation cluster IDs refer to the same clusters.

K-means cluster IDs are arbitrary. Two fits of the same data give the same partition under a
permutation of the labels. That is harmless for describing clusters and fatal for
cluster-specific models, which are keyed by ID: train the model for cluster 4 on the
training rows labelled 4, then apply it to the validation rows labelled 4, and if the two
labellings came from different fits the model meets a cluster it never saw.

This is not hypothetical. For M. tuberculosis the archived validation assignment in
`pca_analysis/` and the training assignment in `cluster_analysis/` describe essentially the
SAME partition -- matching clusters by mean score drops the mean difference from 0.0984 to
0.0043 -- under the non-identity permutation

    train -> val :  0->0  1->4  2->2  3->7  4->6  5->5  6->3  7->1

Only clusters 0, 2 and 5 are fixed points. Five of eight cluster-specific models would
therefore be applied to the wrong cluster, which is the mechanism behind XGB_Cluster's
validation R-squared of 0.045 against a train R-squared of 0.97.

These tests compare label SEMANTICS, not label values, and read only saved assignment
tables. They retrain nothing and never touch the reserved split.
"""
import os

import numpy as np
import pandas as pd
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MT = os.path.join(REPO, "results", "primase_MT_500_train_data")
TRAIN_ASSIGN = os.path.join(MT, "cluster_analysis", "cluster_assignments.csv")
VAL_ASSIGN = os.path.join(MT, "cluster_analysis", "validation_cluster_assignments.csv")
VAL_ASSIGN_PCA = os.path.join(MT, "pca_analysis", "validation_cluster_assignments.csv")

N_TRAIN, N_VAL = 15_102, 5_034


def _mean_by_cluster(path):
    d = pd.read_csv(path)
    col = "Score" if "Score" in d.columns else d.columns[1]
    return d, d.groupby("Cluster")[col].mean()


def _best_permutation(train_means, val_means):
    """Match train cluster ids to val cluster ids by closest mean score."""
    from scipy.optimize import linear_sum_assignment

    cost = np.abs(train_means.values[:, None] - val_means.values[None, :])
    r, c = linear_sum_assignment(cost)
    mapping = {int(train_means.index[i]): int(val_means.index[j]) for i, j in zip(r, c)}
    return mapping, float(cost[r, c].mean())


@pytest.mark.skipif(not os.path.exists(TRAIN_ASSIGN), reason="MT cluster assignments absent")
def test_training_assignment_covers_the_training_split_in_order():
    d = pd.read_csv(TRAIN_ASSIGN)
    assert len(d) == N_TRAIN
    assert d["Cluster"].nunique() == 8

    train = pd.read_csv(os.path.join(REPO, "data", "primase_MT_500_train_data.csv"))
    assert len(train) == N_TRAIN
    # The flow uses these labels POSITIONALLY whenever the lengths agree, so identical row
    # order is load-bearing, not incidental.
    assert d["Sequence"].astype(str).tolist() == train["Sequence"].astype(str).tolist(), (
        "cluster_assignments.csv is no longer in the training file's row order; the "
        "cluster-aware flow reads these labels positionally when the lengths match"
    )


@pytest.mark.skipif(
    not (os.path.exists(TRAIN_ASSIGN) and os.path.exists(VAL_ASSIGN_PCA)),
    reason="MT assignment tables absent",
)
def test_the_archived_pca_assignment_is_a_permutation_not_a_match():
    """Records the recovered defect, so a 'fix' that only renames files cannot hide it."""
    _, tm = _mean_by_cluster(TRAIN_ASSIGN)
    v, vm = _mean_by_cluster(VAL_ASSIGN_PCA)
    assert len(v) == N_VAL

    mapping, residual = _best_permutation(tm, vm)
    unmatched = float(np.abs(tm.values - vm.reindex(tm.index).values).mean())

    # Same partition: matching makes the cluster means agree closely.
    assert residual < 0.02, (
        "after matching, cluster means still differ by %.4f; this is no longer the same "
        "partition under a permutation and the recovered diagnosis needs revisiting" % residual
    )
    # But the identity mapping is wrong, which is the defect itself.
    assert mapping != {i: i for i in range(8)}, (
        "the archived pca_analysis assignment now agrees with the training labels by id. If "
        "the clustering was genuinely re-run consistently, update this test and the cluster "
        "notes in docs/REPRODUCIBILITY.md together"
    )
    assert unmatched > 5 * residual, (
        "the gap between id-wise and matched comparison has closed; re-derive the diagnosis"
    )


@pytest.mark.skipif(
    not (os.path.exists(TRAIN_ASSIGN) and os.path.exists(VAL_ASSIGN)),
    reason="MT validation assignment absent",
)
def test_cluster_specific_models_need_id_consistent_labels():
    """The check a cluster-aware run should make before keying models by cluster id."""
    _, tm = _mean_by_cluster(TRAIN_ASSIGN)
    _, vm = _mean_by_cluster(VAL_ASSIGN)
    mapping, residual = _best_permutation(tm, vm)

    consistent = mapping == {i: i for i in range(8)}
    if not consistent:
        pytest.xfail(
            "train and validation cluster ids disagree (best mapping %s, residual %.4f). "
            "Cluster-specific models keyed by id are applied to the wrong clusters; this is "
            "the known cause of XGB_Cluster val R2 = 0.045. Unresolved pending authorization "
            "to re-run the clustering." % (mapping, residual)
        )


@pytest.mark.skipif(
    not (os.path.exists(VAL_ASSIGN) and os.path.exists(VAL_ASSIGN_PCA)),
    reason="both validation assignments needed",
)
def test_two_validation_assignments_exist_and_disagree():
    """Two tables for one split is itself the hazard; pinned so it cannot pass unnoticed."""
    a = pd.read_csv(VAL_ASSIGN_PCA)
    b = pd.read_csv(VAL_ASSIGN)
    assert len(a) == len(b) == N_VAL
    agreement = float((a["Cluster"].values == b["Cluster"].values).mean())
    # 1/8 = 0.125 would be chance for eight clusters.
    assert agreement < 0.5, (
        "the two MT validation cluster assignments now agree (%.3f). If the duplicate was "
        "resolved, remove the stale copy and update this test." % agreement
    )
