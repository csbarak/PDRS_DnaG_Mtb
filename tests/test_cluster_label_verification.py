"""Regression guards from the 2026-12-27 authorized cluster verification.

What the verification established, and what these pin:

  * the recovered 336-feature representation (all 2/3/4-mer counts, built with
    product('ATGC', ...)) plus the archived scaler and k-means reproduce the archived
    TRAINING labels exactly, 15,102/15,102;
  * `validation_cluster_assignments_counts_minmax_k8.csv` is exactly correct;
  * `validation_cluster_assignments.csv` is not, and is NOT merely the same partition
    renamed: it comes from a different fit (ARI 0.748, with splits and a merge);
  * with correct labels the cluster-specific models reach validation R2 0.7166, against
    0.1279 with the stale labels. The labels are the cause.

The heavy arm (fitting eight models) is not repeated here; it lives in
results/primase_MT_500_train_data/cluster_label_verification_2026-12-27/.
"""
import io
import json
import os

import numpy as np
import pandas as pd
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CD = os.path.join(REPO, "results", "primase_MT_500_train_data", "cluster_analysis")
VERIFY = os.path.join(REPO, "results", "primase_MT_500_train_data",
                      "cluster_label_verification_2026-12-27")
# The active file was corrected on 2026-12-27; the original is preserved as evidence.
SUPERSEDED = os.path.join(CD, "historical_superseded",
                          "validation_cluster_assignments_SUPERSEDED_2026-03-16.csv")

pytestmark = pytest.mark.skipif(
    not os.path.exists(os.path.join(CD, "encoding_method.pkl")),
    reason="archived MT clustering artifacts are not available",
)


def test_the_kmer_base_order_is_ATGC_not_ACGT():
    """The order sets the column order and MinMaxScaler is per-column, so 'ACGT' silently
    misaligns all 336 features and still *looks* plausible (ARI 0.69 instead of 1.00)."""
    from src.analysis.cluster_label_verification import BASES, kmer_feature_names

    assert tuple(BASES) == ("A", "T", "G", "C")
    names = kmer_feature_names()
    assert len(names) == 336 == 4**2 + 4**3 + 4**4
    assert names[0] == "AA" and names[16] == "AAA" and names[16 + 64] == "AAAA"
    assert len(set(names)) == 336


def test_archived_clustering_is_the_counts_minmax_336_feature_fit():
    from src.analysis.cluster_label_verification import load_archived_clustering

    method, scaler, kmeans = load_archived_clustering(CD)
    assert method == "Counts_MinMax"
    assert scaler.n_features_in_ == 336
    assert kmeans.n_clusters == 8
    assert kmeans.cluster_centers_.shape == (8, 336)


def test_recovered_representation_reproduces_the_archived_training_labels():
    """The check that validates everything else: exact, not approximate."""
    from src.analysis.cluster_label_verification import (
        assign_with_archived_model, compare_labelings, load_archived_clustering)

    _, scaler, kmeans = load_archived_clustering(CD)
    tr = pd.read_csv(os.path.join(CD, "cluster_assignments.csv"))
    labels, _ = assign_with_archived_model(tr["Sequence"].tolist(), scaler, kmeans)

    c = compare_labelings(tr["Cluster"].values, labels, n_clusters=8)
    assert c.raw_agreement == 1.0, (
        "the recovered representation no longer reproduces the archived training labels "
        "(raw agreement %.6f); check the k-mer base order first" % c.raw_agreement
    )
    assert c.adjusted_rand == 1.0
    assert c.best_mapping == {i: i for i in range(8)}


def test_the_active_assignment_is_correct_and_the_superseded_one_is_not():
    """The active file was regenerated on 2026-12-27 and now agrees exactly; the superseded
    copy is kept under historical_superseded/ and must still disagree, since it is the
    evidence for the discrepancy."""
    from src.analysis.cluster_label_verification import (
        assign_with_archived_model, compare_labelings, load_archived_clustering)

    _, scaler, kmeans = load_archived_clustering(CD)
    active = pd.read_csv(os.path.join(CD, "validation_cluster_assignments.csv"))
    ref = pd.read_csv(os.path.join(CD, "validation_cluster_assignments_counts_minmax_k8.csv"))
    # Match by sequence identifier rather than trusting position.
    assert (ref["Sequence"].values == active["Sequence"].values).all()

    correct, _ = assign_with_archived_model(active["Sequence"].tolist(), scaler, kmeans)
    assert compare_labelings(ref["Cluster"].values, correct, 8).raw_agreement == 1.0
    assert compare_labelings(active["Cluster"].values, correct, 8).raw_agreement == 1.0

    if os.path.exists(SUPERSEDED):
        old = pd.read_csv(SUPERSEDED)
        merged = old.merge(active, on="Sequence", suffixes=("_old", "_new"))
        assert len(merged) == len(active)
        assert (merged["Cluster_old"] != merged["Cluster_new"]).mean() > 0.8


def test_the_stale_labels_are_a_different_fit_not_a_renaming():
    """The claim that this is a pure permutation was withdrawn; this pins the correction.

    A renaming would give ARI 1.0 and a bijection. What is actually there is ARI ~0.75 with
    splits and a merge: stale clusters 0 and 7 both fall into correct cluster 0.
    """
    from src.analysis.cluster_label_verification import (
        assign_with_archived_model, compare_labelings, load_archived_clustering)

    if not os.path.exists(SUPERSEDED):
        pytest.skip("the superseded assignment is not available")
    _, scaler, kmeans = load_archived_clustering(CD)
    stale = pd.read_csv(SUPERSEDED)
    correct, _ = assign_with_archived_model(stale["Sequence"].tolist(), scaler, kmeans)
    c = compare_labelings(stale["Cluster"].values, correct, 8)

    assert 0.7 < c.adjusted_rand < 0.9, (
        "ARI %.4f: at ~1.0 this really would be a renaming and the report's section 3 would "
        "need rewriting; near 0 it would be unrelated" % c.adjusted_rand
    )
    assert not c.is_permutation
    # Two stale clusters landing in one correct cluster is what rules out a bijection.
    table = c.contingency.values
    assert (table[:, 0] > 300).sum() >= 2, "the merge into correct cluster 0 is gone"
    assert np.bincount(stale["Cluster"].values, minlength=8).tolist() != \
        np.bincount(correct, minlength=8).tolist(), "cluster sizes now agree"


def test_correct_labels_recover_the_reported_performance():
    """Causality: only the validation labels differed between the two arms."""
    path = os.path.join(VERIFY, "summary.json")
    if not os.path.exists(path):
        pytest.skip("verification summary not present")
    d = json.load(io.open(path, encoding="utf-8"))

    assert d["overall_val_r2_correct"] == pytest.approx(0.7166, abs=5e-4)
    assert d["overall_val_r2_stale"] == pytest.approx(0.1279, abs=5e-4)
    # Substantiates thesis Table 2 without anything having been tuned to reach it.
    assert abs(d["overall_val_r2_correct"] - d["archived_thesis_claim"]) < 0.02
    assert d["overall_val_r2_correct"] > d["overall_val_r2_stale"] + 0.5


def test_every_cluster_is_positive_once_labels_are_correct():
    path = os.path.join(VERIFY, "per_cluster_correct_labels.csv")
    if not os.path.exists(path):
        pytest.skip("per-cluster verification output not present")
    d = pd.read_csv(path)
    assert len(d) == 8
    assert int(d["n_train"].sum()) == 15_102
    assert int(d["n_val"].sum()) == 5_034
    assert (d["val_r2"] > 0).all(), (
        "a cluster went non-positive under correct labels: %s" % d.to_dict("records")
    )
    stale_path = os.path.join(VERIFY, "per_cluster_stale_labels.csv")
    if os.path.exists(stale_path):
        s = pd.read_csv(stale_path)
        assert (s["val_r2"] < 0).sum() >= 5, "the stale arm no longer shows the collapse"


def test_the_unexplained_residual_is_recorded_not_smoothed_over():
    """The historical collapse was 0.045; the stale path reproduces 0.1279. The gap is real
    and the report must keep saying so.

    Reads the TRACKED copy under docs/, so this guard survives a clone: `results/` is
    gitignored, so the generated report itself is not in version control.
    """
    path = os.path.join(REPO, "docs", "CLUSTER_LABEL_VERIFICATION.md")
    assert os.path.exists(path), "the tracked verification report is missing"
    text = io.open(path, encoding="utf-8").read()
    assert "0.045" in text and "0.1279" in text
    assert "not fully explained" in text.lower() or "not all of it" in text.lower()


def test_the_withdrawn_permutation_claim_stays_withdrawn():
    """The "same partition, only renamed" claim was too strong. The tracked report must keep
    saying so, and must keep the feature-space evidence that replaced it."""
    text = io.open(os.path.join(REPO, "docs", "CLUSTER_LABEL_VERIFICATION.md"),
                   encoding="utf-8").read().lower()
    assert "withdrawn" in text
    assert "not a pure label permutation" in text or "not a pure permutation" in text
    assert "0.748" in text, "the ARI that disproved the renaming is gone"
    assert "centroid" in text, "the feature-space evidence is gone"
    assert "atgc" in text, "the base-order finding is gone"
