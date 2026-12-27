"""Behavioral tests for content- and provenance-validated assignment caching.

These exercise the real functions on real fitted objects. They do not inspect source text,
and they do not restate the fix: each one constructs a situation the old mtime-only guard
would have accepted and checks that it is now rejected, with a reason.

Covered: stale cache rejection (different fit, different scaler, different feature order,
different sequence set, missing sidecar), shuffled rows, feature ordering, and identifier
alignment (duplicate, missing and surplus identifiers).
"""
import io
import json
import os

import numpy as np
import pandas as pd
import pytest
from sklearn.cluster import KMeans
from sklearn.preprocessing import MinMaxScaler

from src.core.cluster_assignment_cache import (
    PROVENANCE_SUFFIX, align_labels_by_sequence, fingerprint_clustering,
    fingerprint_sequences, provenance_path, validate_cached_assignment, write_assignment)


@pytest.fixture
def fitted(tmp_path):
    """A small but genuine scaler + k-means, with sequences and an assignment on disk."""
    rng = np.random.default_rng(0)
    seqs = ["".join(rng.choice(list("ATGC"), 12)) for _ in range(120)]
    seqs = list(dict.fromkeys(seqs))  # unique identifiers
    names = ["f%02d" % i for i in range(8)]
    X = rng.normal(size=(len(seqs), len(names)))

    scaler = MinMaxScaler().fit(X)
    kmeans = KMeans(n_clusters=4, n_init=10, random_state=0).fit(scaler.transform(X))
    labels = kmeans.predict(scaler.transform(X))

    path = str(tmp_path / "assignments.csv")
    write_assignment(path, sequences=seqs, labels=labels, scaler=scaler, kmeans=kmeans,
                     feature_names=names, scores=np.arange(len(seqs), dtype=float))
    return dict(path=path, seqs=seqs, names=names, X=X, scaler=scaler, kmeans=kmeans,
                labels=labels, tmp=tmp_path)


# ---------------------------------------------------------------- the cache is reusable


def test_a_matching_cache_is_reused(fitted):
    labels, reason = validate_cached_assignment(
        fitted["path"], fitted["seqs"], fitted["scaler"], fitted["kmeans"], fitted["names"])
    assert reason is None
    assert np.array_equal(labels, fitted["labels"])


def test_the_sidecar_records_what_identifies_the_fit(fitted):
    rec = json.load(io.open(provenance_path(fitted["path"]), encoding="utf-8"))
    for key in ("kmeans_digest", "scaler_digest", "feature_order_digest",
                "sequence_set_digest", "n_clusters", "n_features"):
        assert key in rec, "provenance omits %s" % key
    assert rec["n_clusters"] == 4


# ------------------------------------------------------------- stale caches are rejected


def test_a_cache_from_a_different_kmeans_fit_is_rejected(fitted):
    """The case that caused the 0.703 discrepancy: a plausible file from another fit."""
    other = KMeans(n_clusters=4, n_init=10, random_state=99).fit(
        fitted["scaler"].transform(fitted["X"]) + 0.5)
    labels, reason = validate_cached_assignment(
        fitted["path"], fitted["seqs"], fitted["scaler"], other, fitted["names"])
    assert labels is None
    assert "k-means" in reason


def test_a_cache_from_a_different_scaler_is_rejected(fitted):
    """A refit scaler of the same TYPE must not pass: the digest covers what it learned."""
    other = MinMaxScaler().fit(fitted["X"] * 3.0 + 1.0)
    labels, reason = validate_cached_assignment(
        fitted["path"], fitted["seqs"], other, fitted["kmeans"], fitted["names"])
    assert labels is None
    assert "scaler" in reason


def test_a_different_feature_ORDER_is_rejected(fitted):
    """Same names, different order. Scaling is per-column, so order is load-bearing: this is
    the ATGC-versus-ACGT failure in miniature, and it is invisible to any count-based check."""
    reordered = list(reversed(fitted["names"]))
    assert sorted(reordered) == sorted(fitted["names"])
    labels, reason = validate_cached_assignment(
        fitted["path"], fitted["seqs"], fitted["scaler"], fitted["kmeans"], reordered)
    assert labels is None
    assert "feature ordering" in reason


def test_a_different_sequence_set_is_rejected(fitted):
    labels, reason = validate_cached_assignment(
        fitted["path"], fitted["seqs"][:-5], fitted["scaler"], fitted["kmeans"],
        fitted["names"])
    assert labels is None
    assert "different set of sequences" in reason


def test_a_cache_without_a_provenance_sidecar_is_rejected(fitted):
    os.remove(provenance_path(fitted["path"]))
    labels, reason = validate_cached_assignment(
        fitted["path"], fitted["seqs"], fitted["scaler"], fitted["kmeans"], fitted["names"])
    assert labels is None
    assert "provenance" in reason


def test_a_corrupt_sidecar_is_rejected_rather_than_crashing(fitted):
    io.open(provenance_path(fitted["path"]), "w", encoding="utf-8").write("{not json")
    labels, reason = validate_cached_assignment(
        fitted["path"], fitted["seqs"], fitted["scaler"], fitted["kmeans"], fitted["names"])
    assert labels is None
    assert "provenance" in reason


def test_an_old_schema_is_rejected(fitted):
    p = provenance_path(fitted["path"])
    rec = json.load(io.open(p, encoding="utf-8"))
    rec["schema_version"] = 0
    json.dump(rec, io.open(p, "w", encoding="utf-8"))
    labels, reason = validate_cached_assignment(
        fitted["path"], fitted["seqs"], fitted["scaler"], fitted["kmeans"], fitted["names"])
    assert labels is None
    assert "schema" in reason


# --------------------------------------------------------- row order is never identity


def test_shuffled_rows_are_realigned_not_misread(fitted):
    """A reordered file must still give each sequence ITS label. Reading positionally would
    return a plausible vector with the labels mixed up and no error."""
    rng = np.random.default_rng(1)
    order = rng.permutation(len(fitted["seqs"]))
    df = pd.read_csv(fitted["path"]).iloc[order].reset_index(drop=True)
    df.to_csv(fitted["path"], index=False)

    labels, reason = validate_cached_assignment(
        fitted["path"], fitted["seqs"], fitted["scaler"], fitted["kmeans"], fitted["names"])
    assert reason is None
    assert np.array_equal(labels, fitted["labels"]), "labels follow row order, not identity"
    # And the positional read really would have been wrong, so the test has teeth.
    assert not np.array_equal(df["Cluster"].values, fitted["labels"])


def test_a_shuffled_REQUEST_order_is_honoured(fitted):
    rng = np.random.default_rng(2)
    order = rng.permutation(len(fitted["seqs"]))
    wanted = [fitted["seqs"][i] for i in order]
    labels, reason = validate_cached_assignment(
        fitted["path"], wanted, fitted["scaler"], fitted["kmeans"], fitted["names"])
    assert reason is None
    assert np.array_equal(labels, fitted["labels"][order])


def test_the_sequence_fingerprint_ignores_order_but_not_content(fitted):
    a = fingerprint_sequences(fitted["seqs"])
    b = fingerprint_sequences(list(reversed(fitted["seqs"])))
    assert a["sequence_set_digest"] == b["sequence_set_digest"]
    c = fingerprint_sequences(fitted["seqs"][:-1])
    assert a["sequence_set_digest"] != c["sequence_set_digest"]


# ------------------------------------------------------------- identifier alignment fails loudly


def test_duplicate_identifiers_fail_explicitly(fitted):
    df = pd.read_csv(fitted["path"])
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    df.to_csv(fitted["path"], index=False)
    with pytest.raises(ValueError, match="ambiguous"):
        align_labels_by_sequence(fitted["path"], fitted["seqs"])


def test_missing_identifiers_fail_explicitly(fitted):
    df = pd.read_csv(fitted["path"]).iloc[:-3]
    df.to_csv(fitted["path"], index=False)
    with pytest.raises(ValueError, match="does not cover"):
        align_labels_by_sequence(fitted["path"], fitted["seqs"])


def test_surplus_identifiers_fail_explicitly(fitted):
    df = pd.read_csv(fitted["path"])
    extra = df.iloc[[0]].copy()
    extra["Sequence"] = "AAAAAAAAAAAA"
    pd.concat([df, extra], ignore_index=True).to_csv(fitted["path"], index=False)
    with pytest.raises(ValueError, match="not requested"):
        align_labels_by_sequence(fitted["path"], fitted["seqs"])


def test_a_blank_identifier_fails_explicitly(fitted):
    df = pd.read_csv(fitted["path"])
    df.loc[0, "Sequence"] = None
    df.to_csv(fitted["path"], index=False)
    with pytest.raises(ValueError, match="missing sequence identifiers"):
        align_labels_by_sequence(fitted["path"], fitted["seqs"])


def test_a_missing_cluster_column_fails_explicitly(fitted):
    pd.read_csv(fitted["path"]).drop(columns=["Cluster"]).to_csv(fitted["path"], index=False)
    with pytest.raises(ValueError, match="no `Cluster` column"):
        align_labels_by_sequence(fitted["path"], fitted["seqs"])


def test_fingerprinting_refuses_an_unfitted_or_unordered_input(fitted):
    with pytest.raises(ValueError, match="fitted k-means"):
        fingerprint_clustering(fitted["scaler"], None, fitted["names"])
    with pytest.raises(ValueError, match="feature ordering"):
        fingerprint_clustering(fitted["scaler"], fitted["kmeans"], [])


# ------------------------------------------------------------- the real MT assignment

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CD = os.path.join(REPO, "results", "primase_MT_500_train_data", "cluster_analysis")
ACTIVE = os.path.join(CD, "validation_cluster_assignments.csv")
REFERENCE = os.path.join(CD, "validation_cluster_assignments_counts_minmax_k8.csv")
HISTORICAL = os.path.join(CD, "historical_superseded",
                          "validation_cluster_assignments_SUPERSEDED_2026-03-16.csv")


@pytest.mark.skipif(not os.path.exists(ACTIVE), reason="MT assignments not available")
def test_the_active_mt_assignment_carries_provenance():
    assert os.path.exists(ACTIVE + PROVENANCE_SUFFIX), (
        "the active assignment has no provenance sidecar, so it cannot be validated"
    )
    rec = json.load(io.open(ACTIVE + PROVENANCE_SUFFIX, encoding="utf-8"))
    assert rec["n_clusters"] == 8
    assert rec["n_features"] == 336, "the clustering representation is not the 336 k-mers"
    assert rec["n_sequences"] == 5034
    assert rec["assignment_digest"], "the labels themselves are not covered by the provenance"
    assert rec["transforms_verifiable"] is True
    # Counts_MinMax has no PCA step; if one appears, the provenance must cover it.
    assert rec["transform_names"] == [] or "pca" in rec["transform_names"]


@pytest.mark.skipif(not os.path.exists(ACTIVE), reason="MT assignments not available")
def test_tampering_with_the_real_mt_labels_would_be_caught(tmp_path):
    """Run the guard against the real file, on a copy, so the committed data is untouched."""
    import shutil

    copy = str(tmp_path / "validation_cluster_assignments.csv")
    shutil.copy(ACTIVE, copy)
    shutil.copy(ACTIVE + PROVENANCE_SUFFIX, copy + PROVENANCE_SUFFIX)

    df = pd.read_csv(copy)
    df.loc[0, "Cluster"] = (int(df.loc[0, "Cluster"]) + 1) % 8
    df.to_csv(copy, index=False)

    from src.analysis.cluster_label_verification import (
        kmer_feature_names, load_archived_clustering)

    _, scaler, kmeans = load_archived_clustering(CD)
    labels, reason = validate_cached_assignment(
        copy, df["Sequence"].tolist(), scaler, kmeans, kmer_feature_names())
    assert labels is None
    assert "modified or replaced" in reason


@pytest.mark.skipif(not (os.path.exists(ACTIVE) and os.path.exists(REFERENCE)),
                    reason="MT assignments not available")
def test_the_active_mt_assignment_matches_the_correct_one_exactly():
    """The required check: ARI = 1.0 against the independently correct archived file."""
    from sklearn.metrics import adjusted_rand_score

    a = pd.read_csv(ACTIVE)
    b = pd.read_csv(REFERENCE)
    merged = a.merge(b, on="Sequence", suffixes=("_active", "_ref"))
    assert len(merged) == len(a) == 5034, "the two files do not cover the same sequences"
    assert adjusted_rand_score(merged["Cluster_active"], merged["Cluster_ref"]) == 1.0
    assert (merged["Cluster_active"] == merged["Cluster_ref"]).all()


@pytest.mark.skipif(not os.path.exists(HISTORICAL), reason="historical copy not available")
def test_the_superseded_assignment_is_preserved_and_still_differs():
    """It must be kept as evidence, and must not be quietly 'fixed' into agreement."""
    from sklearn.metrics import adjusted_rand_score

    old = pd.read_csv(HISTORICAL)
    assert len(old) == 5034
    new = pd.read_csv(ACTIVE)
    merged = old.merge(new, on="Sequence", suffixes=("_old", "_new"))
    assert len(merged) == 5034
    ari = adjusted_rand_score(merged["Cluster_old"], merged["Cluster_new"])
    assert 0.7 < ari < 0.9, (
        "the preserved historical labels now agree with the active ones (ARI %.4f); the "
        "evidence for the discrepancy has been lost" % ari
    )
    assert os.path.exists(os.path.join(os.path.dirname(HISTORICAL), "PROVENANCE.md"))


# ======================================================================================
# Assignment-content integrity: editing or replacing the labels without rewriting the
# provenance must be rejected, while a mere reordering must still pass.
# ======================================================================================


def test_an_edited_label_is_rejected(fitted):
    """A single flipped label, provenance untouched. Nothing else about the file changes."""
    df = pd.read_csv(fitted["path"])
    original = int(df.loc[0, "Cluster"])
    df.loc[0, "Cluster"] = (original + 1) % 4
    df.to_csv(fitted["path"], index=False)

    labels, reason = validate_cached_assignment(
        fitted["path"], fitted["seqs"], fitted["scaler"], fitted["kmeans"], fitted["names"])
    assert labels is None
    assert "modified or replaced" in reason


def test_a_wholesale_label_replacement_is_rejected(fitted):
    """The failure that started all of this: a labels file from somewhere else, dropped in
    with the right sequences and the right row count."""
    df = pd.read_csv(fitted["path"])
    rng = np.random.default_rng(7)
    df["Cluster"] = rng.integers(0, 4, size=len(df))
    df.to_csv(fitted["path"], index=False)

    labels, reason = validate_cached_assignment(
        fitted["path"], fitted["seqs"], fitted["scaler"], fitted["kmeans"], fitted["names"])
    assert labels is None
    assert "modified or replaced" in reason


def test_a_permuted_relabeling_is_rejected(fitted):
    """Same partition, renamed clusters: the exact situation that produced the 0.703
    discrepancy. The partition is intact, so only a content digest catches it."""
    mapping = {0: 2, 1: 3, 2: 0, 3: 1}
    df = pd.read_csv(fitted["path"])
    df["Cluster"] = df["Cluster"].map(mapping)
    df.to_csv(fitted["path"], index=False)

    labels, reason = validate_cached_assignment(
        fitted["path"], fitted["seqs"], fitted["scaler"], fitted["kmeans"], fitted["names"])
    assert labels is None
    assert "modified or replaced" in reason


def test_reordering_alone_is_still_accepted(fitted):
    """Order independence must survive the content check: a reordered file is the same
    assignment and must not be rejected."""
    rng = np.random.default_rng(11)
    df = pd.read_csv(fitted["path"])
    df.iloc[rng.permutation(len(df))].reset_index(drop=True).to_csv(fitted["path"], index=False)

    labels, reason = validate_cached_assignment(
        fitted["path"], fitted["seqs"], fitted["scaler"], fitted["kmeans"], fitted["names"])
    assert reason is None
    assert np.array_equal(labels, fitted["labels"])


def test_the_assignment_digest_ignores_order_but_not_content(fitted):
    from src.core.cluster_assignment_cache import assignment_digest

    seqs, labels = fitted["seqs"], fitted["labels"]
    order = np.random.default_rng(3).permutation(len(seqs))
    assert assignment_digest(seqs, labels) == assignment_digest(
        [seqs[i] for i in order], labels[order])

    flipped = labels.copy()
    flipped[0] = (flipped[0] + 1) % 4
    assert assignment_digest(seqs, labels) != assignment_digest(seqs, flipped)


def test_a_sidecar_without_an_assignment_digest_is_rejected(fitted):
    rec = json.load(io.open(provenance_path(fitted["path"]), encoding="utf-8"))
    del rec["assignment_digest"]
    json.dump(rec, io.open(provenance_path(fitted["path"]), "w", encoding="utf-8"))

    labels, reason = validate_cached_assignment(
        fitted["path"], fitted["seqs"], fitted["scaler"], fitted["kmeans"], fitted["names"])
    assert labels is None
    assert "no assignment digest" in reason


# ======================================================================================
# Fitted transformations (PCA and the like): fingerprinted by their learned parameters,
# and cache reuse refused outright when those cannot be read.
# ======================================================================================


@pytest.fixture
def with_pca(tmp_path, fitted):
    """The same setup, with a fitted PCA between scaling and k-means."""
    from sklearn.decomposition import PCA

    pca = PCA(n_components=4, random_state=0).fit(fitted["scaler"].transform(fitted["X"]))
    path = str(tmp_path / "pca_assignments.csv")
    write_assignment(path, sequences=fitted["seqs"], labels=fitted["labels"],
                     scaler=fitted["scaler"], kmeans=fitted["kmeans"],
                     feature_names=fitted["names"], transforms={"pca": pca})
    return dict(fitted, path=path, pca=pca)


def test_a_matching_pca_is_reused(with_pca):
    labels, reason = validate_cached_assignment(
        with_pca["path"], with_pca["seqs"], with_pca["scaler"], with_pca["kmeans"],
        with_pca["names"], transforms={"pca": with_pca["pca"]})
    assert reason is None
    assert np.array_equal(labels, with_pca["labels"])


def test_a_refit_pca_is_rejected(with_pca):
    """A PCA of the same class and component count, refit on shifted data."""
    from sklearn.decomposition import PCA

    other = PCA(n_components=4, random_state=0).fit(
        with_pca["scaler"].transform(with_pca["X"]) + 2.0)
    labels, reason = validate_cached_assignment(
        with_pca["path"], with_pca["seqs"], with_pca["scaler"], with_pca["kmeans"],
        with_pca["names"], transforms={"pca": other})
    assert labels is None
    assert "transformation differs" in reason


def test_a_pca_with_fewer_components_is_rejected(with_pca):
    from sklearn.decomposition import PCA

    other = PCA(n_components=2, random_state=0).fit(
        with_pca["scaler"].transform(with_pca["X"]))
    labels, reason = validate_cached_assignment(
        with_pca["path"], with_pca["seqs"], with_pca["scaler"], with_pca["kmeans"],
        with_pca["names"], transforms={"pca": other})
    assert labels is None
    assert "transformation differs" in reason


def test_dropping_the_pca_entirely_is_rejected(with_pca):
    """A cache written with a PCA must not be reused by a pipeline that has none."""
    labels, reason = validate_cached_assignment(
        with_pca["path"], with_pca["seqs"], with_pca["scaler"], with_pca["kmeans"],
        with_pca["names"], transforms=None)
    assert labels is None
    assert "transformation differs" in reason


def test_adding_a_pca_to_a_cache_written_without_one_is_rejected(fitted, with_pca):
    labels, reason = validate_cached_assignment(
        fitted["path"], fitted["seqs"], fitted["scaler"], fitted["kmeans"],
        fitted["names"], transforms={"pca": with_pca["pca"]})
    assert labels is None
    assert "transformation differs" in reason


class _OpaqueTransform:
    """A fitted-looking object exposing no learned parameters, so its provenance cannot be
    established. Stands for any future transformation this module does not yet understand."""

    def transform(self, X):  # pragma: no cover - never called
        return X


def test_an_unverifiable_transformation_disables_cache_reuse(fitted):
    """Conservative by design: refuse the cache rather than assume the step is harmless."""
    labels, reason = validate_cached_assignment(
        fitted["path"], fitted["seqs"], fitted["scaler"], fitted["kmeans"],
        fitted["names"], transforms={"mystery": _OpaqueTransform()})
    assert labels is None
    assert "no learned parameters" in reason and "disabled" in reason


def test_a_cache_written_with_an_unverifiable_transformation_is_never_reused(fitted, tmp_path):
    path = str(tmp_path / "opaque.csv")
    rec = write_assignment(path, sequences=fitted["seqs"], labels=fitted["labels"],
                           scaler=fitted["scaler"], kmeans=fitted["kmeans"],
                           feature_names=fitted["names"],
                           transforms={"mystery": _OpaqueTransform()})
    assert rec["transforms_verifiable"] is False

    # Even presented with the very same object, the stored provenance is untrustworthy.
    labels, reason = validate_cached_assignment(
        path, fitted["seqs"], fitted["scaler"], fitted["kmeans"], fitted["names"],
        transforms={"mystery": _OpaqueTransform()})
    assert labels is None
    assert "no learned parameters" in reason or "unverifiable" in reason


def test_fingerprint_transform_reports_verifiability():
    from sklearn.decomposition import PCA
    from src.core.cluster_assignment_cache import fingerprint_transform

    rng = np.random.default_rng(0)
    pca = PCA(n_components=2, random_state=0).fit(rng.normal(size=(40, 5)))
    digest, ok = fingerprint_transform(pca)
    assert ok is True and digest

    digest_none, ok_none = fingerprint_transform(None)
    assert ok_none is True and digest_none != digest

    _, ok_opaque = fingerprint_transform(_OpaqueTransform())
    assert ok_opaque is False
