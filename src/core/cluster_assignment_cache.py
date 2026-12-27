"""Content- and provenance-validated caching of cluster assignments.

A cached assignment is only reusable when it was produced by the *same* fitted objects from
the *same* sequences. A modification time cannot establish either: a file can be newer than
the model and still have come from a different fit, and a correct file can be older than an
unrelated touch.

So each saved assignment carries a provenance sidecar recording a fingerprint of

  * the fitted k-means (cluster centres, k, feature count),
  * the fitted scaler (its learned parameters, not just its type),
  * any further fitted transformation in the pipeline, such as a PCA, by its learned
    parameters,
  * the feature ordering, which is load-bearing because scaling is per-column,
  * the set of sequences assigned, and
  * the assignment itself: the sequence-to-cluster mapping, so editing or replacing the
    labels without rewriting the provenance is rejected.

A transformation whose learned parameters cannot be read is not assumed harmless: the
provenance records that it was unverifiable, and cache reuse is then refused outright rather
than resting on an unchecked assumption.

On load the fingerprint is recomputed and compared. Anything that does not match is rejected
with a reason rather than silently reused.

Labels are then joined to the caller's sequences **by sequence identifier**, never by row
order, and the join must be unique and complete. Position is not identity: two files can
describe the same probes in different orders, and reading one positionally against the other
mixes the labels up without any error.
"""
from __future__ import annotations

import hashlib
import json
import os

import numpy as np
import pandas as pd

PROVENANCE_SUFFIX = ".provenance.json"
SCHEMA_VERSION = 2


def _digest(*parts):
    h = hashlib.sha256()
    for p in parts:
        if isinstance(p, np.ndarray):
            h.update(np.ascontiguousarray(p, dtype=np.float64).tobytes())
        elif isinstance(p, (list, tuple)):
            h.update("\x00".join(map(str, p)).encode("utf-8"))
        else:
            h.update(str(p).encode("utf-8"))
        h.update(b"\x1e")
    return h.hexdigest()


def assignment_digest(sequences, labels):
    """Digest of the sequence-to-cluster mapping itself.

    Taken over the pairs sorted by sequence, so it is independent of row order: a reordered
    file still matches, while an edited label does not. This is what makes a hand-modified or
    swapped-in labels file fail validation instead of being trusted.
    """
    sequences = [str(x) for x in sequences]
    labels = np.asarray(labels)
    if len(sequences) != len(labels):
        raise ValueError("sequences and labels differ in length: %d vs %d"
                         % (len(sequences), len(labels)))
    pairs = sorted("%s=%s" % (s, l) for s, l in zip(sequences, labels))
    return _digest(pairs)


# Learned attributes by which a fitted transformation is identified. A transformation that
# exposes none of these cannot be verified, and the cache is then not reused.
_FITTED_ATTRS = (
    "components_", "explained_variance_", "explained_variance_ratio_", "singular_values_",
    "mean_", "var_", "scale_", "min_", "data_min_", "data_max_", "n_components_",
)


def fingerprint_transform(transform):
    """Identify one fitted transformation by what it learned.

    Returns (digest, verifiable). `verifiable` is False when the object exposes no learned
    attribute, meaning its provenance cannot be established.
    """
    if transform is None:
        return _digest("none"), True
    parts = [type(transform).__name__]
    found = False
    for attr in _FITTED_ATTRS:
        v = getattr(transform, attr, None)
        if v is None:
            continue
        found = True
        parts.append(attr)
        parts.append(np.asarray(v, dtype=np.float64) if np.ndim(v) else str(v))
    return _digest(*parts), found


def fingerprint_clustering(scaler, kmeans, feature_names, transforms=None):
    """Identify the fitted objects by what they learned, not by when they were written.

    `transforms` holds any further fitted step between scaling and k-means, such as a PCA,
    as a mapping of name to object. Each is fingerprinted by its learned parameters. If one
    exposes none, `transforms_verifiable` comes back False and the cache is not reused.
    """
    if kmeans is None or not hasattr(kmeans, "cluster_centers_"):
        raise ValueError("a fitted k-means with cluster_centers_ is required")
    if feature_names is None or len(feature_names) == 0:
        raise ValueError("the feature ordering is required: scaling is per-column, so a "
                         "cached assignment is meaningless without the order it used")

    scaler_parts = ["none"]
    if scaler is not None:
        scaler_parts = [type(scaler).__name__]
        # The learned parameters, so a refit scaler does not pass as the original.
        for attr in ("data_min_", "data_max_", "scale_", "min_", "mean_", "var_"):
            v = getattr(scaler, attr, None)
            if v is not None:
                scaler_parts.append(attr)
                scaler_parts.append(np.asarray(v, dtype=np.float64))

    transform_digests, verifiable = {}, True
    for name, obj in sorted((transforms or {}).items()):
        d, ok = fingerprint_transform(obj)
        transform_digests[str(name)] = d
        verifiable = verifiable and ok

    return {
        "schema_version": SCHEMA_VERSION,
        "n_clusters": int(kmeans.n_clusters),
        "n_features": int(kmeans.cluster_centers_.shape[1]),
        "kmeans_digest": _digest(kmeans.cluster_centers_, kmeans.n_clusters),
        "scaler_digest": _digest(*scaler_parts),
        "feature_order_digest": _digest(list(feature_names)),
        "n_feature_names": int(len(feature_names)),
        "transforms_digest": _digest(*[f"{k}:{v}" for k, v in sorted(transform_digests.items())]),
        "transform_names": sorted(transform_digests),
        "transforms_verifiable": bool(verifiable),
    }


def fingerprint_sequences(sequences):
    """Identify the assigned population. Order-independent, so a reordered file still
    matches, while a different or incomplete set does not."""
    s = [str(x) for x in sequences]
    uniq = sorted(set(s))
    return {
        "n_sequences": len(s),
        "n_unique_sequences": len(uniq),
        "sequence_set_digest": _digest(uniq),
    }


def provenance_path(assignment_path):
    return assignment_path + PROVENANCE_SUFFIX


def write_assignment(assignment_path, sequences, labels, scaler, kmeans, feature_names,
                     scores=None, extra=None, transforms=None):
    """Write the assignment and its provenance sidecar together."""
    sequences = [str(x) for x in sequences]
    labels = np.asarray(labels)
    if len(sequences) != len(labels):
        raise ValueError("sequences and labels differ in length: %d vs %d"
                         % (len(sequences), len(labels)))

    frame = {"Sequence": sequences}
    if scores is not None:
        frame["Score"] = np.asarray(scores)
    frame["Cluster"] = labels
    pd.DataFrame(frame).to_csv(assignment_path, index=False)

    record = dict(fingerprint_clustering(scaler, kmeans, feature_names, transforms))
    record.update(fingerprint_sequences(sequences))
    record["assignment_digest"] = assignment_digest(sequences, labels)
    record["label_counts"] = {str(k): int(v) for k, v in
                              zip(*np.unique(labels, return_counts=True))}
    if extra:
        record.update(extra)
    with open(provenance_path(assignment_path), "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2, sort_keys=True)
    return record


def validate_cached_assignment(assignment_path, sequences, scaler, kmeans, feature_names,
                               transforms=None):
    """Decide whether a cached assignment may be reused.

    Returns (labels_aligned_to_sequences, None) when it may, else (None, reason).
    The labels come back in the caller's sequence order, joined by identifier.
    """
    if not os.path.exists(assignment_path):
        return None, "no cached assignment"
    p_path = provenance_path(assignment_path)
    if not os.path.exists(p_path):
        return None, ("no provenance sidecar (%s); a cache without recorded provenance cannot "
                      "be shown to come from the current clustering"
                      % os.path.basename(p_path))

    try:
        with open(p_path, encoding="utf-8") as f:
            stored = json.load(f)
    except Exception as exc:
        return None, "unreadable provenance sidecar (%s)" % exc

    if stored.get("schema_version") != SCHEMA_VERSION:
        return None, ("provenance schema %r, expected %d"
                      % (stored.get("schema_version"), SCHEMA_VERSION))

    try:
        current = fingerprint_clustering(scaler, kmeans, feature_names, transforms)
    except ValueError as exc:
        return None, "cannot fingerprint the current clustering (%s)" % exc

    # A transformation whose learned parameters cannot be read is not assumed harmless:
    # refuse reuse rather than rest on an unchecked assumption.
    if not current.get("transforms_verifiable", True):
        return None, ("a fitted transformation (%s) exposes no learned parameters, so its "
                      "provenance cannot be established; cache reuse is disabled for it"
                      % ", ".join(current.get("transform_names") or ["unnamed"]))
    if not stored.get("transforms_verifiable", True):
        return None, "the cached assignment was written with an unverifiable transformation"

    for key, label in (("kmeans_digest", "the fitted k-means differs"),
                       ("scaler_digest", "the fitted scaler differs"),
                       ("transforms_digest", "a fitted transformation differs"),
                       ("feature_order_digest", "the feature ordering differs"),
                       ("n_clusters", "k differs"),
                       ("n_features", "the feature count differs")):
        if stored.get(key) != current[key]:
            return None, "%s (%s)" % (label, key)

    seq_fp = fingerprint_sequences(sequences)
    if stored.get("sequence_set_digest") != seq_fp["sequence_set_digest"]:
        return None, ("the cached assignment covers a different set of sequences "
                      "(%s cached vs %s now)"
                      % (stored.get("n_unique_sequences"), seq_fp["n_unique_sequences"]))

    try:
        labels = align_labels_by_sequence(assignment_path, sequences)
    except ValueError as exc:
        return None, str(exc)

    # The labels themselves must be the ones the provenance was written for. Order-independent,
    # so a reordered file still passes, while an edited or swapped-in label file does not.
    if "assignment_digest" not in stored:
        return None, "the provenance records no assignment digest"
    if assignment_digest(sequences, labels) != stored["assignment_digest"]:
        return None, ("the cached labels do not match the assignment the provenance was "
                      "written for: the file was modified or replaced without rewriting its "
                      "provenance")
    return labels, None


def align_labels_by_sequence(assignment_path, sequences):
    """Join cached labels to `sequences` by identifier. Raises on anything ambiguous.

    This is the step that makes row order irrelevant. It fails loudly rather than returning
    a plausible-looking but misaligned vector.
    """
    df = pd.read_csv(assignment_path)
    for col in ("Sequence", "Cluster"):
        if col not in df.columns:
            raise ValueError("cached assignment has no `%s` column" % col)
    if df["Sequence"].isna().any():
        raise ValueError("cached assignment has %d missing sequence identifiers"
                         % int(df["Sequence"].isna().sum()))

    dup = df["Sequence"].duplicated(keep=False)
    if dup.any():
        examples = df.loc[dup, "Sequence"].head(3).tolist()
        raise ValueError(
            "cached assignment has %d ambiguous (duplicated) sequence identifiers, e.g. %s; "
            "a join on them could not be resolved" % (int(dup.sum()), examples))

    wanted = [str(x) for x in sequences]
    lookup = dict(zip(df["Sequence"].astype(str), df["Cluster"]))
    missing = [s for s in wanted if s not in lookup]
    if missing:
        raise ValueError(
            "cached assignment does not cover %d of the %d requested sequences, e.g. %s"
            % (len(missing), len(wanted), missing[:3]))

    extra = len(lookup) - len(set(wanted))
    if extra > 0:
        raise ValueError(
            "cached assignment covers %d sequences not requested; it describes a different "
            "population" % extra)

    return np.asarray([lookup[s] for s in wanted])
