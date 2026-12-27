"""Verification of the cluster label-permutation diagnosis, in feature space.

The earlier diagnosis matched clusters by their mean binding score. That supports a
permutation but cannot establish identical membership, and it reasons from the very
quantity the downstream models predict, so it cannot establish causality either. This
module avoids binding scores entirely for the matching step.

What it checks, in order:

  1. Rebuild the recovered 336-feature representation: counts of every 2-mer, 3-mer and
     4-mer (16 + 64 + 256).
  2. Load the ARCHIVED scaler and k-means, which were fit on the training split, and apply
     them to the training sequences. If the archived training assignments do not come back,
     the archived model is not the one that produced them and nothing else here is meaningful.
  3. Apply the SAME fitted objects to the validation sequences. This is the only correct way
     to assign held-out data: transform with the fitted scaler, predict with the fitted
     k-means. No k-means is ever fit on validation.
  4. Compare those assignments with each archived validation assignment file, matching rows
     by `Sequence`, and report membership agreement, the adjusted Rand index and the full
     contingency table. ARI is invariant to label renaming, so a high ARI with low raw
     agreement is the signature of a permutation; a low ARI means genuinely different
     partitions.
  5. Match clusters between label sets by the Hungarian algorithm on the CONTINGENCY TABLE
     (membership overlap), and separately by Euclidean distance between centroids in the
     scaled feature space. Neither uses binding scores.

Nothing here retrains a predictive model or touches the reserved split.
"""
from __future__ import annotations

import itertools
import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# The archived pipeline builds k-mers with product('ATGC', ...), NOT 'ACGT'. The order sets
# the column order, MinMaxScaler is per-column, so getting it wrong silently misaligns every
# feature: reconstructing with 'ACGT' reproduced the archived training labels at ARI 0.69
# instead of 1.00. See EDAClass.extract_kmer_count_features.
BASES = ("A", "T", "G", "C")
KMER_SIZES = (2, 3, 4)


def kmer_feature_names(sizes=KMER_SIZES):
    """All k-mers of the given sizes, in the fixed order the archived scaler expects."""
    names = []
    for k in sizes:
        names += ["".join(p) for p in itertools.product(BASES, repeat=k)]
    return names


def kmer_count_matrix(sequences, sizes=KMER_SIZES):
    """Overlapping counts of every k-mer, one row per sequence, 336 columns for 2/3/4-mers."""
    names = kmer_feature_names(sizes)
    index = {name: j for j, name in enumerate(names)}
    out = np.zeros((len(sequences), len(names)), dtype=np.float64)
    for i, seq in enumerate(sequences):
        s = str(seq).upper()
        for k in sizes:
            for start in range(len(s) - k + 1):
                j = index.get(s[start:start + k])
                if j is not None:
                    out[i, j] += 1.0
    return pd.DataFrame(out, columns=names)


@dataclass
class LabelComparison:
    """How two labelings of the same sequences relate."""

    n_matched: int
    raw_agreement: float
    adjusted_rand: float
    contingency: pd.DataFrame
    best_mapping: dict
    agreement_under_mapping: float
    is_permutation: bool
    notes: list = field(default_factory=list)


def compare_labelings(labels_a, labels_b, n_clusters=None):
    """Compare two integer labelings of the SAME, already aligned sequences.

    `raw_agreement` is the fraction identical as written. `adjusted_rand` ignores label
    names and so measures the partition itself. `best_mapping` comes from the Hungarian
    algorithm on the contingency table: pure membership overlap, no binding scores.
    """
    from scipy.optimize import linear_sum_assignment
    from sklearn.metrics import adjusted_rand_score

    a = np.asarray(labels_a, dtype=int)
    b = np.asarray(labels_b, dtype=int)
    if a.shape != b.shape:
        raise ValueError("labelings cover different numbers of rows: %s vs %s" % (a.shape, b.shape))

    k = n_clusters or int(max(a.max(), b.max()) + 1)
    table = np.zeros((k, k), dtype=int)
    for x, y in zip(a, b):
        table[x, y] += 1

    rows, cols = linear_sum_assignment(-table)
    mapping = {int(r): int(c) for r, c in zip(rows, cols)}
    matched = int(sum(table[r, c] for r, c in zip(rows, cols)))

    raw = float((a == b).mean())
    under = matched / len(a)
    ari = float(adjusted_rand_score(a, b))

    notes = []
    if mapping != {i: i for i in range(k)}:
        notes.append("the best mapping is NOT the identity: %s" % mapping)
    if under - raw > 0.2:
        notes.append(
            "agreement rises from %.1f%% to %.1f%% once clusters are matched, which is the "
            "signature of renamed labels rather than a different partition" % (raw * 100, under * 100)
        )

    return LabelComparison(
        n_matched=len(a),
        raw_agreement=raw,
        adjusted_rand=ari,
        contingency=pd.DataFrame(
            table,
            index=[f"a{i}" for i in range(k)],
            columns=[f"b{j}" for j in range(k)],
        ),
        best_mapping=mapping,
        agreement_under_mapping=under,
        # A permutation means: same partition (high ARI), different names (low raw agreement
        # that the mapping repairs).
        is_permutation=bool(ari > 0.9 and under > 0.95),
        notes=notes,
    )


def centroid_distance_mapping(centroids_a, centroids_b):
    """Match clusters by Euclidean distance between centroids. Independent of membership
    and of binding scores, so it is a second opinion on the contingency mapping."""
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial.distance import cdist

    d = cdist(np.asarray(centroids_a), np.asarray(centroids_b))
    rows, cols = linear_sum_assignment(d)
    return (
        {int(r): int(c) for r, c in zip(rows, cols)},
        float(d[rows, cols].mean()),
        d,
    )


def load_archived_clustering(cluster_dir):
    """The archived scaler and k-means, with the encoding they were selected for."""
    import joblib

    method_path = os.path.join(cluster_dir, "encoding_method.pkl")
    method = joblib.load(method_path)
    scaler = joblib.load(os.path.join(cluster_dir, f"clustering_scaler_{method}.pkl"))
    kmeans = joblib.load(os.path.join(cluster_dir, f"kmeans_{method}_model.pkl"))
    return method, scaler, kmeans


def assign_with_archived_model(sequences, scaler, kmeans):
    """Transform with the FITTED scaler and predict with the FITTED k-means.

    This is the whole point: held-out sequences are assigned by the objects fit on training
    data, never by a fresh fit of their own.
    """
    x = kmer_count_matrix(sequences)
    if x.shape[1] != getattr(scaler, "n_features_in_", x.shape[1]):
        raise ValueError(
            "feature count %d does not match the archived scaler's %d; the recovered k-mer "
            "representation is not the one that was used"
            % (x.shape[1], scaler.n_features_in_)
        )
    return kmeans.predict(scaler.transform(x.values)), x


# ======================================================================================
# Causality check: do the cluster-specific models recover their performance once the
# validation labels are assigned correctly? Everything but the labels is held fixed.
# ======================================================================================


def _locked_params(params_row):
    """The archived per-cluster Optuna parameters, as stored."""
    keys = ("n_estimators", "max_depth", "min_child_weight")
    p = {k: int(params_row[k]) for k in keys}
    for k in ("learning_rate", "gamma", "reg_alpha", "reg_lambda", "subsample",
              "colsample_bytree"):
        p[k] = float(params_row[k])
    p["random_state"] = 42
    return p


def evaluate_cluster_specific_models(X_train, y_train, labels_train,
                                     X_val, y_val, labels_val,
                                     params_table, n_clusters=8, verbose=True):
    """Fit one model per training cluster, predict each validation probe with the model
    of ITS cluster, and score all validation probes together.

    The only thing that varies between calls is `labels_val`. Hyperparameters come from the
    archived table and are not tuned here: the question is whether correct labels recover the
    reported performance, not how high the number can be pushed.
    """
    from sklearn.metrics import r2_score
    from xgboost import XGBRegressor

    preds = np.full(len(y_val), np.nan)
    per_cluster = []

    for c in range(n_clusters):
        tr = labels_train == c
        va = labels_val == c
        if tr.sum() < 20 or va.sum() == 0:
            per_cluster.append({"cluster": c, "n_train": int(tr.sum()),
                                "n_val": int(va.sum()), "val_r2": np.nan})
            continue
        row = params_table[params_table["cluster"] == c]
        model = XGBRegressor(**_locked_params(row.iloc[0]), verbosity=0)
        model.fit(X_train[tr], y_train[tr])
        p = model.predict(X_val[va])
        preds[va] = p
        per_cluster.append({
            "cluster": c,
            "n_train": int(tr.sum()),
            "n_val": int(va.sum()),
            "val_r2": float(r2_score(y_val[va], p)) if va.sum() > 1 else np.nan,
        })
        if verbose:
            print("   cluster %d: n_train=%5d n_val=%4d  within-cluster val R2 = %7.4f"
                  % (c, tr.sum(), va.sum(), per_cluster[-1]["val_r2"]))

    covered = ~np.isnan(preds)
    overall = float(r2_score(y_val[covered], preds[covered]))
    return {
        "overall_val_r2": overall,
        "n_scored": int(covered.sum()),
        "per_cluster": pd.DataFrame(per_cluster),
        "predictions": preds,
    }
