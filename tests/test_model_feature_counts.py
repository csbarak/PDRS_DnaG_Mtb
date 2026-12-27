"""Guards on the model feature counts and on what the augmented model's gain may be credited to.

Four numbers get quoted loosely in writing about this project, so they are pinned here against
the artifacts of the real M. tuberculosis 500 nM run:

    381  features designed, as the catalog lists them (336 base + the 45-feature augmented block)
    330  features actually fitted by the baseline model
    372  features actually fitted by the shape-augmented model (330 + 45, less 3 correlated)
  0.724  validation R-squared -- of the BASELINE, not of the augmented model

Two traps this file exists to catch.

First, 0.724 belongs to the 330-feature baseline. The augmented model reaches 0.7304, so adding
45 features buys +0.0057. Quoting 0.724 as the augmented model's score, or the augmented model's
score as 0.724, both misreport the comparison that motivates the augmentation.

Second, the 45-feature block is 44 dinucleotide stacking summaries plus `center_has_GC_step`, a
binary sequence indicator. The whole +0.0057 therefore cannot be credited to geometric
descriptors, however the block is named.

Both R-squared values are computed on the 5,034-probe validation split, which was used for model
selection. The 5,033-probe reserved split is not read here and is not what these numbers measure.
"""
import csv
import os

import pandas as pd
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHAPE = os.path.join(REPO, "results", "primase_MT_500_train_data", "shape_augmented_model")
BASELINE_RANKING = os.path.join(
    REPO, "results", "primase_MT_500_train_data", "improved_cluster_training",
    "consensus_ranking_330.csv",
)
CATALOG = os.path.join(REPO, "docs", "feature_catalog.csv")

N_BASELINE, N_AUGMENTED, N_DESIGNED = 330, 372, 381
N_SHAPE_BLOCK, N_GEOMETRIC, N_SEQUENCE_INDICATOR = 45, 44, 1
N_VALIDATION = 5_034
DROPPED = {"Stacking_mean", "Slide_max", "avg_mw_per_base"}

needs_shape = pytest.mark.skipif(
    not os.path.exists(os.path.join(SHAPE, "predictions.csv")),
    reason="shape-augmented run artifacts are not present",
)


def _header(name):
    with open(os.path.join(SHAPE, name), encoding="utf-8") as fh:
        return next(csv.reader(fh))


@pytest.mark.skipif(not os.path.exists(CATALOG), reason="feature catalog is not present")
def test_catalog_separates_geometry_from_the_sequence_indicator():
    cat = pd.read_csv(CATALOG)
    assert int(cat["n_features"].sum()) == N_DESIGNED

    block = cat[cat["category"] == "Stacking"]
    assert int(block["n_features"].sum()) == N_SHAPE_BLOCK

    indicator = block[block["feature_block"] == "center_has_GC_step"]
    assert len(indicator) == 1
    assert int(indicator["n_features"].iloc[0]) == N_SEQUENCE_INDICATOR

    geometry = block[block["feature_block"] != "center_has_GC_step"]
    assert int(geometry["n_features"].sum()) == N_GEOMETRIC

    # The catalog must say in words that this one is not a geometric descriptor, so the
    # augmented model's gain is not read off as a geometry result.
    assert "SEQUENCE indicator" in indicator["description"].iloc[0]


@pytest.mark.skipif(not os.path.exists(BASELINE_RANKING), reason="baseline ranking is not present")
def test_baseline_fits_330_features():
    assert len(pd.read_csv(BASELINE_RANKING)) == N_BASELINE


@needs_shape
def test_augmented_matrix_is_372_and_carries_the_gc_indicator():
    train, val = _header("X_train_augmented.csv"), _header("X_val_augmented.csv")
    assert len(train) == N_AUGMENTED
    assert train == val, "train and validation feature matrices disagree"
    assert "center_has_GC_step" in train

    dropped = set(pd.read_csv(os.path.join(SHAPE, "removed_features.csv"))["removed_feature"])
    assert dropped == DROPPED

    # The precise decomposition, as the manuscripts and CV state it. The three dropped
    # features do NOT all come from the augmented block: two do, one is a baseline feature.
    # "330 + 45 - 3" reaches 372 but misattributes that third drop.
    baseline_names = set(pd.read_csv(BASELINE_RANKING)["Unnamed: 0"])
    added = [c for c in train if c not in baseline_names]
    surviving = [c for c in train if c in baseline_names]

    assert len(added) == 43, "the manuscripts say 43 retained descriptors were added"
    assert len(surviving) == 329, "the manuscripts say 329 of the 330 baseline features survive"
    assert len(added) + len(surviving) == N_AUGMENTED

    assert {"Slide_max", "Stacking_mean"}.isdisjoint(baseline_names), (
        "these two drops must come from the augmented block, not the baseline"
    )
    assert "avg_mw_per_base" in baseline_names, (
        "this drop must come from the baseline, which is why 329 survive and not 330"
    )
    assert "center_has_GC_step" in added, (
        "the GC indicator must be among the 43 added, so the 43 are 42 stacking + 1 indicator"
    )


@needs_shape
def test_0_724_is_the_baseline_and_the_gain_is_small():
    from sklearn.metrics import r2_score

    p = pd.read_csv(os.path.join(SHAPE, "predictions.csv"))
    assert len(p) == N_VALIDATION, (
        "these predictions should cover the 5,034-probe validation split; a different row "
        "count means the reserved split or another dataset was scored"
    )

    baseline = r2_score(p["y_true"], p["y_pred_baseline"])
    augmented = r2_score(p["y_true"], p["y_pred_augmented"])

    assert baseline == pytest.approx(0.7247, abs=5e-4), (
        "the reported ~0.724 is the 330-feature BASELINE validation R-squared"
    )
    assert augmented == pytest.approx(0.7304, abs=5e-4)
    assert augmented > baseline
    # Small, and shared between 44 geometric summaries and one sequence indicator.
    assert augmented - baseline == pytest.approx(0.0057, abs=5e-4)
    assert augmented - baseline < 0.01, (
        "a gain this size does not support describing the augmentation as a large improvement"
    )


# --------------------------------------------------------------------------------------
# The four validation R-squared values are DIFFERENT refits, not rounding variants.
# --------------------------------------------------------------------------------------

VAL_SANITY = os.path.join(REPO, "results", "primase_MT_500_train_data", "final_test",
                          "val_sanity_summary.csv")
SHAPE_SUMMARY = os.path.join(SHAPE, "summary.csv")
SELECTION = os.path.join(REPO, "results", "primase_MT_500_train_data",
                         "improved_cluster_training", "feature_selection_comparison.csv")


@pytest.mark.skipif(not os.path.exists(SHAPE_SUMMARY), reason="shape summary absent")
def test_shape_summary_states_the_feature_arithmetic_itself():
    """The pipeline's own output records 330 / 45 / 43 / 372, independent of my arithmetic."""
    d = pd.read_csv(SHAPE_SUMMARY).iloc[0]
    assert int(d["baseline_features"]) == N_BASELINE
    assert int(d["shape_features_computed"]) == N_SHAPE_BLOCK
    assert int(d["shape_features_kept"]) == 43
    assert int(d["total_augmented_features"]) == N_AUGMENTED
    assert float(d["baseline_val_r2"]) == pytest.approx(0.7247, abs=5e-4)
    assert float(d["augmented_val_r2"]) == pytest.approx(0.7304, abs=5e-4)
    assert float(d["delta_r2"]) == pytest.approx(0.0057, abs=5e-4)


@pytest.mark.skipif(not os.path.exists(VAL_SANITY), reason="val sanity summary absent")
def test_0_7240_is_a_270_feature_refit_not_a_rounding_of_0_7247():
    """The clearest evidence that these are separate calculations: different feature counts."""
    d = pd.read_csv(VAL_SANITY).iloc[0]
    assert float(d["val_r2"]) == pytest.approx(0.7240, abs=5e-5)
    assert int(d["n_features"]) == 270, (
        "0.7240 comes from a 270-feature fit with the locked hyperparameters; if this count "
        "changes, the mapping in docs/REPRODUCIBILITY.md needs updating with it"
    )
    assert int(d["n_train"]) == 15_102 and int(d["n_val"]) == N_VALIDATION
    assert float(d["cv_r2"]) == pytest.approx(0.7103, abs=5e-4)


@pytest.mark.skipif(
    not (os.path.exists(VAL_SANITY) and os.path.exists(SHAPE_SUMMARY)),
    reason="both summaries needed",
)
def test_the_two_baseline_figures_are_genuinely_different_fits():
    sanity = pd.read_csv(VAL_SANITY).iloc[0]
    shape = pd.read_csv(SHAPE_SUMMARY).iloc[0]
    assert int(sanity["n_features"]) != int(shape["baseline_features"]), (
        "0.7240 and 0.7247 would now be the same feature set, so the claim that they are "
        "separate refits no longer holds"
    )
    assert float(sanity["val_r2"]) != float(shape["baseline_val_r2"])


@pytest.mark.skipif(not os.path.exists(SELECTION), reason="selection comparison absent")
def test_the_global_model_reaches_0_723_at_330_features():
    d = pd.read_csv(SELECTION)
    row = d[(d["model"] == "XGB_Global") & (d["features"] == "all_330")]
    assert len(row) == 1
    assert float(row["val_r2"].iloc[0]) == pytest.approx(0.7230, abs=5e-4)
    assert int(row["n_features"].iloc[0]) == N_BASELINE
