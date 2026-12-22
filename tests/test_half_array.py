"""
The half-array check: the T7 array keeps its upper half only.

The point of the check is to put a number on what that costs. Two things are
worth distinguishing and the tests keep them apart: whether the halves hold the
same probes (they do not, so dropping one drops those probes), and whether the
half that is kept is a balanced sample of the designed library (it is).
"""
import os

import pandas as pd
import pytest

from src.pipeline.db_export import write_gpr
from src.preprocessing.Pbm_preprocessing_pipeline import half_array_comparison, load_gpr_file

MT_GPR = ("data/MT_gpr_files/"
          "20250820_Mt_Sa_Ft_Ba_5uMprotein_488_500_50_results_1-4- Mt.gpr")
T7_GPR = ("data/T7_gpr_files/"
          "20250821_T7_Ms_Ec_Yp_5uMprotein_488_700_70_results_1-4.gpr")
BASES = "ACGT"


def synthetic(path, rows=20, lower_half_factor=1.0, lower_half_triplets=None):
    """An array with distinct probes in each half, as the real ones have."""
    records = []
    triplets = [a + b + c for a in BASES for b in BASES for c in BASES]
    for row in range(1, rows + 1):
        lower = row > rows / 2
        pool = lower_half_triplets if (lower and lower_half_triplets) else triplets
        for column in range(1, len(pool) + 1):
            signal = 1000 * (lower_half_factor if lower else 1.0)
            records.append({"Block": 1, "Column": column, "Row": row,
                            "ID": f"{pool[column - 1]}_AC_{row}_Rep{(row % 6) + 1}",
                            "F488 Median": signal, "F488 Median - B488": signal - 100})
    write_gpr(pd.DataFrame(records), path, {"ExportedAt": "test"})
    return path


def test_the_halves_are_not_replicates_of_each_other(tmp_path):
    out = half_array_comparison(synthetic(os.path.join(tmp_path, "a.gpr")))
    assert out["shared_ids"] == 0
    assert out["halves_are_replicates"] is False, \
        "dropping a half drops those probes; it does not average them away"
    assert out["unique_ids_upper"] == out["unique_ids_lower"]


def test_a_balanced_library_is_reported_as_balanced(tmp_path):
    out = half_array_comparison(synthetic(os.path.join(tmp_path, "a.gpr")))
    assert out["distinct_centre_triplets_upper"] == 64
    assert out["max_triplet_share_difference_points"] == pytest.approx(0, abs=0.01)
    assert out["halves_are_compositionally_balanced"] is True


def test_a_half_short_of_triplets_is_not_called_balanced(tmp_path):
    """The failure the check exists to catch: a library laid out in design order."""
    out = half_array_comparison(synthetic(os.path.join(tmp_path, "a.gpr"),
                                          lower_half_triplets=["AAA", "AAC", "AAG"]))
    assert out["distinct_centre_triplets_lower"] == 3
    assert out["halves_are_compositionally_balanced"] is False


def test_a_brighter_half_is_measured_not_judged(tmp_path):
    out = half_array_comparison(synthetic(os.path.join(tmp_path, "a.gpr"), lower_half_factor=2.0))
    assert out["median_ratio"] == pytest.approx(2.0)
    assert out["median_difference_percent"] == pytest.approx(100.0)


def test_equal_halves_report_no_difference(tmp_path):
    out = half_array_comparison(synthetic(os.path.join(tmp_path, "a.gpr")))
    assert out["median_difference_percent"] == pytest.approx(0.0)


@pytest.mark.skipif(not os.path.exists(T7_GPR) or not os.path.exists(MT_GPR),
                    reason="raw arrays are not in git")
def test_the_real_arrays_say_what_the_documentation_says():
    """MT's halves agree; T7's do not. Both are balanced. These are the paper's numbers."""
    mt = half_array_comparison(MT_GPR)
    t7 = half_array_comparison(T7_GPR)

    assert mt["median_difference_percent"] < 5, "MT's halves agree, so MT keeps the whole array"
    assert t7["median_difference_percent"] > 50, "T7's lower half is the anomaly that justifies the cut"
    assert t7["median_signal_lower"] > t7["median_signal_upper"], "the dropped half is the bright one"
    assert t7["saturated_percent_lower"] > t7["saturated_percent_upper"]

    for name, out in (("MT", mt), ("T7", t7)):
        assert out["rows"] == 340 and out["spots"] == 180880, name
        assert out["shared_ids"] < 100, f"{name}: the halves hold different probes"
        assert out["distinct_centre_triplets_upper"] == 64, name
        assert out["max_triplet_share_difference_points"] < 1.0, name
        assert out["halves_are_compositionally_balanced"] is True, name


@pytest.mark.skipif(not os.path.exists(T7_GPR), reason="raw array is not in git")
def test_the_loader_keeps_exactly_the_upper_half_of_the_t7_array():
    kept = load_gpr_file(T7_GPR, primase_name="T7")
    whole = load_gpr_file(T7_GPR)
    assert len(kept) == len(whole) / 2 == 90440
    assert kept["F488 Median"].median() == 9382.0, "the dimmer half, as documented"
