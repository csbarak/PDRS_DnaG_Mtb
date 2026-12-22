"""The grouping rule of background_enrichment_test.

`gt_threshold` used to be accepted and then ignored: whatever a caller passed,
the function grouped by GT fraction against AG fraction. These tests pin the
default to that same relative rule, so every published number stays what it
was, and check that an absolute threshold now really does something.
"""

import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.analysis.EDAClass import ExploratoryDataAnalysis


def make_eda(tmp_path):
    """A small set whose flanks span the whole GT-fraction range."""
    rows = []
    # flank of four letters: GT fraction 0, 0.25, 0.5, 0.75 and 1.
    flanks = ["AAAA", "GAAA", "GTAA", "GTGA", "GTGT"]
    for i, flank in enumerate(flanks):
        for rep in range(6):
            rows.append({
                "ID": f"GCA_{flank}_{i}_{rep}",
                "Sequence": "A" * 30,
                "score": 0.1 * i + 0.01 * rep,
            })
    df = pd.DataFrame(rows)
    os.environ["PRIMASE_RESULTS_BASE"] = str(tmp_path)
    return ExploratoryDataAnalysis(df, threshold=0.5, target_column="score")


def read_summary(tmp_path):
    path = os.path.join(str(tmp_path), "eda", "gt_enrichment", "summary_GT_vs_AG.csv")
    assert os.path.exists(path), f"the summary was not written to {path}"
    return pd.read_csv(path).iloc[0]


def test_the_default_is_the_relative_rule_and_covers_every_row(tmp_path):
    eda = make_eda(tmp_path)
    eda.background_enrichment_test(id_column="ID")
    row = read_summary(tmp_path)
    assert "relative" in row["grouping_rule"]
    # Every sequence falls in one group or the other, so the two counts add up.
    assert row["N_GT_rich"] + row["N_AG_rich"] == 30


def test_an_absolute_threshold_leaves_the_middle_out(tmp_path):
    eda = make_eda(tmp_path)
    eda.background_enrichment_test(id_column="ID", gt_threshold=0.75)
    row = read_summary(tmp_path)
    assert "absolute" in row["grouping_rule"]
    assert "0.75" in row["grouping_rule"]
    # GT fraction 0.5 is neither at or above 0.75 nor at or below 0.25.
    assert row["N_GT_rich"] + row["N_AG_rich"] < 30


def test_the_two_rules_give_different_groups(tmp_path):
    eda = make_eda(tmp_path)
    eda.background_enrichment_test(id_column="ID")
    relative = int(read_summary(tmp_path)["N_GT_rich"])
    # AG counts G as well, so one flank can be rich by both measures. Asking
    # for a pure GT flank is the one demand the relative rule cannot match by
    # accident: at 0.75 both rules happen to return the same count here.
    eda.background_enrichment_test(id_column="ID", gt_threshold=1.0)
    absolute = int(read_summary(tmp_path)["N_GT_rich"])
    assert relative != absolute, (
        "if these match, the threshold is being ignored again")


def test_median_is_accepted_and_recorded(tmp_path):
    eda = make_eda(tmp_path)
    eda.background_enrichment_test(id_column="ID", gt_threshold="median")
    assert "absolute" in read_summary(tmp_path)["grouping_rule"]


def test_an_empty_group_says_which_rule_emptied_it(tmp_path):
    eda = make_eda(tmp_path)
    with pytest.raises(ValueError) as err:
        # Nothing reaches a GT fraction of 2.
        eda.background_enrichment_test(id_column="ID", gt_threshold=2.0)
    assert "absolute" in str(err.value)
    assert "GT-rich" in str(err.value)
