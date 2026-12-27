"""Guards on the PBM array counts, the quality-control survivors, and the frozen splits.

The counts the manuscripts report decompose the array exactly:

    180,880 spot records
  = 175,824 designed probe-feature spots
  +   1,806 control-sequence spots
  +   3,250 dark-corner and unassigned spots

and the designed spots carry six replicates of each of 29,184 unique probes. Quality-control
filtering leaves 25,169 probes, which the deterministic split divides 15,102 / 5,034 / 5,033.

The reserved split is never read here. Its size is derived by subtraction and its membership is
checked only negatively, by asserting it does not appear in train or validation.
"""
import os

import pandas as pd
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AGG = os.path.join(REPO, "data", "Primase_QC", "MT", "MT_500_aggregated_with_seq.csv")
SUMMARY = os.path.join(REPO, "data", "Primase_QC", "MT", "MT_500_processed_pipeline_summary.csv")
TRAIN = os.path.join(REPO, "data", "primase_MT_500_train_data.csv")
VAL = os.path.join(REPO, "data", "primase_MT_500_val_data.csv")

RAW_SPOTS = 180_880
DESIGNED_SPOTS = 175_824
CONTROL_SPOTS = 1_806
DARK_AND_UNASSIGNED = 3_250
UNIQUE_PROBES = 29_184
REPLICATES = 6
AFTER_QC = 25_169
N_TRAIN, N_VAL, N_TEST = 15_102, 5_034, 5_033

needs_qc = pytest.mark.skipif(
    not (os.path.exists(AGG) and os.path.exists(TRAIN) and os.path.exists(VAL)),
    reason="M. tuberculosis quality-control outputs are not present",
)


def test_the_array_decomposition_adds_up():
    """Arithmetic, not data: these four numbers must stay consistent with each other."""
    assert DESIGNED_SPOTS + CONTROL_SPOTS + DARK_AND_UNASSIGNED == RAW_SPOTS
    # 29,184 x 6 = 175,104, which is 720 fewer than the designed-spot count. The designed
    # spots therefore *include* six replicates rather than being exactly six per probe, and
    # the manuscripts say so. Pinned here so the looser wording is not tightened by mistake.
    assert UNIQUE_PROBES * REPLICATES == 175_104
    assert DESIGNED_SPOTS - UNIQUE_PROBES * REPLICATES == 720


@pytest.mark.skipif(not os.path.exists(SUMMARY), reason="pipeline summary is not present")
def test_pipeline_summary_reports_the_published_counts():
    rows = [l.split(",") for l in open(SUMMARY, encoding="utf-8").read().splitlines()]
    got = {r[0].strip(): r[1].strip() for r in rows if len(r) > 1 and r[1].strip().isdigit()}
    assert int(got["Raw Sequences"]) == RAW_SPOTS
    assert int(got["Aggregated Sequences"]) == UNIQUE_PROBES
    assert int(got["Filtered Sequences"]) == AFTER_QC


@needs_qc
def test_quality_control_survivors_and_replicate_depth():
    a = pd.read_csv(AGG)
    assert len(a) == AFTER_QC
    assert a["replicate_count"].min() == REPLICATES
    assert a["replicate_count"].max() == REPLICATES, (
        "replicate depth is no longer uniform at six; the aggregation changed"
    )
    assert a["ID"].is_unique


@needs_qc
def test_the_split_is_reproducible_from_the_rule_alone():
    """Stable sort by score descending, then index % 5: {0,1,2} train, {3} validation,
    {4} reserved. Reproducing it from the rule is what makes the split auditable."""
    a = pd.read_csv(AGG)
    s = a.sort_values("score", ascending=False, kind="stable").reset_index(drop=True)
    g = s.index % 5

    assert int((g < 3).sum()) == N_TRAIN
    assert int((g == 3).sum()) == N_VAL
    assert int((g == 4).sum()) == N_TEST
    assert N_TRAIN + N_VAL + N_TEST == AFTER_QC

    train_ids = set(pd.read_csv(TRAIN)["ID"])
    val_ids = set(pd.read_csv(VAL)["ID"])
    assert set(s.loc[g < 3, "ID"]) == train_ids
    assert set(s.loc[g == 3, "ID"]) == val_ids


@needs_qc
def test_the_reserved_split_stays_out_of_train_and_validation():
    """Checked without opening the reserved file: its members are identified by the rule."""
    a = pd.read_csv(AGG)
    s = a.sort_values("score", ascending=False, kind="stable").reset_index(drop=True)
    reserved = set(s.loc[(s.index % 5) == 4, "ID"])

    train_ids = set(pd.read_csv(TRAIN)["ID"])
    val_ids = set(pd.read_csv(VAL)["ID"])
    assert not (reserved & train_ids), "reserved probes have leaked into training"
    assert not (reserved & val_ids), "reserved probes have leaked into validation"
    assert not (train_ids & val_ids), "training and validation overlap"
    assert len(reserved) == N_TEST
