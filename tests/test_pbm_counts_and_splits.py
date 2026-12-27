"""Guards on the PBM array counts, the quality-control survivors, and the frozen splits.

The array decomposes exactly, as verified against the raw GenePix record
(data/MT_gpr_files/..._488_500_50_results_1-4- Mt.gpr, 180,880 data rows):

    180,880 spot records
  = 175,104 designed library spots  (29,184 unique probes x 6 replicates)
  +     720 ERCC spike-in control spots (12 probes x 60 replicates)
  +   1,806 named control spots     (600 NegativeControl + 600 E1A_r60_* + 606 other)
  +   2,328 DarkCorner spots
  +     922 NA / unassigned spots

The 720 used to be an unexplained residual. It is resolved: the GPR's `Name` field is EMPTY
for 175,824 spots, and 720 of those are twelve ERCC spike-in controls replicated sixty times
each (ERCC-00012_90, ERCC-00028_121, ERCC-00043_129, ERCC-00053_71, ERCC-00062_278,
ERCC-00075_180, ERCC-00077_121, ERCC-00097_63, ERCC-00104_60, ERCC-00144_60, ERCC-00160_243,
ERCC-00171_229). They are manufacturer controls that happen to carry no Name, so counting
"designed" as "Name is empty" over-counts the library by exactly 720. The designed library
proper is 175,104 spots, which is 29,184 x 6 exactly.

The two figures therefore describe different populations, and both are individually correct:
175,824 is the empty-Name spot count, 175,104 is the designed library. Quality-control
filtering leaves 25,169 probes, which the deterministic split divides 15,102 / 5,034 / 5,033.

The reserved split is never read here. Its size is derived by subtraction and its membership is
checked only negatively, by asserting it does not appear in train or validation.
"""
import io
import os

import pandas as pd
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AGG = os.path.join(REPO, "data", "Primase_QC", "MT", "MT_500_aggregated_with_seq.csv")
SUMMARY = os.path.join(REPO, "data", "Primase_QC", "MT", "MT_500_processed_pipeline_summary.csv")
TRAIN = os.path.join(REPO, "data", "primase_MT_500_train_data.csv")
VAL = os.path.join(REPO, "data", "primase_MT_500_val_data.csv")

RAW_SPOTS = 180_880
DESIGNED_SPOTS = 175_824          # spots whose GPR `Name` is empty
DESIGNED_LIBRARY = 175_104        # of those, the actual library: 29,184 x 6
ERCC_SPIKE_IN_SPOTS = 720         # of those, 12 ERCC controls x 60 replicates
N_ERCC_PROBES, ERCC_REPLICATES = 12, 60
CONTROL_SPOTS = 1_806
DARK_CORNER, UNASSIGNED = 2_328, 922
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
    """Arithmetic, not data: the categories must stay consistent with each other."""
    assert DESIGNED_SPOTS + CONTROL_SPOTS + DARK_AND_UNASSIGNED == RAW_SPOTS
    assert DARK_CORNER + UNASSIGNED == DARK_AND_UNASSIGNED

    # The 720 is no longer a residual: it is 12 ERCC spike-ins at 60 replicates each, and
    # the library proper is exactly 29,184 x 6.
    assert N_ERCC_PROBES * ERCC_REPLICATES == ERCC_SPIKE_IN_SPOTS
    assert UNIQUE_PROBES * REPLICATES == DESIGNED_LIBRARY
    assert DESIGNED_LIBRARY + ERCC_SPIKE_IN_SPOTS == DESIGNED_SPOTS
    # Fully additive from the library up, with no unexplained remainder.
    assert (DESIGNED_LIBRARY + ERCC_SPIKE_IN_SPOTS + CONTROL_SPOTS
            + DARK_CORNER + UNASSIGNED) == RAW_SPOTS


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


# --------------------------------------------------------------------------------------
# Behavioral check against the raw GenePix record. The .gpr files are gitignored and large,
# so this skips wherever they are not available; it is the test that actually establishes
# the decomposition rather than restating it.
# --------------------------------------------------------------------------------------

GPR = os.path.join(
    REPO, "data", "MT_gpr_files",
    "20250820_Mt_Sa_Ft_Ba_5uMprotein_488_500_50_results_1-4- Mt.gpr",
)


def _gpr_name_counts():
    from collections import Counter

    raw = io.open(GPR, encoding="latin-1").read().splitlines()
    hdr = next(i for i, l in enumerate(raw) if l.startswith('"Block"'))
    cols = [c.strip('"') for c in raw[hdr].split("\t")]
    i_name, i_id = cols.index("Name"), cols.index("ID")

    names, designed_ids = Counter(), Counter()
    for line in raw[hdr + 1:]:
        p = line.split("\t")
        if len(p) <= max(i_name, i_id):
            continue
        nm = p[i_name].strip('"')
        names[nm] += 1
        if nm == "":
            designed_ids[p[i_id].strip('"')] += 1
    return names, designed_ids


@pytest.mark.skipif(not os.path.exists(GPR), reason="raw GPR record is not available")
def test_raw_gpr_reproduces_every_category():
    names, designed_ids = _gpr_name_counts()

    assert sum(names.values()) == RAW_SPOTS
    assert names[""] == DESIGNED_SPOTS
    assert names["DarkCorner"] == DARK_CORNER
    assert names["NA"] == UNASSIGNED

    named_controls = sum(v for k, v in names.items() if k not in ("", "DarkCorner", "NA"))
    assert named_controls == CONTROL_SPOTS
    assert names["NegativeControl"] == 600


@pytest.mark.skipif(not os.path.exists(GPR), reason="raw GPR record is not available")
def test_raw_gpr_explains_the_720_as_ercc_spike_ins():
    """The 720 is twelve ERCC controls at sixty replicates, not extra library probes."""
    _, designed_ids = _gpr_name_counts()

    sixty_fold = sorted(k for k, v in designed_ids.items() if v == ERCC_REPLICATES)
    assert len(sixty_fold) == N_ERCC_PROBES
    assert all(k.startswith("ERCC-") for k in sixty_fold), (
        "the 60-fold replicated probes inside the designed region are no longer the ERCC "
        "spike-ins: %s" % sixty_fold
    )
    assert sum(designed_ids[k] for k in sixty_fold) == ERCC_SPIKE_IN_SPOTS

    singletons = sum(v for v in designed_ids.values() if v == 1)
    assert singletons == DESIGNED_LIBRARY
    assert singletons + ERCC_SPIKE_IN_SPOTS == DESIGNED_SPOTS
