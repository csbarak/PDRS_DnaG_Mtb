"""Guards on the retrospective 59-oligonucleotide comparison.

Two claims about this panel were withdrawn because they could not be reproduced from the
archived data and the documented procedure:

  * an activity p of 0.001, which was additionally attributed to primer synthesis activity
    when the reproducible comparison is of PBM binding, and
  * activity classes of 78.5 / 5 / 16.5 per cent, which depended on an activity threshold
    that is not documented anywhere in the project.

Neither is restored here, and no alternative test is offered to recover significance. What is
reproducible is the binding comparison, and that is what the method reports.
"""
import os

import numpy as np
import pandas as pd
import pytest

from src.core.workflows.validation_workflows import ValidationWorkflowsMixin

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OLIGOS = os.path.join(REPO, "data", "experimental_59_oligos.csv")

needs_oligos = pytest.mark.skipif(
    not os.path.exists(OLIGOS), reason="the 59-oligonucleotide table is not present"
)


class _Runner(ValidationWorkflowsMixin):
    """The mixin's retrospective method needs no pipeline state."""


@pytest.fixture
def stats(tmp_path):
    df = pd.read_csv(OLIGOS)
    return _Runner()._retrospective_gc_step_comparison(df, str(tmp_path), verbose=False)


@needs_oligos
def test_definitions_are_the_strict_ones():
    assert set(ValidationWorkflowsMixin.GC_STEP_STRICT_8) == {
        "GCA", "GCC", "GCG", "GCT", "AGC", "CGC", "GGC", "TGC"
    }
    assert len(ValidationWorkflowsMixin.GC_STEP_LEGACY_5) == 5
    assert set(ValidationWorkflowsMixin.GC_STEP_LEGACY_5) < set(
        ValidationWorkflowsMixin.GC_STEP_STRICT_8
    ), "the superseded set should be a subset of the strict one"
    assert ValidationWorkflowsMixin.OLIGO_CENTRE_WINDOW == (14, 22)


@needs_oligos
def test_reproduces_the_reported_binding_comparison(stats):
    assert stats is not None
    assert stats["n_with_gc_step"] == 28
    assert stats["n_without_gc_step"] == 31
    assert round(stats["median_binding_with"]) == 22392
    assert round(stats["median_binding_without"]) == 15736
    assert round(stats["mwu_p_two_sided"], 4) == 0.0096
    assert round(stats["rank_biserial"], 3) == 0.394
    assert round(stats["spearman_rho_counts_vs_binding"], 3) == 0.344
    assert round(stats["spearman_p"], 4) == 0.0077


@needs_oligos
def test_the_comparison_is_of_binding_not_activity(stats):
    """The withdrawn claim conflated the two measurements; the output says which it used."""
    assert "binding" in stats["measurement"].lower()
    assert "not primer synthesis activity" in stats["measurement"].lower()


@needs_oligos
def test_withdrawn_activity_claims_are_not_reproducible():
    """If any of these ever reproduces, that is a finding to report, not a test to relax."""
    from scipy.stats import spearmanr

    d = pd.read_csv(OLIGOS)
    if "activity" not in d.columns:
        pytest.skip("no activity column")
    import re

    counts = np.array([
        sum(len(re.findall("(?=%s)" % m, s[14:22]))
            for m in ValidationWorkflowsMixin.GC_STEP_STRICT_8)
        for s in d["sequence"].astype(str)
    ])
    act = pd.to_numeric(d["activity"], errors="coerce")
    keep = act.notna()
    _, p = spearmanr(counts[keep.to_numpy()], act[keep].to_numpy(float))
    assert p > 0.01, (
        "the GC step against ACTIVITY now reaches p = %.4f. The archived p = 0.001 was "
        "withdrawn as unreproducible; a reproducible value would need writing up, not "
        "quietly reinstating." % p
    )


@needs_oligos
def test_output_file_is_written(tmp_path):
    df = pd.read_csv(OLIGOS)
    _Runner()._retrospective_gc_step_comparison(df, str(tmp_path), verbose=False)
    out = tmp_path / "retrospective_gc_step_59oligos.csv"
    assert out.exists()
    row = pd.read_csv(out).iloc[0]
    assert row["motif_set"] == "strict_8"
    assert row["centre_window"] == "14:22"


@needs_oligos
def test_legacy_motif_set_gives_a_different_answer(tmp_path):
    """Available for reproducing archived numbers, and demonstrably not the same analysis."""
    df = pd.read_csv(OLIGOS)
    strict = _Runner()._retrospective_gc_step_comparison(df, str(tmp_path), verbose=False)
    legacy = _Runner()._retrospective_gc_step_comparison(
        df, str(tmp_path), motifs=ValidationWorkflowsMixin.GC_STEP_LEGACY_5, verbose=False
    )
    assert legacy["motif_set"] == "custom"
    assert legacy["n_with_gc_step"] != strict["n_with_gc_step"]
