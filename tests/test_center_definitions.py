"""Guards on what counts as a GC step at the centre, and on the numbers each definition gives.

Three definitions of "a GC-containing centre" appear in the project's history, and they do not
give the same answer. Keeping all three measured here is what stops one being quoted under
another's name:

  strict   centre contains 5'-GC-3'                       8 trinucleotides   +11.3% vs neither
  pooled   centre contains GC *or* CG                    14 trinucleotides    +6.4% vs neither
  control  centre contains CG and not GC                  6 trinucleotides    +0.3%, not significant

The pooled figure is smaller than the strict one for a reason worth stating: CG-only centres
behave like centres with neither step, so pooling them in dilutes the effect. The strict
comparison is the headline; the pooled one is historical and must be labelled as such.

The centre is ``Sequence[15:18]`` zero-based, which is biological positions 16 to 18.
"""
import os

import numpy as np
import pandas as pd
import pytest
from scipy.stats import mannwhitneyu

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN = os.path.join(REPO, "data", "primase_MT_500_train_data.csv")

CENTER_START, CENTER_END = 15, 18

needs_train = pytest.mark.skipif(
    not os.path.exists(TRAIN), reason="M. tuberculosis training split is not present"
)


def _groups():
    d = pd.read_csv(TRAIN)
    s = d["Sequence"].astype(str).values
    y = d["score"].astype(float).values
    ctr = np.array([x[CENTER_START:CENTER_END] for x in s])
    gc = np.char.find(ctr, "GC") >= 0
    cg_only = (np.char.find(ctr, "CG") >= 0) & ~gc
    neither = ~gc & ~cg_only
    return ctr, y, gc, cg_only, neither


def _pct(a, b):
    return 100.0 * (a.mean() - b.mean()) / b.mean()


@needs_train
def test_the_three_groups_partition_the_centres():
    ctr, y, gc, cg_only, neither = _groups()
    assert gc.sum() + cg_only.sum() + neither.sum() == len(y)
    assert len(set(ctr[gc])) == 8, "the strict GC step is 8 trinucleotides"
    assert len(set(ctr[cg_only])) == 6, "CG-only is 6 trinucleotides"
    assert len(set(ctr[neither])) == 50
    # CGC and GCG contain GC and belong to the strict group, not the control
    assert "CGC" in set(ctr[gc]) and "GCG" in set(ctr[gc])
    assert "CGC" not in set(ctr[cg_only])


@needs_train
def test_strict_gc_step_headline_statistic():
    _, y, gc, _, neither = _groups()
    a, b = y[gc], y[neither]
    _, p = mannwhitneyu(a, b, alternative="two-sided")
    sd = np.sqrt(
        ((len(a) - 1) * a.std(ddof=1) ** 2 + (len(b) - 1) * b.std(ddof=1) ** 2)
        / (len(a) + len(b) - 2)
    )
    d = (a.mean() - b.mean()) / sd
    assert round(_pct(a, b), 1) == 11.3, "strict GC vs neither changed: %+.2f%%" % _pct(a, b)
    assert p < 1e-20 and round(p * 1e24, 1) == 5.2, "p changed: %.3e" % p
    assert round(d, 2) == 0.26, "Cohen's d changed: %.3f" % d


@needs_train
def test_cg_only_is_the_internal_control_and_stays_null():
    """If this ever becomes significant, the two-signal argument needs revisiting, not patching."""
    _, y, _, cg_only, neither = _groups()
    _, p = mannwhitneyu(y[cg_only], y[neither], alternative="two-sided")
    assert p > 0.05, "the CG-only control is no longer null: p = %.4f" % p
    assert abs(_pct(y[cg_only], y[neither])) < 2.0


@needs_train
def test_pooled_definition_gives_a_different_number_and_is_not_the_headline():
    """+6.4% is the pooled GC-or-CG figure. It must never be quoted as the GC-step effect."""
    _, y, gc, cg_only, neither = _groups()
    pooled = gc | cg_only
    pct_pooled = _pct(y[pooled], y[neither])
    pct_strict = _pct(y[gc], y[neither])
    assert round(pct_pooled, 1) == 6.4, "pooled figure changed: %+.2f%%" % pct_pooled
    assert round(pct_strict, 1) == 11.3
    assert pct_pooled < pct_strict, (
        "pooling the null CG-only centres into the GC group should dilute the effect"
    )


@needs_train
def test_centre_indexing_convention_is_stable():
    """Zero-based 15:18 is biological positions 16 to 18 on a 15 + 3 + 12 probe."""
    d = pd.read_csv(TRAIN)
    s = d["Sequence"].astype(str)
    assert (s.str.len() == 30).all(), "probes are 30 nucleotides"
    assert CENTER_START == 15 and CENTER_END == 18
    # 15 nucleotides on the 5' side, 3 in the centre, 12 on the 3' side
    assert CENTER_START + 3 + 12 == 30
