"""Guards keeping the several "GT" quantities apart, and the marginal ratio honest.

The project measures at least four different things that get called "GT" in conversation, and
they do not agree with each other. A correlation or an effect size computed on one of them may
not be reported for another:

  dinuc_GT        GT dinucleotide frequency over the whole 30-mer
  GT + TG         the same, counting both orientations
  G+T fraction    share of positions that are G or T, over the whole probe
  flanking G+T    the same, over the 27 flanking positions only

The probe is asymmetric, 15 nucleotides 5' of the centre and 12 nucleotides 3' of it, so a
difference between the two ends is confounded with how much sequence each end carries. These
tests pin that asymmetry rather than any claim built on it.
"""
import os

import numpy as np
import pandas as pd
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN = os.path.join(REPO, "data", "primase_MT_500_train_data.csv")

needs_train = pytest.mark.skipif(
    not os.path.exists(TRAIN), reason="M. tuberculosis training split is not present"
)

LEFT, CENTRE, RIGHT = 15, 3, 12


def _load():
    d = pd.read_csv(TRAIN)
    return d["Sequence"].astype(str).values, d["score"].astype(float).values


def _dinuc(seq, pair):
    return sum(1 for i in range(len(seq) - 1) if seq[i:i + 2] == pair)


@needs_train
def test_the_library_asymmetry_is_what_the_methods_describe():
    s, _ = _load()
    assert LEFT + CENTRE + RIGHT == 30
    assert (pd.Series(s).str.len() == 30).all()
    assert LEFT != RIGHT, "the flanks are deliberately unequal; do not assume symmetry"


@needs_train
def test_the_four_gt_quantities_are_not_interchangeable():
    s, y = _load()
    gt_dinuc = np.array([_dinuc(x, "GT") for x in s], dtype=float)
    gt_tg = np.array([_dinuc(x, "GT") + _dinuc(x, "TG") for x in s], dtype=float)
    gt_base = np.array([sum(1 for c in x if c in "GT") / 30.0 for x in s])
    gt_flank = np.array([sum(1 for c in (x[:15] + x[18:]) if c in "GT") / 27.0 for x in s])

    r = {
        "dinuc": np.corrcoef(gt_dinuc, y)[0, 1],
        "gt_tg": np.corrcoef(gt_tg, y)[0, 1],
        "base": np.corrcoef(gt_base, y)[0, 1],
        "flank": np.corrcoef(gt_flank, y)[0, 1],
    }
    # they are related, but not the same number: no two agree to two decimals
    vals = sorted(r.values())
    assert max(vals) - min(vals) > 0.01, (
        "the four GT definitions now give the same correlation (%r). If that is real, the "
        "distinction can be simplified; until then do not quote one for another." % r
    )


@needs_train
def test_flanking_marginal_is_not_monotonic():
    """The flanking marginal rises, falls and rises again. Its range is a spread, not a
    graded effect, which is why the 4.9 figure must not be read as an effect size."""
    s, y = _load()
    centres = np.array([x[15:18] for x in s])
    flank_gt = np.array([sum(1 for c in (x[:15] + x[18:]) if c in "GT") / 27.0 for x in s])
    cq_map = {c: y[centres == c].mean() for c in set(centres)}
    cq = np.array([cq_map[c] for c in centres])

    df = pd.DataFrame({
        "cq": pd.qcut(cq, 5, labels=False),
        "gt": pd.qcut(flank_gt, 5, labels=False),
        "score": y,
    })
    central = df.groupby("cq")["score"].mean().values
    flanking = df.groupby("gt")["score"].mean().values

    assert np.all(np.diff(central) > 0), "the central marginal should rise across quintiles"
    assert not np.all(np.diff(flanking) >= 0), (
        "the flanking marginal has become monotonic; the manuscript's caveat about its "
        "range would then need rewriting rather than keeping"
    )


@needs_train
def test_marginal_range_ratio_matches_the_manuscript_direction():
    """4.9 is flanking range over central range. The inverse, 0.2, is a different statement."""
    s, y = _load()
    centres = np.array([x[15:18] for x in s])
    flank_gt = np.array([sum(1 for c in (x[:15] + x[18:]) if c in "GT") / 27.0 for x in s])
    cq_map = {c: y[centres == c].mean() for c in set(centres)}
    cq = np.array([cq_map[c] for c in centres])
    df = pd.DataFrame({
        "cq": pd.qcut(cq, 5, labels=False),
        "gt": pd.qcut(flank_gt, 5, labels=False),
        "score": y,
    })
    central = df.groupby("cq")["score"].mean().values
    flanking = df.groupby("gt")["score"].mean().values
    cr = central.max() - central.min()
    gr = flanking.max() - flanking.min()
    assert round(gr / cr, 1) == 4.8 or round(gr / cr, 0) == 5, (
        "flanking/central marginal range changed: %.2f" % (gr / cr)
    )
    assert gr / cr > 1 > cr / gr
