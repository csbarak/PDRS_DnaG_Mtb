"""Guards on the resampling behind the supplementary robustness panel."""
import os

import numpy as np
import pandas as pd
import pytest

from src.analysis.correlation_robustness import correlation_robustness

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAND = os.path.join(REPO, "data", "lab_validation_candidates.csv")
DENS = os.path.join(REPO, "data", "lab_gel_quantification", "densitometry_750nM_refined.csv")


def test_seed_makes_it_reproducible():
    rng = np.random.default_rng(12345)
    x = rng.normal(size=40)
    y = x * 0.6 + rng.normal(size=40)
    a = correlation_robustness(x, y, n_bootstrap=400, n_permutations=400, seed=7)
    b = correlation_robustness(x, y, n_bootstrap=400, n_permutations=400, seed=7)
    assert a == b
    c = correlation_robustness(x, y, n_bootstrap=400, n_permutations=400, seed=8)
    assert c.ci_low != a.ci_low or c.p_perm_two_sided != a.p_perm_two_sided


def test_permutation_p_can_never_be_zero():
    """The add-one estimator refuses to claim more evidence than the draws can support."""
    rng = np.random.default_rng(0)
    x = np.arange(60.0)
    y = x * 3.0 + rng.normal(scale=0.01, size=60)   # all but perfectly correlated
    r = correlation_robustness(x, y, n_bootstrap=200, n_permutations=200, seed=0)
    assert r.p_perm_two_sided > 0
    assert r.p_perm_two_sided == pytest.approx(1 / 201, rel=1e-9)


def test_an_unrelated_pair_gives_an_interval_spanning_zero():
    rng = np.random.default_rng(3)
    x = rng.normal(size=50)
    y = rng.normal(size=50)
    r = correlation_robustness(x, y, n_bootstrap=600, n_permutations=600, seed=1)
    assert r.ci_includes_zero
    assert r.p_perm_two_sided > 0.05


def test_degenerate_resamples_are_reported_not_hidden():
    x = np.array([0.0, 0.0, 0.0, 1.0, 2.0, 3.0])
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    r = correlation_robustness(x, y, n_bootstrap=300, n_permutations=50, seed=0)
    assert r.n_bootstrap_kept < r.n_bootstrap_requested
    assert r.n_bootstrap_kept > 0


@pytest.mark.parametrize("bad", [
    (np.array([1.0, 2.0]), np.array([1.0, 2.0])),                 # too few points
    (np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0])),            # length mismatch
    (np.array([1.0, 2.0, np.nan]), np.array([1.0, 2.0, 3.0])),    # not finite
])
def test_bad_input_raises_rather_than_returning_a_number(bad):
    with pytest.raises(ValueError):
        correlation_robustness(*bad, n_bootstrap=10, n_permutations=10)


@pytest.mark.skipif(
    not (os.path.exists(CAND) and os.path.exists(DENS)),
    reason="bench validation inputs are not present",
)
def test_reproduces_the_supplementary_panel():
    c = pd.read_csv(CAND)
    d = pd.read_csv(DENS)
    d["label"] = d["label"].astype(str).str.strip()
    au = d.set_index("label")["long_au"].astype(float)
    top = c[c["Type"].str.upper() == "TOP"].sort_values("Rank")
    wor = c[c["Type"].str.upper() == "WORST"].sort_values("Rank")
    n_top = len(top)
    y = np.concatenate([
        [au["Top%d" % r] for r in top["Rank"]],
        [au["Worst%d" % (r + n_top)] for r in wor["Rank"]],
    ])
    x = np.concatenate([
        top["Predicted_Score"].to_numpy(float),
        wor["Predicted_Score"].to_numpy(float),
    ])
    r = correlation_robustness(x, y)
    assert round(r.rho, 3) == 0.622
    assert round(r.p_parametric, 3) == 0.031
    assert round(r.p_perm_two_sided, 3) == 0.034
    assert round(r.ci_low, 3) == -0.004
    assert round(r.ci_high, 3) == 0.936
    assert r.ci_includes_zero, (
        "the bootstrap interval no longer reaches below zero. The manuscripts report that it "
        "does, and that the permutation p and the interval disagree; do not quietly drop either."
    )
