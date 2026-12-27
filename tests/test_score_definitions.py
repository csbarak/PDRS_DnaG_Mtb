"""
Guards on the quantities the manuscripts report, at the level of their definitions.

These are not pipeline regression tests: they need no run, only the small tracked data files,
so they execute on a fresh clone and fail fast when a definition drifts.

The defect they exist to prevent is a real one. The bench comparison of the twelve synthesized
templates built its predicted-score vector by taking ``RL_Median`` where the candidates table
had it and ``Predicted_Score`` where it did not. ``RL_Median`` is a centre-level median across
optimisation episodes and is NaN for every minimisation control, so that rule put the eight
maximizers and the four controls on two different scales and the correlation partly reported the
offset between those scales. Mixed it gives rho = +0.573, p = 0.051; uniform it gives
rho = +0.622, p = 0.031. The manuscripts report the uniform figure.
"""
import os
import re

import numpy as np
import pandas as pd
import pytest
from scipy.stats import mannwhitneyu, spearmanr

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAND = os.path.join(REPO, "data", "lab_validation_candidates.csv")
DENS = os.path.join(REPO, "data", "lab_gel_quantification", "densitometry_750nM_refined.csv")
WORKFLOW = os.path.join(REPO, "src", "core", "workflows", "sequence_workflows.py")
FIGURE = os.path.join(REPO, "scripts", "make_validation_figure.py")

needs_bench = pytest.mark.skipif(
    not (os.path.exists(CAND) and os.path.exists(DENS)),
    reason="bench validation inputs are not present",
)


def _bench():
    """The twelve templates, in lane order, with the measured intensity beside them."""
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
    return top, wor, y


@needs_bench
def test_controls_carry_no_centre_level_median():
    """The data shape that made the mixed vector possible, asserted so it cannot change quietly."""
    top, wor, _ = _bench()
    assert wor["RL_Median"].isna().all(), (
        "minimisation controls now carry an RL_Median. The uniform-score argument rests on "
        "them not having one; revisit the bench comparison before changing this file."
    )
    assert top["RL_Median"].notna().all()
    assert top["Predicted_Score"].notna().all()
    assert wor["Predicted_Score"].notna().all()


@needs_bench
def test_uniform_score_reproduces_the_reported_correlation():
    top, wor, y = _bench()
    x = np.concatenate([
        top["Predicted_Score"].to_numpy(float),
        wor["Predicted_Score"].to_numpy(float),
    ])
    rho, p = spearmanr(x, y)
    assert round(rho, 3) == 0.622, "overall Spearman rho changed: got %+.3f" % rho
    assert round(p, 3) == 0.031, "overall Spearman p changed: got %.3f" % p


@needs_bench
def test_mixed_score_is_not_what_the_manuscripts_report():
    """If this ever equals the reported value, the two definitions have been conflated."""
    top, wor, y = _bench()
    mixed = np.concatenate([
        top["RL_Median"].to_numpy(float),
        wor["Predicted_Score"].to_numpy(float),
    ])
    rho, _ = spearmanr(mixed, y)
    assert round(rho, 3) == 0.573, "the mixed vector no longer gives its known value"
    assert round(rho, 3) != 0.622


@needs_bench
def test_within_maximizer_association_is_reported_separately():
    """The overall association and the association among the eight maximizers are not the same
    number, and the weaker one must not be dropped."""
    top, _, y = _bench()
    rho, p = spearmanr(top["Predicted_Score"].to_numpy(float), y[: len(top)])
    assert round(rho, 2) == 0.33, "within-maximizer rho changed: got %+.3f" % rho
    assert round(p, 2) == 0.42, "within-maximizer p changed: got %.3f" % p


@needs_bench
def test_group_comparison_is_two_sided():
    top, wor, y = _bench()
    n = len(top)
    _, p = mannwhitneyu(y[:n], y[n:], alternative="two-sided")
    assert round(p, 3) == 0.073, "two-sided MWU p changed: got %.3f" % p
    assert round(float(y[:n].mean() / y[n:].mean()), 2) == 3.33


@pytest.mark.skipif(not os.path.exists(WORKFLOW), reason="workflow source not present")
def test_workflow_does_not_fall_back_to_the_centre_level_median():
    """A source guard, deliberately narrow: it catches the exact fallback that caused the defect."""
    src = open(WORKFLOW, encoding="utf-8").read()
    assert "rl_med.where(rl_med.notna(), pred)" not in src, (
        "the RL_Median-where-available fallback is back in the bench comparison"
    )
    assert not re.search(r'rename\(columns=\{"predicted_score": "rl_median"\}\)', src), (
        "a per-sequence predicted score is being written out under a median's name"
    )


@pytest.mark.skipif(not os.path.exists(FIGURE), reason="figure script not present")
def test_figure_script_uses_one_score_for_every_template():
    src = open(FIGURE, encoding="utf-8").read()
    assert 'top["RL_Median"].to_numpy(float)' not in src, (
        "panel C is building its x vector from RL_Median again"
    )
