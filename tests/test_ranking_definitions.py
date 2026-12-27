"""Behavioral guards on the two ranking definitions, which are not interchangeable.

Two quantities describe the eight maximizer templates, and they order them differently:

    by RL_Median        CAG GGA GCA CAA GCC AGC CAT GCG
    by Predicted_Score  GGA GCA CAG CAT CAA GCG AGC GCC

`RL_Median` is a centre-level median across optimization restarts, defined for the 8
maximizers and NaN for the 4 minimization controls. `Predicted_Score` is a per-sequence
prediction, defined for all 12 templates.

Which one belongs where:

  * the centre-level OPTIMIZATION RANKING (`_eda_vs_rl_rerank`, thesis Table 5 / Fig 31)
    is defined on **RL_Median**;
  * any statistic spanning all twelve templates (the Figure 7c correlation) must use
    **Predicted_Score**, because RL_Median cannot span the controls.

A correction to the second silently redefined the first once already. These tests run the
real ranking expression on the real candidates table rather than reading source text, so a
repeat would fail here rather than in a figure caption.
"""
import os

import pandas as pd
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CANDIDATES = os.path.join(REPO, "data", "lab_validation_candidates.csv")

ORDER_BY_RL_MEDIAN = ["CAG", "GGA", "GCA", "CAA", "GCC", "AGC", "CAT", "GCG"]
ORDER_BY_PREDICTED = ["GGA", "GCA", "CAG", "CAT", "CAA", "GCG", "AGC", "GCC"]

needs_candidates = pytest.mark.skipif(
    not os.path.exists(CANDIDATES), reason="candidates table is not present"
)


def _maximizers():
    c = pd.read_csv(CANDIDATES)
    return c[c["Type"] == "TOP"].copy()


@needs_candidates
def test_the_two_orders_really_do_differ():
    """If these ever coincide, the tests below stop discriminating and must be revisited."""
    t = _maximizers()
    by_rl = t.sort_values("RL_Median", ascending=False)["Center"].tolist()
    by_pred = t.sort_values("Predicted_Score", ascending=False)["Center"].tolist()
    assert by_rl == ORDER_BY_RL_MEDIAN
    assert by_pred == ORDER_BY_PREDICTED
    assert by_rl != by_pred
    # The sharpest single case: CAG leads on one and is third on the other.
    assert by_rl[0] == "CAG" and by_pred.index("CAG") == 2


@needs_candidates
def test_rl_median_cannot_span_the_twelve_templates():
    c = pd.read_csv(CANDIDATES)
    assert c["RL_Median"].notna().sum() == 8
    assert c.loc[c["Type"] == "WORST", "RL_Median"].isna().all(), (
        "RL_Median must stay undefined for the minimization controls; a filled value here "
        "is how the mixed vector reappears"
    )
    assert c["Predicted_Score"].notna().all(), "Predicted_Score must cover all 12 templates"
    assert len(c) == 12


@needs_candidates
def test_centre_level_ranking_uses_rl_median():
    """Runs the ranking expression the workflow uses, on the real table."""
    t = _maximizers()
    t["rl_rank"] = t["RL_Median"].rank(ascending=False, method="first").astype(int)
    got = t.sort_values("rl_rank")["Center"].tolist()
    assert got == ORDER_BY_RL_MEDIAN, (
        "the centre-level optimization ranking changed; it is defined on RL_Median, not on "
        "the per-sequence Predicted_Score"
    )
    assert t.loc[t["Center"] == "CAG", "rl_rank"].iloc[0] == 1


def test_the_workflow_ranks_by_rl_median_and_guards_its_presence():
    """Source-level companion: the ranking expression itself must name rl_median."""
    import inspect

    from src.core.workflows.sequence_workflows import SequenceWorkflowsMixin

    src = inspect.getsource(SequenceWorkflowsMixin._eda_vs_rl_rerank)
    assert 'top["rl_rank"] = top["rl_median"].rank(' in src, (
        "the centre-level ranking no longer uses rl_median"
    )
    assert 'top["predicted_score"].rank(' not in src, (
        "the centre-level ranking is using the per-sequence score again"
    )
    # It must fail loudly rather than silently ranking on a column full of NaN.
    assert "rl_median" in src and "isna()" in src


def test_the_bench_table_publishes_both_quantities_separately():
    import inspect

    from src.core.workflows.sequence_workflows import SequenceWorkflowsMixin

    src = inspect.getsource(SequenceWorkflowsMixin._rl_template_validation)
    assert 'c["rl_median"] = rl_med.values' in src, (
        "rl_median is no longer carried through, so the centre-level ranking has no input"
    )
    assert 'c["predicted_score"] = pred.values' in src
    # The blended vector must not come back.
    assert "rl_med.where(" not in src, "the mixed prediction vector has been reintroduced"


def test_the_correlation_still_uses_the_uniform_score():
    import inspect

    from src.core.workflows.sequence_workflows import SequenceWorkflowsMixin

    src = inspect.getsource(SequenceWorkflowsMixin._rl_template_validation)
    assert 'spearmanr(table["predicted_score"], table["measured_long_au"])' in src, (
        "the 12-template correlation must use the uniform per-sequence score"
    )
    assert 'spearmanr(table["rl_median"]' not in src, (
        "rl_median is NaN for the 4 controls and cannot carry a 12-template correlation"
    )
