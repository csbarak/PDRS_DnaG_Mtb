"""Guards on how the sequence optimizer is described, and on the identifiers kept for compatibility.

The optimizer is steepest-ascent hill climbing: enumerate every single-nucleotide neighbour of
the free positions, score them with the frozen model, move to the argmax only on strict
improvement, stop at a local optimum. No reward signal, no value function, no policy, no credit
assignment, nothing learned during the search.

The `rl_` names stay, because archived results, committed figures and the manuscripts' labels
refer to them. This file therefore pins BOTH directions at once:

  * reader-facing prose must not call the method reinforcement learning, and
  * the identifiers must not be renamed away, which would break the published artifacts.

A test that only did the first would invite a rename that breaks reproduction; a test that only
did the second would let the wrong description survive.
"""
import io
import os
import re

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIMPLE_RL = os.path.join(REPO, "src", "modeling", "simple_rl.py")
README = os.path.join(REPO, "README.md")
REPRODUCE = os.path.join(REPO, "REPRODUCE.md")
PIPELINE = os.path.join(REPO, "docs", "PIPELINE.md")


def _read(path):
    return io.open(path, encoding="utf-8").read()


def test_the_algorithm_is_documented_where_it_is_defined():
    src = _read(SIMPLE_RL)
    head = src[:src.index("class SimpleRLGenerator")]
    low = head.lower()
    assert "not reinforcement learning" in low
    assert "hill climbing" in low
    # The specific disclaimers that keep the description honest.
    for phrase in ("reward signal", "value function", "policy", "credit assignment"):
        assert phrase in low, "the docstring no longer rules out %r" % phrase
    assert "81" in head, "the neighbourhood size (27 x 3) is no longer stated"


def test_compatibility_identifiers_are_preserved():
    """Renaming these would break archived results, figures and manuscript labels."""
    src = _read(SIMPLE_RL)
    assert "class SimpleRLGenerator" in src
    assert os.path.basename(SIMPLE_RL) == "simple_rl.py"

    reproduce = _read(REPRODUCE)
    for ident in ("RL_Median", "Predicted_Score", "rl_template_validation", "eda_vs_rl_rerank.csv"):
        assert ident in reproduce, "%s is no longer documented" % ident


@pytest.mark.parametrize("path", [README, REPRODUCE, PIPELINE])
def test_prose_does_not_call_the_method_reinforcement_learning(path):
    """`reinforcement learning` may appear only inside a sentence that denies it applies."""
    text = _read(path)
    for m in re.finditer(r"reinforcement[- ]learning|reinforcement learning", text, re.I):
        # Collapse newlines: a denial often wraps as "... not\nreinforcement learning".
        window = " ".join(text[max(0, m.start() - 170):m.end() + 170].lower().split())
        denied = ("not reinforcement" in window
                  or "rather than" in window
                  or "not an episode in the reinforcement" in window
                  or "not as a claim" in window)
        assert denied, (
            "%s describes the method as reinforcement learning at offset %d: ...%s..."
            % (os.path.basename(path), m.start(), text[max(0, m.start() - 70):m.end() + 70])
        )


def test_reproduce_states_the_two_score_columns_and_their_domains():
    text = _read(REPRODUCE)
    assert "NaN" in text and "RL_Median" in text
    assert "all 12 templates" in text
    assert "0.622" in text, "the corrected correlation is not documented"


def test_pipeline_does_not_report_the_withdrawn_correlation_as_a_result():
    """0.573 / 0.051 may survive only as an explicitly withdrawn value."""
    text = _read(PIPELINE)
    for m in re.finditer(r"0\.573", text):
        window = text[max(0, m.start() - 320):m.end() + 320].lower()
        assert ("older notes" in window or "do not restore" in window
                or "withdrawn" in window or "mixing" in window), (
            "PIPELINE.md reports rho = 0.573 without marking it withdrawn"
        )
    assert "+0.622" in text and "0.031" in text
