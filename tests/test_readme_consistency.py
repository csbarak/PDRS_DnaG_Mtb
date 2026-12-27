"""
Regression: the README agrees with the code.

The README is the first thing a reviewer reads, so a stale stage count or a dead link
there costs more than the same mistake deeper in the documentation. Earlier versions of
this file carried two separate "Documentation" sections and gave the stage count as both
28 and 29; these checks make that fail instead of shipping.
"""
import os
import re

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="module")
def readme():
    with open(os.path.join(REPO, "README.md"), encoding="utf-8") as fh:
        return fh.read()


def test_no_section_heading_appears_twice(readme):
    headings = re.findall(r"^## (.+)$", readme, re.M)
    duplicates = {h for h in headings if headings.count(h) > 1}
    assert not duplicates, f"duplicated README sections: {duplicates}"


def test_the_stage_count_matches_the_code(readme):
    import sys
    sys.path.insert(0, REPO)
    from src.pipeline.stages import DEFAULT_STAGES, OPTIONAL_STAGES

    counts = {int(n) for n in re.findall(r"\*\*(\d+) stages\*\*", readme)}
    counts |= {int(n) for n in re.findall(r"(\d+) stages", readme)}
    assert counts, "the README no longer states a stage count"
    assert counts == {len(DEFAULT_STAGES)}, (
        f"README says {sorted(counts)} stages, the default workflow has "
        f"{len(DEFAULT_STAGES)} ({len(OPTIONAL_STAGES)} optional)")


def test_every_default_stage_is_named(readme):
    import sys
    sys.path.insert(0, REPO)
    from src.pipeline.stages import DEFAULT_STAGES

    missing = [s.name for s in DEFAULT_STAGES if f"`{s.name}`" not in readme]
    assert not missing, f"default stages the README does not name: {missing}"


def test_relative_links_resolve(readme):
    broken = [rel for rel in re.findall(r"\]\((?!https?:|#)([^)#]+)\)", readme)
              if not os.path.exists(os.path.join(REPO, rel))]
    assert not broken, f"README links to files that do not exist: {broken}"


DENIAL = re.compile(r"\bnot\b|\bnever\b|rather than|instead of|must not|cannot", re.I)


def _only_ever_denied(readme, phrase):
    """
    The README may name a wrong description in order to reject it, which is worth doing
    when archived names or a previous draft suggest otherwise. It may not assert one.
    """
    for sentence in re.split(r"(?<=[.!?])\s+", readme):
        if phrase in sentence.lower():
            assert DENIAL.search(sentence), \
                f"README asserts {phrase!r} instead of denying it: {sentence[:170]}"


def test_it_does_not_advertise_unpublished_work_as_a_result(readme):
    """Whole-genome scanning and MongoDB are separated, so neither may appear as a finding."""
    lowered = readme.lower()
    for claim in ("genome-wide scan showed", "genome scan revealed",
                  "genome-wide analysis found", "mongodb was used to produce"):
        assert claim not in lowered, f"README makes an unsupported claim: {claim}"


def test_validation_is_never_sold_as_test_performance(readme):
    for phrase in ("independent test performance", "test r2", "test r-squared"):
        _only_ever_denied(readme, phrase)


def test_reinforcement_learning_is_only_ever_denied(readme):
    """The method is steepest-ascent hill climbing, whatever the archived names say."""
    _only_ever_denied(readme, "reinforcement learning")


def test_it_keeps_the_reproducibility_limitations(readme):
    """Cleanup must not quietly drop the limitations."""
    for needed in ("sealed", "frozen", "Optuna", "not fully explained", "on request"):
        assert needed in readme, f"the README no longer discloses: {needed}"


def test_the_mermaid_diagram_is_present_and_closed(readme):
    assert "```mermaid" in readme, "the workflow diagram is gone"
    assert readme.count("```") % 2 == 0, "an unclosed fenced block"
    diagram = readme.split("```mermaid", 1)[1].split("```", 1)[0]
    assert "flowchart" in diagram
    assert "-->" in diagram
