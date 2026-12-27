"""
Regression: the default workflow reproduces the manuscript and nothing else.

Whole-genome scanning is exploratory and is reported in neither manuscript, the
supplementary information, nor the thesis. MongoDB was built after the validation
experiment and produced no reported result. Both are preserved and runnable, but a
default run must not execute them, and reproducing the manuscript must not require
a genome FASTA, a database, or pymongo.

These are behavioral checks against the runner's own selection, not text searches:
a stage silently re-added to the default list fails here.
"""
import importlib
import sys

import pytest

sys.path.insert(0, ".")

from src.pipeline.stages import BY_NAME, DEFAULT_STAGES, OPTIONAL_STAGES, STAGES
from src.pipeline.runner import _select

OPTIONAL_NAMES = {"kmer_genome_distribution", "genome_recognition_frequency", "db_export"}


def _default_selection():
    return [s.name for s in _select(None, None, None, [], False, {})]


def test_the_optional_stages_are_exactly_the_unpublished_ones():
    assert {s.name for s in OPTIONAL_STAGES} == OPTIONAL_NAMES
    assert len(DEFAULT_STAGES) + len(OPTIONAL_STAGES) == len(STAGES)


def test_a_default_run_executes_no_genome_or_database_stage():
    selected = _default_selection()
    assert selected, "the default workflow is not empty"
    for name in OPTIONAL_NAMES:
        assert name not in selected, f"{name} must not run in the default workflow"


def test_every_optional_stage_states_why_it_is_optional():
    for stage in OPTIONAL_STAGES:
        assert stage.optional_reason.strip(), f"{stage.name} needs optional_reason"


def test_the_optional_stages_still_run_when_asked_for():
    """Preserved, not deleted: each stays an explicit entry point."""
    for name in OPTIONAL_NAMES:
        assert [s.name for s in _select([name], None, None, [], False, {})] == [name]
    with_opt = [s.name for s in _select(None, None, None, [], False, {}, include_optional=True)]
    for name in OPTIONAL_NAMES:
        assert name in with_opt


def test_no_default_stage_requires_a_genome_or_a_database():
    for stage in DEFAULT_STAGES:
        keys = " ".join(stage.needs_files + stage.needs_profile + stage.needs_inputs).lower()
        assert "genome_fasta" not in keys, f"{stage.name} wants a genome FASTA"
        assert "mongo" not in keys, f"{stage.name} wants a database"


def test_the_default_workflow_imports_without_pymongo(monkeypatch):
    """A reviewer with no pymongo installed can still run the manuscript workflow."""
    monkeypatch.setitem(sys.modules, "pymongo", None)   # import pymongo -> ImportError
    for module in ("src.pipeline.stages", "src.pipeline.runner", "src.pipeline.profiles"):
        importlib.reload(importlib.import_module(module))


def test_the_published_control_and_the_oligo_panel_are_retained():
    """Section 2 keeps T7 and the 59 genomic oligonucleotides; only genome scanning goes."""
    names = {s.name for s in DEFAULT_STAGES}
    assert "experimental_validation" in names, "the 59-oligo validation must stay"
    assert any("candidate" in n for n in names), "candidate comparison must stay"


@pytest.mark.parametrize("name", sorted(OPTIONAL_NAMES))
def test_optional_stages_are_still_declared(name):
    """They are separated, not lost."""
    assert name in BY_NAME and BY_NAME[name].optional
