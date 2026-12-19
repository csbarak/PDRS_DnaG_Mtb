"""
Shared fixtures.

Two kinds of tests live here:

  * unit tests (test_pipeline_unit.py): fast, need no pipeline run;
  * regression tests (test_thesis_numbers.py): compare the output of a finished
    pipeline run with the numbers printed in the thesis. Point them at a run with

        PRIMASE_RESULTS=results pytest tests/            (default: results)
        PRIMASE_RESULTS=runs/e2e pytest tests/

    A regression test whose stage has not been run is skipped, not failed.
"""
import os
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)


@pytest.fixture(autouse=True)
def _in_repo_root(monkeypatch):
    monkeypatch.chdir(REPO)          # every path in the project is relative to the repo root


@pytest.fixture(scope="session")
def results_dir():
    return os.environ.get("PRIMASE_RESULTS", "results")


@pytest.fixture(scope="session")
def mt_base(results_dir):
    return os.path.join(REPO, results_dir, "primase_MT_500_train_data")


@pytest.fixture(scope="session")
def t7_base(results_dir):
    return os.path.join(REPO, results_dir, "primase_T7_700_new_train_data")


def need(path):
    """Skip the calling test when a pipeline output is absent (stage not run)."""
    if not os.path.exists(path):
        pytest.skip(f"pipeline output not found (stage not run?): {os.path.relpath(path, REPO)}")
    return path
