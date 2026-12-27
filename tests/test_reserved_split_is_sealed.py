"""Guards that the reserved test split cannot be evaluated by an ordinary pipeline run.

The seal rests on two facts, and this file asserts both so neither can be undone quietly:

  1. No stage in src/pipeline/stages.py runs `final_test` without `--val-only`. Stage 13 is
     `final_test_val`, which passes it. Dropping that argument, or adding a stage that runs
     `final_test` bare, would make `run_pipeline.py` open the reserved probes.

  2. `_split_by_modulo_and_save` refuses to overwrite an existing split file. A quality-control
     change shifts the `index % 5` assignment, so a silent rewrite would move reserved probes
     into training and break the seal with no visible error.

These tests read source text and stage records. They never open the reserved file.
"""
import inspect
import io
import os

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEST_SPLIT = os.path.join(REPO, "data", "primase_MT_500_test_data.csv")


def test_no_stage_evaluates_the_reserved_split():
    from src.pipeline.stages import STAGES

    offenders = []
    for s in STAGES:
        if s.flow == "final_test":
            args = list(s.flow_args or [])
            if "--val-only" not in args:
                offenders.append((s.name, args))

    assert not offenders, (
        "these stages would run final_test on the reserved split: %s. The pipeline must only "
        "ever run it with --val-only; opening the reserved probes is a deliberate one-time "
        "action, not a pipeline step." % offenders
    )


def test_the_final_test_stage_exists_and_is_val_only():
    """Guards the other direction: the stage must not be deleted to satisfy the test above."""
    from src.pipeline.stages import STAGES

    final = [s for s in STAGES if s.flow == "final_test"]
    assert final, "the final_test stage has disappeared from the pipeline"
    assert all("--val-only" in list(s.flow_args or []) for s in final)
    assert any(s.name == "final_test_val" for s in final)


def test_split_writer_refuses_to_overwrite():
    from src.preprocessing.preprocessing_for_flow import FlowPreprocessor

    src = inspect.getsource(FlowPreprocessor._split_by_modulo_and_save)
    assert "FileExistsError" in src, (
        "the split writer no longer refuses to overwrite; a quality-control change would "
        "silently reassign reserved probes into train/val"
    )
    assert "overwrite" in src


def test_reserved_split_is_not_referenced_by_the_runner():
    """The runner must not name the reserved file at all."""
    runner = os.path.join(REPO, "run_pipeline.py")
    if not os.path.exists(runner):
        pytest.skip("run_pipeline.py is not present")
    text = io.open(runner, encoding="utf-8").read()
    assert "test_data.csv" not in text, (
        "run_pipeline.py names the reserved split file directly"
    )


@pytest.mark.skipif(not os.path.exists(TEST_SPLIT), reason="reserved split is not present")
def test_reserved_split_is_present_but_left_alone():
    """Existence and size only. The contents are not read, here or anywhere in the suite."""
    assert os.path.getsize(TEST_SPLIT) > 0
