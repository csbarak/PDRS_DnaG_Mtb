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


def test_the_only_read_sits_behind_the_eval_test_flag():
    """Structural: the single read of the reserved path is inside `if eval_test:`."""
    import inspect

    from src.core.workflows.model_workflows import ModelWorkflowsMixin

    src = inspect.getsource(ModelWorkflowsMixin.run_final_test)
    assert src.count("test_data_path") >= 1

    body = src[src.index("test_df = None"):]
    guard = body.index("if eval_test:")
    read = body.index('self.config.get("test_data_path")')
    assert guard < read, (
        "the reserved path is looked up before the eval_test guard; it must only be "
        "reachable inside that branch"
    )
    assert "test_df = None" in src, "test_df must default to None, not to a loaded frame"


def test_val_only_is_wired_to_eval_test():
    """If this wiring breaks, every pipeline run silently becomes a test-set evaluation."""
    text = io.open(os.path.join(REPO, "mainClass.py"), encoding="utf-8").read()
    assert "--val-only" in text
    assert "eval_test=not getattr(args, 'val_only', False)" in text or \
           "eval_test=not args.val_only" in text, (
        "mainClass.py no longer maps --val-only onto eval_test; the pipeline stages pass "
        "--val-only and would stop having any effect"
    )


def test_no_other_module_reads_the_reserved_path():
    """Only run_final_test may read it. profiles.py sets the key but must not read the file."""
    import subprocess

    out = subprocess.run(
        ["grep", "-rn", "test_data_path", "--include=*.py", "."],
        cwd=REPO, capture_output=True, text=True,
    ).stdout
    readers = []
    for line in out.splitlines():
        path = line.split(":", 1)[0].lstrip("./")
        if path.startswith("tests/"):
            continue
        if "read_csv" in line:
            readers.append(line)
    assert len(readers) <= 1, (
        "more than one module reads the reserved split path: %s" % readers
    )


def test_overlap_script_refuses_sealed_paths():
    """check_sequence_overlap.py rewrites files in place, so it must refuse the sealed split."""
    script = os.path.join(REPO, "check_sequence_overlap.py")
    if not os.path.exists(script):
        pytest.skip("check_sequence_overlap.py is not present")
    text = io.open(script, encoding="utf-8").read()
    assert 'SEALED = "_test_data"' in text
    assert "def refuse_if_sealed" in text


@pytest.mark.skipif(not os.path.exists(TEST_SPLIT), reason="reserved split is not present")
def test_reserved_split_is_present_but_left_alone():
    """Existence and size only. The contents are not read, here or anywhere in the suite."""
    assert os.path.getsize(TEST_SPLIT) > 0


# --------------------------------------------------------------------------------------
# Behavioral: the authorization gate must refuse by default. These call run_final_test with
# eval_test=True on a stub whose config points at a path that does not exist, so a refusal
# is observable and a non-refusal cannot read anything real either.
# --------------------------------------------------------------------------------------


class _Stub:
    """Minimal stand-in carrying only what the gate touches before any data is read."""

    def __init__(self, test_path):
        self.config = {"test_data_path": test_path}
        self.data = None
        self.val_data = None

    def load_data(self):
        raise AssertionError(
            "load_data() was reached: the authorization gate did not refuse first"
        )


def _run_gate(monkeypatch, env, tmp_path):
    from src.core.workflows.model_workflows import ModelWorkflowsMixin

    if env is None:
        monkeypatch.delenv("PRIMASE_ALLOW_TEST_EVAL", raising=False)
    else:
        monkeypatch.setenv("PRIMASE_ALLOW_TEST_EVAL", env)

    # A path that does not exist: if the gate ever lets execution past, the next step is a
    # clean "not found" rather than a read of the real reserved split.
    stub = _Stub(str(tmp_path / "definitely-not-the-reserved-split.csv"))
    return ModelWorkflowsMixin.run_final_test(stub, eval_test=True)


def test_gate_refuses_when_not_authorized(monkeypatch, tmp_path, capsys):
    assert _run_gate(monkeypatch, None, tmp_path) is None
    out = capsys.readouterr().out
    assert "REFUSING to evaluate the reserved test split" in out
    assert "--val-only" in out, "the refusal should point at the safe command"


@pytest.mark.parametrize("value", ["", "0", "true", "yes", "TRUE", "2"])
def test_gate_refuses_every_value_but_exactly_one(monkeypatch, tmp_path, capsys, value):
    """Only the literal "1" authorizes; near-misses must not slip through."""
    assert _run_gate(monkeypatch, value, tmp_path) is None
    assert "REFUSING" in capsys.readouterr().out


def test_val_only_never_consults_the_gate(monkeypatch, tmp_path, capsys):
    """--val-only must work with no opt-in set, and must not load the split."""
    from src.core.workflows.model_workflows import ModelWorkflowsMixin

    monkeypatch.delenv("PRIMASE_ALLOW_TEST_EVAL", raising=False)
    stub = _Stub(str(tmp_path / "unused.csv"))
    with pytest.raises(AssertionError, match="load_data"):
        # Reaching load_data proves it went down the val-only path rather than refusing:
        # the stub raises there deliberately, since going further needs real data.
        ModelWorkflowsMixin.run_final_test(stub, eval_test=False)
    out = capsys.readouterr().out
    # The banner is what prints before load_data(); the fuller "VAL-ONLY mode: the test
    # split will NOT be loaded" line comes later, once real data is available.
    assert "VAL SANITY ONLY - test untouched" in out
    assert "REFUSING" not in out, "--val-only must never hit the authorization gate"
