"""The leakage check belongs on the validation split, never on the test split.

check_sequence_overlap.py rewrites the training file it is given. Its second
file used to be called the test file, which invited someone to hand it the
sealed split: a file nothing in this repository may read, and this script would
not have read it, it would have rewritten whatever it was pointed at. These
tests pin the refusal and the name.
"""

import importlib.util
import os
import subprocess
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(REPO, "check_sequence_overlap.py")


def load_script():
    spec = importlib.util.spec_from_file_location("overlap_check", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def files(tmp_path):
    train = tmp_path / "primase_MT_500_train_data.csv"
    val = tmp_path / "primase_MT_500_val_data.csv"
    test = tmp_path / "primase_MT_500_test_data.csv"
    train.write_text("Sequence,score\nAAAA,1\nCCCC,2\n")
    val.write_text("Sequence\nCCCC\n")
    test.write_text("Sequence\nCCCC\n")
    return train, val, test


def run(train, other, *extra):
    return subprocess.run(
        [sys.executable, SCRIPT, "--train", str(train), "--val", str(other),
         *extra],
        capture_output=True, text=True, cwd=REPO)


def test_the_sealed_split_is_refused_as_the_held_out_file(files):
    train, _, test = files
    before = test.read_bytes()
    result = run(train, test, "--write")
    assert result.returncode == 2
    assert "sealed test split" in result.stdout
    assert test.read_bytes() == before


def test_the_sealed_split_is_refused_as_the_training_file(files):
    _, val, test = files
    before = test.read_bytes()
    result = run(test, val, "--write")
    assert result.returncode == 2
    assert test.read_bytes() == before


def test_the_refusal_does_not_depend_on_the_file_being_there(tmp_path):
    """A sealed path is named as sealed, not as missing."""
    train = tmp_path / "primase_MT_500_train_data.csv"
    train.write_text("Sequence\nAAAA\n")
    result = run(train, tmp_path / "primase_MT_500_test_data.csv")
    assert result.returncode == 2
    assert "sealed test split" in result.stdout


def test_the_validation_split_is_accepted_and_training_is_cleaned(files):
    train, val, _ = files
    result = run(train, val, "--write")
    assert result.returncode == 0
    assert "CCCC" not in train.read_text()
    assert val.read_text() == "Sequence\nCCCC\n"


def test_without_write_nothing_changes(files):
    train, val, _ = files
    before = train.read_bytes()
    result = run(train, val)
    assert result.returncode == 0
    assert train.read_bytes() == before


def test_the_option_is_named_val_and_there_is_no_test_option():
    result = subprocess.run([sys.executable, SCRIPT, "--help"],
                            capture_output=True, text=True, cwd=REPO)
    assert "--val" in result.stdout
    assert "--test " not in result.stdout and "--test=" not in result.stdout


def test_the_guard_is_importable_and_covers_any_split(tmp_path):
    module = load_script()
    for name in ("primase_MT_500_test_data.csv",
                 "primase_T7_700_new_test_data.csv",
                 "some_other_test_data.csv"):
        with pytest.raises(ValueError, match="sealed"):
            module.refuse_if_sealed(str(tmp_path / name), "validation")
    # A validation file is fine.
    module.refuse_if_sealed(str(tmp_path / "primase_MT_500_val_data.csv"), "validation")
