"""
Carrying on in a results folder: what counts as done, and what counts as stale.

The staleness rule is the part worth testing hard. It is deliberately based on
the content of the split files and not on their timestamps, so these tests
change content and leave times alone, and check that an unchanged split is
never called stale however the folder was produced.
"""
import json
import os

import pytest

from src.pipeline import profiles, resume
from src.pipeline.runner import _outputs_state
from src.pipeline.stages import BY_NAME


@pytest.fixture
def folder(tmp_path, monkeypatch):
    """A results folder with a split on disk and a writable report."""
    base = tmp_path / "primase_X_train_data"
    (base / "_pipeline").mkdir(parents=True)
    split = tmp_path / "split"
    split.mkdir()
    paths = {}
    for part in ("train", "val", "test"):
        p = split / f"{part}.csv"
        p.write_text(f"Sequence,Score\nACGT,{len(part)}\n", encoding="utf-8")
        paths[part] = str(p)
    monkeypatch.setattr(profiles, "split_paths", lambda profile: paths)
    return {"base": str(base), "pipe": str(base / "_pipeline"), "split": paths,
            "profile": {"primase": "X"}}


def write_report(folder, rows, split_sha=None):
    report = {"primase": "X", "started": "2026-12-22T09:00:00",
              "stages_in_this_folder": [dict(r, **({"split_sha": split_sha} if split_sha else {}))
                                        for r in rows]}
    with open(os.path.join(folder["pipe"], "run_report.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh)


def state(folder):
    return {r["stage"]: r for r in
            resume.folder_state(folder["profile"], folder["base"], folder["pipe"], _outputs_state)}


def make_outputs(folder, stage_name):
    for rel in BY_NAME[stage_name].outputs:
        path = os.path.join(folder["base"], rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        open(path, "w", encoding="utf-8").write("x\n")


# --------------------------------------------------------------------- done


def test_an_empty_folder_has_nothing_done(folder):
    rows = state(folder)
    assert not any(r["done"] for r in rows.values())
    assert len(rows) == len(BY_NAME), "every stage is accounted for"


def test_done_needs_both_the_report_and_the_files(folder):
    write_report(folder, [{"stage": "stats", "status": "OK", "seconds": 12.0}])
    assert state(folder)["stats"]["done"] is False, "the report alone is not enough"
    make_outputs(folder, "stats")
    assert state(folder)["stats"]["done"] is True


def test_files_without_a_report_are_not_done(folder):
    """A stage that failed half way can leave some of its files behind."""
    make_outputs(folder, "stats")
    assert state(folder)["stats"]["done"] is False


def test_a_reported_pass_with_deleted_files_is_called_partial(folder):
    write_report(folder, [{"stage": "stats", "status": "OK", "seconds": 12.0}])
    rows = resume.folder_state(folder["profile"], folder["base"], folder["pipe"], _outputs_state)
    text = resume.describe(rows, folder["base"])
    assert "PARTIAL" in text and "reported OK but missing" in text


def test_a_failed_stage_is_not_done_even_with_its_files(folder):
    write_report(folder, [{"stage": "stats", "status": "FAILED", "reason": "exit code 1"}])
    make_outputs(folder, "stats")
    assert state(folder)["stats"]["done"] is False
    assert "exit code 1" in resume.describe(
        resume.folder_state(folder["profile"], folder["base"], folder["pipe"], _outputs_state),
        folder["base"])


# -------------------------------------------------------------------- stale


def test_the_same_split_is_never_stale(folder):
    sha = resume.split_fingerprint(folder["profile"])
    write_report(folder, [{"stage": "stats", "status": "OK", "seconds": 1.0}], split_sha=sha)
    make_outputs(folder, "stats")
    assert state(folder)["stats"]["stale_split"] is False


def test_touching_a_split_file_does_not_make_it_stale(folder):
    """mtime is not the signal: rewriting the same bytes changes nothing."""
    sha = resume.split_fingerprint(folder["profile"])
    write_report(folder, [{"stage": "stats", "status": "OK", "seconds": 1.0}], split_sha=sha)
    make_outputs(folder, "stats")
    text = open(folder["split"]["train"], encoding="utf-8").read()
    os.utime(folder["split"]["train"], (0, 0))
    open(folder["split"]["train"], "w", encoding="utf-8").write(text)
    assert state(folder)["stats"]["stale_split"] is False


def test_changing_a_split_file_makes_it_stale(folder):
    sha = resume.split_fingerprint(folder["profile"])
    write_report(folder, [{"stage": "stats", "status": "OK", "seconds": 1.0}], split_sha=sha)
    make_outputs(folder, "stats")
    with open(folder["split"]["train"], "a", encoding="utf-8") as fh:
        fh.write("GGGG,9\n")
    row = state(folder)["stats"]
    assert row["stale_split"] is True
    assert row["done"] is True, "it is still done; it is done against other data"


def test_a_run_from_before_this_feature_is_not_called_stale(folder):
    """Those runs recorded no hashes, so there is nothing to compare."""
    write_report(folder, [{"stage": "stats", "status": "OK", "seconds": 1.0}])
    make_outputs(folder, "stats")
    assert state(folder)["stats"]["stale_split"] is False


def test_an_unfinished_stage_is_never_called_stale(folder):
    sha = dict(resume.split_fingerprint(folder["profile"]), train="0" * 64)
    write_report(folder, [{"stage": "stats", "status": "FAILED", "reason": "x"}], split_sha=sha)
    assert state(folder)["stats"]["stale_split"] is False


def test_the_status_text_names_the_stale_stages_and_the_way_out(folder):
    sha = dict(resume.split_fingerprint(folder["profile"]), train="0" * 64)
    write_report(folder, [{"stage": "stats", "status": "OK", "seconds": 1.0}], split_sha=sha)
    make_outputs(folder, "stats")
    text = resume.describe(
        resume.folder_state(folder["profile"], folder["base"], folder["pipe"], _outputs_state),
        folder["base"])
    assert "ran against a different split" in text
    assert "--redo stats" in text and "--redo-downstream" in text
    assert "1 out of date" in text


# ------------------------------------------------------------- fingerprint


def test_the_fingerprint_covers_every_split_file(folder):
    sha = resume.split_fingerprint(folder["profile"])
    assert set(sha) == {"train", "val", "test"}
    assert len({*sha.values()}) == 3, "different contents, different hashes"
    assert all(len(v) == 64 for v in sha.values())


def test_a_missing_split_file_is_left_out_rather_than_guessed(folder):
    os.remove(folder["split"]["val"])
    assert set(resume.split_fingerprint(folder["profile"])) == {"train", "test"}


# ------------------------------------------------------------ command line


def test_status_runs_from_the_command_line_and_changes_nothing(tmp_path):
    """--status must work on a folder that does not exist yet, and write nothing."""
    import subprocess
    import sys

    out = subprocess.run(
        [sys.executable, "run_pipeline.py", "--primase", "T7",
         "--results-dir", str(tmp_path / "nothing_here"), "--status"],
        capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr
    assert "qc" in out.stdout and "to do" in out.stdout
    assert not os.path.exists(tmp_path / "nothing_here" / "primase_T7_700_new_train_data" / "_pipeline"
                              / "run_report.json"), "--status does not write a report"


def test_resume_skips_what_is_done_and_redo_overrides_it(tmp_path, monkeypatch, capsys):
    """The runner's own decision, on a folder where qc and split are done."""
    from src.pipeline import runner

    base = tmp_path / "primase_T7_700_new_train_data"
    (base / "_pipeline").mkdir(parents=True)
    done = [{"stage": n, "status": "OK", "seconds": 1.0} for n in ("qc", "split", "eda")]
    with open(base / "_pipeline" / "run_report.json", "w", encoding="utf-8") as fh:
        json.dump({"primase": "T7", "started": "2026-12-22T09:00:00",
                   "stages_in_this_folder": done}, fh)
    for name in ("qc", "split", "eda"):
        for rel in BY_NAME[name].outputs:
            path = base / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("x\n", encoding="utf-8")

    runner.run(primase="T7", results_dir=str(tmp_path), dry_run=True, resume=True,
               stage_names=["qc", "split", "eda", "stats"])
    text = capsys.readouterr().out
    for name in ("qc", "split", "eda"):
        assert f"{name:<28} SKIPPED  already done in this folder" in text, name
    assert "stats" in text and "would run" in text

    runner.run(primase="T7", results_dir=str(tmp_path), dry_run=True, resume=True,
               redo=["eda"], stage_names=["qc", "split", "eda", "stats"])
    text = capsys.readouterr().out
    assert "eda" in text
    assert f"{'eda':<28} SKIPPED" not in text, "--redo runs it again despite being done"
