"""The seed-stability analysis of the sequence design.

These run on small composition files built here, so they work in a fresh clone
with no results folder. They check that the analysis says "stable" only when
the runs really agree, which is the whole point of it.
"""

import json
import os
import subprocess
import sys

import pandas as pd
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from src.analysis.generation_stability import (GC_STEP_SHARE, analyse, describe,
                                               has_gc_step)

METHOD = "greedy_rl"


def write_run(folder, centers, scores, method=METHOD):
    """A results folder holding just the file the analysis reads."""
    out = os.path.join(folder, "sequence_generation")
    os.makedirs(out, exist_ok=True)
    rows = [{"type": "maximize", "method": method, "center": c, "stat": "median",
             "median_final_score": s, "n_sequences": 20}
            for c, s in zip(centers, scores)]
    # A minimise half is present in real runs and must be ignored.
    rows += [{"type": "minimize", "method": method, "center": c, "stat": "median",
              "median_final_score": 0.1, "n_sequences": 20} for c in centers]
    pd.DataFrame(rows).to_csv(
        os.path.join(out, "median_center_composition.csv"), index=False)
    return folder


def test_the_gc_step_baseline_is_eight_in_sixty_four():
    assert GC_STEP_SHARE == pytest.approx(8 / 64)
    assert has_gc_step("GCA") and has_gc_step("TGC") and not has_gc_step("CAG")


def test_identical_runs_are_reported_as_stable(tmp_path):
    centers = ["GCA", "CAG", "TGC", "AGT"]
    scores = [0.9, 0.8, 0.7, 0.6]
    runs = [write_run(str(tmp_path / f"r{i}"), centers, scores) for i in range(3)]
    _, summary = analyse(runs, ["a", "b", "c"], focus="CAG", ks=[1, 2])
    pool = summary["pool_agreement"][METHOD]
    assert pool["identical_in_every_run"] is True
    assert pool["jaccard"] == 1.0
    assert summary["recovery"]["overall"]["top_k"]["2"] == "3/3"
    assert summary["recovery"]["overall"]["top_k"]["1"] == "0/3"


def test_a_pool_that_moves_is_not_called_identical(tmp_path):
    a = write_run(str(tmp_path / "a"), ["GCA", "CAG", "TGC"], [0.9, 0.8, 0.7])
    b = write_run(str(tmp_path / "b"), ["GCA", "CAG", "AGT"], [0.9, 0.8, 0.7])
    _, summary = analyse([a, b], ["a", "b"], focus="CAG", ks=[1, 2])
    pool = summary["pool_agreement"][METHOD]
    assert pool["identical_in_every_run"] is False
    assert pool["in_some_run_only"] == ["AGT", "TGC"]
    assert pool["jaccard"] < 1.0


def test_a_center_that_moves_rank_is_counted_run_by_run(tmp_path):
    """CAG first in one run and last in the other: one of two, not two of two."""
    a = write_run(str(tmp_path / "a"), ["CAG", "GCA", "TGC"], [0.9, 0.8, 0.7])
    b = write_run(str(tmp_path / "b"), ["GCA", "TGC", "CAG"], [0.9, 0.8, 0.7])
    _, summary = analyse([a, b], ["a", "b"], focus="CAG", ks=[1])
    assert summary["recovery"]["overall"]["top_k"]["1"] == "1/2"
    assert summary["recovery"]["overall"]["in_pool"] == "2/2"


def test_a_center_missing_from_a_pool_is_not_counted_as_recovered(tmp_path):
    a = write_run(str(tmp_path / "a"), ["CAG", "GCA"], [0.9, 0.8])
    b = write_run(str(tmp_path / "b"), ["GCA", "TGC"], [0.9, 0.8])
    _, summary = analyse([a, b], ["a", "b"], focus="CAG", ks=[1, 2])
    assert summary["recovery"]["overall"]["in_pool"] == "1/2"
    assert summary["recovery"]["overall"]["top_k"]["2"] == "1/2"


def test_the_spread_reports_a_flat_landscape(tmp_path):
    """Near-identical scores are what makes rank a noisy readout."""
    flat = write_run(str(tmp_path / "flat"), ["GCA", "CAG", "TGC"],
                     [0.8001, 0.8000, 0.7999])
    wide = write_run(str(tmp_path / "wide"), ["GCA", "CAG", "TGC"],
                     [0.9, 0.5, 0.1])
    _, summary = analyse([flat, wide], ["flat", "wide"], focus="CAG", ks=[1])
    spread = summary["score_spread"][METHOD]
    assert spread["flat"]["spread"] == pytest.approx(0.0002, abs=1e-6)
    assert spread["wide"]["spread"] == pytest.approx(0.8, abs=1e-6)


def test_it_writes_the_files_and_the_summary_reads_back(tmp_path):
    runs = [write_run(str(tmp_path / f"r{i}"), ["GCA", "CAG"], [0.9, 0.8])
            for i in range(2)]
    out = str(tmp_path / "out")
    ranks, _ = analyse(runs, ["a", "b"], focus="CAG", ks=[1], out_dir=out)
    assert len(ranks) == 4
    with open(os.path.join(out, "stability_summary.json"), encoding="utf-8") as fh:
        stored = json.load(fh)
    assert stored["recovery"]["center"] == "CAG"
    assert os.path.exists(os.path.join(out, "center_ranks_per_run.csv"))


def test_describe_names_the_centre_and_the_counts(tmp_path):
    runs = [write_run(str(tmp_path / f"r{i}"), ["GCA", "CAG"], [0.9, 0.8])
            for i in range(2)]
    _, summary = analyse(runs, ["a", "b"], focus="CAG", ks=[1, 2])
    text = describe(summary)
    assert "CAG" in text and "2/2" in text


def test_a_run_without_generated_sequences_is_refused(tmp_path):
    good = write_run(str(tmp_path / "good"), ["GCA", "CAG"], [0.9, 0.8])
    empty = str(tmp_path / "empty")
    os.makedirs(empty, exist_ok=True)
    with pytest.raises(FileNotFoundError, match="has not generated"):
        analyse([good, empty], ["good", "empty"], focus="CAG", ks=[1])


def test_one_run_is_refused_from_the_command_line(tmp_path):
    run = write_run(str(tmp_path / "only"), ["GCA", "CAG"], [0.9, 0.8])
    result = subprocess.run(
        [sys.executable, "-m", "src.analysis.generation_stability",
         "--runs", run, "--labels", "only"],
        capture_output=True, text=True, cwd=REPO)
    assert result.returncode == 2
    assert "at least two runs" in result.stdout
