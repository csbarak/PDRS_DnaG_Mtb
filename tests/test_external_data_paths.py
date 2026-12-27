"""
Regression: a profile can point at raw data kept outside the repository.

Raw arrays are large and are deliberately stored outside the working copy. Without
expansion, aiming a profile at them means committing a machine-specific absolute path
into tracked configuration. The README tells reviewers they can use an environment
variable, so that has to be true, and these checks are what make it true.

Behaviour that must not change: a profile spelling out an ordinary relative path keeps
working exactly as before.
"""
import os
import sys

import pytest
import yaml

sys.path.insert(0, ".")

from src.pipeline import profiles


def test_a_variable_in_a_path_is_expanded(monkeypatch):
    monkeypatch.setenv("PRIMASE_RAW_DIR", "/mnt/external/primase")
    node = {"preprocessing": {"gpr_file": "${PRIMASE_RAW_DIR}/MT/a.gpr",
                              "sequence_map": "${PRIMASE_RAW_DIR}/Agilent/list.txt"}}
    out = profiles._expand_paths(node)
    assert out["preprocessing"]["gpr_file"] == "/mnt/external/primase/MT/a.gpr"
    assert out["preprocessing"]["sequence_map"] == "/mnt/external/primase/Agilent/list.txt"


def test_the_bare_dollar_form_is_expanded_too(monkeypatch):
    monkeypatch.setenv("PRIMASE_RAW_DIR", "/data/raw")
    out = profiles._expand_paths({"inputs": {"experimental_csv": "$PRIMASE_RAW_DIR/exp.csv"}})
    assert out["inputs"]["experimental_csv"] == "/data/raw/exp.csv"


def test_a_tilde_is_expanded(monkeypatch):
    monkeypatch.setenv("HOME", "/home/someone")
    out = profiles._expand_paths({"inputs": {"candidates_csv": "~/candidates.csv"}})
    assert out["inputs"]["candidates_csv"] == "/home/someone/candidates.csv"


def test_an_ordinary_relative_path_is_untouched():
    """The committed profiles use plain relative paths; they must behave as before."""
    for value in ("data/experimental_59_oligos.csv",
                  "config/DNASequenceAnalysisConfiguration.yaml",
                  "data/slide_defects/Mt-defective.json"):
        assert profiles._expand_paths({"inputs": {"experimental_csv": value}}) \
            == {"inputs": {"experimental_csv": value}}


def test_an_undefined_variable_is_left_as_written(monkeypatch):
    """
    Better a path that still reads ${MISSING} in the error than one silently rooted at
    the filesystem root, which is how an empty expansion would look.
    """
    monkeypatch.delenv("PRIMASE_NOT_SET", raising=False)
    out = profiles._expand_paths({"inputs": {"genome_fasta": "${PRIMASE_NOT_SET}/g.fna"}})
    assert out["inputs"]["genome_fasta"] == "${PRIMASE_NOT_SET}/g.fna"


def test_values_that_are_not_paths_are_never_touched(monkeypatch):
    """A sequence or a label containing '$' or '~' must survive unchanged."""
    monkeypatch.setenv("A", "WRONG")
    node = {"primase": "MT", "dataset": "primase_MT_500",
            "note": "$A and ~ stay", "centers": ["GCA", "$A"],
            "overrides": {"label": "~tilde $A"}}
    assert profiles._expand_paths(node) == node


def test_nested_structures_are_walked(monkeypatch):
    monkeypatch.setenv("R", "/ext")
    node = {"preprocessing": {"defects": {"file": "${R}/mask.json"},
                              "reference_qc_csv": "${R}/qc.csv"}}
    out = profiles._expand_paths(node)
    assert out["preprocessing"]["defects"]["file"] == "/ext/mask.json"
    assert out["preprocessing"]["reference_qc_csv"] == "/ext/qc.csv"


def test_every_committed_profile_still_loads(monkeypatch):
    """End to end: loading the real profiles must not change under expansion."""
    for name in profiles.available_profiles():
        raw = yaml.safe_load(open(profiles.profile_path(name), encoding="utf-8"))
        loaded = profiles.load_profile(name)
        assert loaded["primase"] == raw["primase"]
        assert loaded["analysis_config"] == raw["analysis_config"], \
            f"{name}: a committed relative path changed under expansion"


def test_the_expanded_key_list_covers_the_committed_path_keys():
    """If a profile gains a path key, it should be expandable too."""
    for name in profiles.available_profiles():
        raw = yaml.safe_load(open(profiles.profile_path(name), encoding="utf-8")) or {}

        def walk(node):
            if isinstance(node, dict):
                for k, v in node.items():
                    if isinstance(v, str) and ("/" in v) and v.endswith(
                            (".csv", ".json", ".yaml", ".gpr", ".fna", ".txt")):
                        assert k in profiles._PATH_KEYS, (
                            f"{name}: '{k}' holds a path ({v}) but is not in _PATH_KEYS, "
                            "so it cannot point outside the repository")
                    walk(v)
            elif isinstance(node, list):
                for v in node:
                    walk(v)

        walk(raw)
