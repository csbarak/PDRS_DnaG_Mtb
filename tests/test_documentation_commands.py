"""Guards that commands printed in the documentation resolve to real entry points.

Documentation that names a stage or flow which no longer exists is worse than no
documentation: a reviewer runs it, gets an error, and cannot tell whether the finding or the
instructions are broken. These tests extract every `--stages X` and `--flow Y` mentioned in
the reader-facing documents and check them against the actual stage list and CLI.

They also guard the navigation links, since a reviewer guide that points at a missing file
fails at the first step.
"""
import io
import os
import re

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DOCS = [
    "README.md",
    "REPRODUCE.md",
    os.path.join("docs", "REVIEWER_GUIDE.md"),
    os.path.join("docs", "REPRODUCIBILITY.md"),
    os.path.join("docs", "DEVELOPER_GUIDE.md"),
]

# Placeholders a reader is meant to substitute, not literal stage names.
PLACEHOLDERS = {"<stage>", "X", "Y", "<f>", "<stages>", "<flow>"}


def _text(rel):
    return io.open(os.path.join(REPO, rel), encoding="utf-8").read()


def _stage_names():
    from src.pipeline.stages import STAGES

    return {s.name for s in STAGES}


def _flow_names():
    from src.pipeline.stages import STAGES

    return {s.flow for s in STAGES if s.flow}


@pytest.mark.parametrize("rel", DOCS)
def test_document_exists(rel):
    assert os.path.exists(os.path.join(REPO, rel)), "%s is referenced but missing" % rel


def _command_fragments(text):
    """The places a real command can appear, with prose excluded.

    Two forms carry commands, and a third only looks like one:
      * a fenced block, where a command is a line beginning with `python`;
      * an inline code span, which is itself the fragment (`--flow final_test`);
      * prose inside a fenced listing, e.g. a file table whose description reads
        "Dispatches a single --flow to manager methods". That line begins with a filename,
        not with `python`, which is how it is excluded.
    """
    fragments = []
    for block in re.findall(r"```(.*?)```", text, re.S):
        fragments += [l.strip() for l in block.splitlines() if l.strip().startswith("python")]
    fragments += [m for m in re.findall(r"`([^`\n]+)`", text)]
    return fragments


def _named_after(text, flag):
    """Tokens following `flag` in a command fragment, stopping at the first non-token."""
    found = []
    for frag in _command_fragments(text):
        for m in re.finditer(re.escape(flag) + r"((?:\s+[A-Za-z0-9_<>.\-]+)+)", frag):
            for token in m.group(1).split():
                if token.startswith("-") or token.startswith("<"):
                    break
                if not re.fullmatch(r"[A-Za-z0-9_]+", token):
                    break
                found.append(token)
    return found


@pytest.mark.parametrize("rel", DOCS)
def test_every_named_stage_exists(rel):
    stages = _stage_names()
    bad = [t for t in _named_after(_text(rel), "--stages")
           if t not in stages and t not in PLACEHOLDERS]
    assert not bad, "%s names stages that do not exist: %s" % (rel, sorted(set(bad)))


@pytest.mark.parametrize("rel", DOCS)
def test_every_named_flow_exists(rel):
    flows = _flow_names()
    bad = [t for t in _named_after(_text(rel), "--flow")
           if t not in flows and t not in PLACEHOLDERS]
    assert not bad, "%s names flows that do not exist: %s" % (rel, sorted(set(bad)))


def test_the_scan_actually_finds_commands():
    """Guards the guard: if the extraction silently matched nothing, the tests above pass
    vacuously and would never catch a renamed stage."""
    found = _named_after(_text("REPRODUCE.md"), "--flow")
    assert len(found) >= 5, "command extraction found only %r; the scan is broken" % found
    assert _named_after(_text(os.path.join("docs", "REVIEWER_GUIDE.md")), "--stages")


def test_readme_links_to_every_companion_document():
    text = _text("README.md")
    for target in ("docs/REVIEWER_GUIDE.md", "docs/REPRODUCIBILITY.md",
                   "docs/DEVELOPER_GUIDE.md", "docs/PIPELINE.md", "REPRODUCE.md"):
        assert target in text, "README does not link to %s" % target


def test_reviewer_guide_links_resolve():
    """Relative links in the reviewer guide must point at files that exist."""
    text = _text(os.path.join("docs", "REVIEWER_GUIDE.md"))
    docs_dir = os.path.join(REPO, "docs")
    missing = []
    for m in re.finditer(r"\]\((\.\./)?([A-Za-z0-9_/]+\.md)\)", text):
        rel = m.group(2)
        base = REPO if m.group(1) else docs_dir
        if not os.path.exists(os.path.join(base, rel)):
            missing.append(m.group(0))
    assert not missing, "reviewer guide links to missing files: %s" % missing


def test_documented_entry_points_exist():
    for script in ("run_pipeline.py", "mainClass.py"):
        assert os.path.exists(os.path.join(REPO, script)), "%s is missing" % script
    runner = _text("run_pipeline.py")
    for flag in ("--primase", "--stages", "--status"):
        assert flag in runner, "run_pipeline.py no longer accepts %s" % flag


# --------------------------------------------------------------------------------------
# Documentation accuracy guards: two confusions that already happened once each.
# --------------------------------------------------------------------------------------


def test_the_two_baseline_values_are_never_called_rounding_variants():
    """0.7240 (270 features) and 0.7247 (330 features) are separate fits.

    The failure this guards against is real: a reproducibility row once read
    "R2 = 0.724 ... run_shape_augmented_model; also final_test --val-only", which asserts
    that one number comes out of both, and the stage table credited the 0.7240 fit with 330
    features.
    """
    repro = _text(os.path.join("docs", "REPRODUCIBILITY.md"))
    assert "270" in repro and "0.7240" in repro
    assert "not the same calculation" in repro or "SEPARATE fit" in repro

    # The stage-13 line is generated from stages.py; it must not claim 330 features.
    pipeline = _text(os.path.join("docs", "PIPELINE.md"))
    for line in pipeline.splitlines():
        if "final_test_val" in line and "0.724" in line:
            assert "270" in line, "stage 13 reports 0.7240 but not its 270-feature basis: %s" % line
            assert "330" not in line, "stage 13 credits the 0.7240 fit with 330 features: %s" % line


def test_reviewer_guide_separates_recomputed_from_archive_verified():
    """Model figures were read back from archived output, not refitted; saying "recomputed"
    for them would overstate what the audit did."""
    guide = _text(os.path.join("docs", "REVIEWER_GUIDE.md"))
    assert "archive-verified" in guide
    assert "retraining" in guide, "the guide must say why archive-verified is not recomputed"
    for line in guide.splitlines():
        # Only the findings table, whose first cell is just the number; the execution-paths
        # table has cells like "7 (check only)" and carries no status column.
        cells = line.split("|")
        if len(cells) > 2 and cells[1].strip() in ("7", "7a", "8") and "--stages" in line:
            assert "archive-verified" in line, (
                "model performance row claims more than the audit did: %s" % line
            )


def test_pbm_and_gel_concentrations_are_not_swapped():
    """750 nM is the GEL enzyme concentration. The PBM ran at 5 uM, per the source records
    named `..._5uMprotein_...`. The workflow diagram briefly carried 750 nM onto the PBM."""
    guide = _text(os.path.join("docs", "REVIEWER_GUIDE.md"))
    for line in guide.splitlines():
        if "PBM experiment" in line or "protein binding microarray" in line:
            assert "750" not in line, "a gel concentration is attached to the PBM: %s" % line
    pbm_line = [l for l in guide.splitlines() if "DnaG at" in l]
    assert pbm_line and "5 uM" in pbm_line[0], "the PBM concentration is missing or wrong"
    assert "do not carry a gel concentration" in guide.lower()
