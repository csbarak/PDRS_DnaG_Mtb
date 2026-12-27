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
