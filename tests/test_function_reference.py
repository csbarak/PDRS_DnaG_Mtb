"""
Regression: docs/FUNCTION_REFERENCE.md describes code that exists.

A function reference is worth nothing if it drifts from the code, and drift is silent:
a renamed function leaves the document looking authoritative and pointing at nothing.
These checks fail instead.

Line numbers are checked only for being inside the file, not for pointing exactly at a
definition, because ordinary edits shift them and the function name is the durable
reference.
"""
import os
import re
import subprocess

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOC = os.path.join(REPO, "docs", "FUNCTION_REFERENCE.md")


@pytest.fixture(scope="module")
def text():
    with open(DOC, encoding="utf-8") as fh:
        return fh.read()


@pytest.fixture(scope="module")
def defined_names():
    out = subprocess.run(
        ["grep", "-rhoE", r"^\s*(def|class) [A-Za-z_][A-Za-z0-9_]*", "src/", "scripts/", "tests/"],
        cwd=REPO, capture_output=True, text=True, check=False).stdout
    names = {line.split()[-1] for line in out.splitlines()}
    assert len(names) > 200, "the scan found almost nothing; it is not doing its job"
    return names


def _cited_names(text):
    names = set()
    for heading in re.findall(r"^### (.+)$", text, re.M):
        names |= set(re.findall(r"`([A-Za-z_][A-Za-z0-9_]*)`", heading))
    names |= set(re.findall(r"\[`([A-Za-z_][A-Za-z0-9_]*)`\]\(\.\./", text))
    names |= set(re.findall(r"^\| \[`([A-Za-z_][A-Za-z0-9_]*)`\]", text, re.M))
    return names


def test_the_document_exists_and_covers_every_topic(text):
    for n in range(1, 22):
        assert re.search(rf"^## {n}\. ", text, re.M), f"topic {n} is missing"


def test_every_cited_function_exists(text, defined_names):
    cited = _cited_names(text)
    assert len(cited) > 40, "the citation scan is not finding the names"
    missing = sorted(n for n in cited if n not in defined_names)
    assert not missing, f"documented but not defined anywhere: {missing}"


def test_every_linked_file_exists(text):
    missing = []
    for rel in re.findall(r"\]\((\.\./[^)#]+)(?:#L\d+)?\)", text):
        if not os.path.exists(os.path.normpath(os.path.join(REPO, "docs", rel))):
            missing.append(rel)
    assert not missing, f"links to files that do not exist: {sorted(set(missing))}"


def test_no_link_points_past_the_end_of_its_file(text):
    bad = []
    for rel, line in re.findall(r"\]\((\.\./[^)#]+)#L(\d+)\)", text):
        path = os.path.normpath(os.path.join(REPO, "docs", rel))
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8", errors="replace") as fh:
            total = sum(1 for _ in fh)
        if int(line) > total:
            bad.append(f"{rel}#L{line} (file has {total} lines)")
    assert not bad, f"line links past the end of the file: {bad}"


def test_internal_anchors_resolve(text):
    anchors = {re.sub(r"[^a-z0-9 -]", "", h.lower()).replace(" ", "-")
               for h in re.findall(r"^#{2,3} (.+)$", text, re.M)}
    broken = [a for a in re.findall(r"\]\(#([a-z0-9-]+)\)", text) if a not in anchors]
    assert not broken, f"table-of-contents anchors that go nowhere: {broken}"


def test_it_states_the_distinctions_that_are_easy_to_get_wrong(text):
    """The reference must carry the facts that previously caused real defects."""
    for needed in ("ATGC", "Predicted_Score", "RL_Median", "5'-GC-3'",
                   "greedy", "750 nM", "reserved"):
        assert needed in text, f"the reference no longer mentions {needed}"


def test_it_does_not_describe_the_optimizer_as_reinforcement_learning(text):
    """Historical names may appear; the method must not be called RL."""
    for claim in ("reinforcement learning algorithm", "we use reinforcement learning",
                  "the RL agent learns"):
        assert claim.lower() not in text.lower(), f"misdescribes the optimizer: {claim}"


def test_withdrawn_values_appear_only_as_withdrawn(text):
    """
    The reference may name a withdrawn value in order to say it stays withdrawn; it must
    not present one as a result. So each mention has to sit in a sentence that marks it.
    """
    for withdrawn in ("78.5%", "16.5%", "p = 0.001", "+0.573"):
        for sentence in re.split(r"(?<=[.!?])\s+", text):
            if withdrawn in sentence:
                assert re.search(r"withdraw|not restored|defect|remains withdrawn",
                                 sentence, re.I), \
                    f"{withdrawn} appears without being marked withdrawn: {sentence[:160]}"
